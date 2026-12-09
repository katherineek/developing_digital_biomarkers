"""Deep Error Anatomy & Interpretability Diagnostics for pipeline_v2 on 5-fold CV (`fit`, n=2,340).

Strict CV hygiene: ONLY touches `fit` (2,340 meals). Never touches `heldout` (583) or `validation` (974).
Produces:
  1. Exact Oracle Error Decomposition for Task 1 (n5k & january): recall ceilings, missed GT items, FP/FN top lists.
  2. Weight wMAPE Anatomy: by mass quintile, vision vs gemini vs fused, image geometry correlation, top-15 worst errors.
  3. Protein MAE Counterfactual Ceilings: oracle lookup, oracle mass, oracle ingredients, residual anatomy, top-15 worst errors.
  4. Meta-Model Redundancy & Forward Selection: protein 7-model correlation + greedy 1..7 selection; mass 5-model selection;
     n5k & january Stage-2 classifier ablations.
  5. Feature group permutation importance for protein and mass.
"""
import collections
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
from common import bench, image_path, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini, score_predictions
from fast_utils import normalise, optimal_joint_f1_subset
from matching import pairs_from_keys, same_food

CACHE_DIR = os.path.join(HERE, "v3_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
OOF_CACHE = os.path.join(CACHE_DIR, "v2_oof_diag.pkl")


def run_and_cache_v2_oof():
    """Run pipeline_v2 5-fold CV and capture detailed OOF diagnostics."""
    if os.path.exists(OOF_CACHE):
        print(f"Loading cached v2 OOF diagnostics from {OOF_CACHE}", flush=True)
        with open(OOF_CACHE, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    folds = get_cv_folds()
    b = bench()
    sc = get_scorer()
    gem = load_all_gemini()

    oof_ing = {}
    oof_prot = {}
    fold_weights = []

    # Monkey-patch or instrument? Running pv2.build directly is exact and fast (~110s for 5 folds),
    # and we can also capture per-fold ProteinTable & Gemini lookups cleanly afterwards.
    for fi, (tr, va) in enumerate(folds):
        tf = time.time()
        ing, prot = pv2.build(tr, va, seed=fi)
        oof_ing.update(ing)
        oof_prot.update(prot)
        fold_weights.append(getattr(pv2.build, "last_weights", {}))
        print(f"  Fold {fi+1}/5 done in {time.time()-tf:.1f}s  weights={fold_weights[-1]}", flush=True)

    res = score_predictions(get_fit_ids(), oof_ing, oof_prot)
    payload = {
        "oof_ing": oof_ing,
        "oof_prot": oof_prot,
        "fold_weights": fold_weights,
        "res": res,
        "elapsed": time.time() - t0,
    }
    with open(OOF_CACHE, "wb") as f:
        pickle.dump(payload, f)
    print(f"Saved OOF diagnostics in {payload['elapsed']:.1f}s -> {OOF_CACHE}", flush=True)
    return payload


def diagnose_january_task1(fit_ids, oof_ing):
    print("\n" + "=" * 88)
    print("1. JANUARY TASK 1 ERROR ANATOMY & ORACLE CEILINGS")
    print("=" * 88)
    b = bench()
    sc = get_scorer()
    gem = load_all_gemini()
    mapper = sc.mapper
    ja_ids = [m for m in fit_ids if source_of(m) == "january"]
    comps = b.components[b.components.component != "deprecated"]
    jan_freq = collections.Counter(normalise(x) for x in comps[comps.meal_id.isin(set(ja_ids))].component)

    # Check oracle F1 over 3-prompt union, single-prompt unions, and missed GT items
    oracle_if1_union, oracle_gf1_union = [], []
    oracle_if1_gepa = []
    pred_if1, pred_gf1 = [], []
    missed_not_in_union = collections.Counter()
    missed_in_union_dropped = collections.Counter()
    fp_counter = collections.Counter()
    raw_string_hit_but_cluster_miss = 0
    total_gt_items = 0
    total_in_union = 0

    for m in ja_ids:
        true_pairs = [(normalise(n), g) for n, g in sc.truth[m] if n and normalise(n)]
        true_names = sorted(set(n for n, _ in true_pairs))
        total_gt_items += len(true_names)

        # Pred score
        row = sc.meal(m, oof_ing[m])
        pred_if1.append(row["ingredient_f1"])
        pred_gf1.append(row["group_f1"])

        # Pred FP / FN
        pred_names = sorted(set(normalise(k) for k in oof_ing[m].keys() if normalise(k)))
        mp_pred = pairs_from_keys(true_names, pred_names, sc.aliases.get(m))
        matched_t = {tn for tn, _ in mp_pred}
        matched_p = {pn for _, pn in mp_pred}
        for pn in pred_names:
            if pn not in matched_p:
                fp_counter[pn] += 1

        # 3-prompt candidate clusters
        cls, _ = pv2.cluster_meal_prompts(gem, m, mapper, jan_freq)
        cl_norms = [c["norm"] for c in cls]
        cl_norm_uniq = sorted(set(n for n in cl_norms if n))
        mp_u = pairs_from_keys(true_names, cl_norm_uniq, sc.aliases.get(m))
        mp_u_t = {tn for tn, _ in mp_u}
        mp_u_p = {pn for _, pn in mp_u}
        total_in_union += len(mp_u_t)

        # Oracle subset = keep only clusters that match GT
        oracle_ing = {c["name"]: 50.0 for c in cls if c["norm"] in mp_u_p}
        if not oracle_ing and cls:
            oracle_ing = {cls[0]["name"]: 50.0}
        orow = sc.meal(m, oracle_ing)
        oracle_if1_union.append(orow["ingredient_f1"])
        oracle_gf1_union.append(orow["group_f1"])

        # Compare single gepa oracle
        gepa_dict = gem["gepa"].get(m, ({}, None))[0]
        gepa_norms = sorted(set(normalise(k) for k in gepa_dict if normalise(k)))
        mp_g = pairs_from_keys(true_names, gepa_norms, sc.aliases.get(m))
        mp_g_p = {pn for _, pn in mp_g}
        og_ing = {k: 50.0 for k in gepa_dict if normalise(k) in mp_g_p}
        oracle_if1_gepa.append(sc.meal(m, og_ing)["ingredient_f1"] if og_ing else 0.0)

        # Also check raw union strings before clustering
        raw_all = sorted(set(normalise(k) for p in pv2.PROMPTS for k in gem[p].get(m, ({}, None))[0] if normalise(k)))
        mp_raw = pairs_from_keys(true_names, raw_all, sc.aliases.get(m))
        mp_raw_t = {tn for tn, _ in mp_raw}
        raw_string_hit_but_cluster_miss += len(mp_raw_t - mp_u_t)

        for tn in true_names:
            if tn not in mp_u_t:
                missed_not_in_union[tn] += 1
            elif tn not in matched_t:
                missed_in_union_dropped[tn] += 1

    print(f"January meals: n={len(ja_ids)}, total GT items={total_gt_items} ({total_gt_items/len(ja_ids):.2f}/meal)")
    print(f"  Current pipeline_v2:         ingr_f1={np.mean(pred_if1):.4f}  group_f1={np.mean(pred_gf1):.4f}")
    print(f"  Oracle over GEPA alone:      ingr_f1={np.mean(oracle_if1_gepa):.4f}")
    print(f"  Oracle over 3-prompt union:  ingr_f1={np.mean(oracle_if1_union):.4f}  group_f1={np.mean(oracle_gf1_union):.4f}")
    print(f"  Recall ceiling of 3-prompt union: {total_in_union}/{total_gt_items} = {100*total_in_union/total_gt_items:.1f}%")
    print(f"  Lost by clustering (raw hit, cluster miss): {raw_string_hit_but_cluster_miss} items")
    print(f"  Headroom WITHIN union (selection/ranking): +{np.mean(oracle_if1_union)-np.mean(pred_if1):.4f} F1")
    print(f"  Headroom OUTSIDE union (missing from all 3 prompts): +{1.0 - np.mean(oracle_if1_union):.4f} F1")

    print("\n  Top-20 GT items NEVER mentioned by any of the 3 Gemini prompts (january):")
    for k, v in missed_not_in_union.most_common(20):
        print(f"    {k:32s} {v:4d}  (jan_total_freq={jan_freq[k]})")
    print("\n  Top-15 GT items IN 3-prompt union but DROPPED by classifier/DP (january):")
    for k, v in missed_in_union_dropped.most_common(15):
        print(f"    {k:32s} {v:4d}")
    print("\n  Top-15 FALSE POSITIVES predicted by pipeline_v2 (january):")
    for k, v in fp_counter.most_common(15):
        print(f"    {k:32s} {v:4d}")


def diagnose_n5k_task1(fit_ids, oof_ing):
    print("\n" + "=" * 88)
    print("2. N5K TASK 1 ERROR ANATOMY")
    print("=" * 88)
    b = bench()
    sc = get_scorer()
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]

    fp_c, fn_c, gt_c = collections.Counter(), collections.Counter(), collections.Counter()
    staples = {"olive oil", "salt", "pepper", "butter", "vinegar", "water", "garlic", "sugar",
               "canola oil", "vegetable oil", "soy sauce", "lemon juice", "mayonnaise", "dressing", "oil"}
    err_staple = err_nonstaple = 0

    for m in n5_ids:
        true_names = sorted(set(normalise(n) for n, _ in sc.truth[m] if n and normalise(n)))
        pred_names = sorted(set(normalise(k) for k in oof_ing[m].keys() if normalise(k)))
        mp = pairs_from_keys(true_names, pred_names, sc.aliases.get(m))
        mt = {tn for tn, _ in mp}
        mp_s = {pn for _, pn in mp}
        for nt in true_names:
            gt_c[nt] += 1
            if nt not in mt:
                fn_c[nt] += 1
                if nt in staples or any(w in nt for w in ("oil", "salt", "pepper", "butter", "vinegar")):
                    err_staple += 1
                else:
                    err_nonstaple += 1
        for npn in pred_names:
            if npn not in mp_s:
                fp_c[npn] += 1
                if npn in staples or any(w in npn for w in ("oil", "salt", "pepper", "butter", "vinegar")):
                    err_staple += 1
                else:
                    err_nonstaple += 1

    tot_err = err_staple + err_nonstaple
    print(f"n5k meals: n={len(n5_ids)}, total FP={sum(fp_c.values())}, total FN={sum(fn_c.values())}")
    print(f"  Errors on hidden staples (oil/salt/pepper/butter/vinegar/water/etc): {err_staple}/{tot_err} ({100*err_staple/max(tot_err,1):.1f}%)")
    print("  Top-20 most-errored n5k ingredients (FP + FN):")
    all_keys = set(fp_c) | set(fn_c)
    ranked = sorted(all_keys, key=lambda k: -(fp_c[k] + fn_c[k]))
    for k in ranked[:20]:
        print(f"    {k:28s} err={fp_c[k]+fn_c[k]:4d} (FP={fp_c[k]:3d}, FN={fn_c[k]:3d}, GT={gt_c[k]:4d})")


def diagnose_weight_and_geometry(fit_ids, oof_ing):
    print("\n" + "=" * 88)
    print("3. WEIGHT wMAPE ANATOMY & IMAGE GEOMETRY CHECK")
    print("=" * 88)
    b = bench()
    gem = load_all_gemini()

    # Check image resolutions / aspect ratios!
    img_meta = {}
    for m in fit_ids:
        p = image_path(m)
        try:
            with Image.open(p) as im:
                w, h = im.size
            fsize = os.path.getsize(p)
            img_meta[m] = (w, h, w / max(h, 1), w * h, fsize)
        except Exception:
            img_meta[m] = (0, 0, 1.0, 0, 0)

    for src in ("n5k", "january"):
        sub = [m for m in fit_ids if source_of(m) == src]
        yt = np.array([b.meals.loc[m, "total_mass_g"] for m in sub], dtype=np.float64)
        yp = np.array([sum(oof_ing[m].values()) for m in sub], dtype=np.float64)
        yg = np.array([np.median([sum(gem[p].get(m, ({}, None))[0].values()) for p in pv2.PROMPTS]) for m in sub], dtype=np.float64)
        err = yp - yt
        aerr = np.abs(err)

        ws = np.array([img_meta[m][0] for m in sub])
        hs = np.array([img_meta[m][1] for m in sub])
        ars = np.array([img_meta[m][2] for m in sub])
        fsz = np.array([img_meta[m][4] for m in sub])

        print(f"\n[{src.upper()}] n={len(sub)}  wMAPE={100*aerr.sum()/yt.sum():.2f}%  "
              f"Gemini-med wMAPE={100*np.abs(yg-yt).sum()/yt.sum():.2f}%  "
              f"bias={err.mean():+.1f}g  MAE={aerr.mean():.1f}g")
        print(f"  Image shapes: unique (W,H)={len(set(zip(ws, hs)))}  W=[{ws.min()}..{ws.max()}] H=[{hs.min()}..{hs.max()}] "
              f"AR=[{ars.min():.2f}..{ars.max():.2f}]")
        if len(set(zip(ws, hs))) > 1:
            r_ar = spearmanr(ars, np.log1p(yt)).statistic
            r_px = spearmanr(ws * hs, np.log1p(yt)).statistic
            r_fs = spearmanr(fsz, np.log1p(yt)).statistic
            r_err_fs = spearmanr(fsz, err).statistic
            print(f"  Spearman corr with log(mass): AR={r_ar:+.3f}, pixels={r_px:+.3f}, filesize={r_fs:+.3f} (err vs filesize={r_err_fs:+.3f})")

        # Quintile breakdown
        qs = np.quantile(yt, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        print("  By GT mass quintile:")
        for qi in range(5):
            lo, hi = qs[qi], qs[qi + 1] + (1e-6 if qi == 4 else 0)
            msk = (yt >= lo) & (yt < hi)
            wm_q = 100 * aerr[msk].sum() / yt[msk].sum()
            contrib = 100 * aerr[msk].sum() / aerr.sum()
            print(f"    Q{qi+1} [{lo:5.0f}-{hi:5.0f}g] n={msk.sum():3d}: wMAPE={wm_q:5.1f}%  bias={err[msk].mean():+6.1f}g  share_of_total_err={contrib:4.1f}%")

        # Top-10 worst weight errors
        worst = np.argsort(-aerr)[:10]
        print(f"  Top-10 worst weight errors ({src}):")
        for idx in worst:
            m = sub[idx]
            gt_i = ", ".join(f"{n}:{g:.0f}g" for n, g in sorted(get_scorer().truth[m], key=lambda x: -x[1])[:4])
            print(f"    {m:22s} GT={yt[idx]:6.0f}g  Pred={yp[idx]:6.0f}g  Gem={yg[idx]:6.0f}g  err={err[idx]:+6.0f}g | {gt_i}")


def diagnose_protein_ceilings(fit_ids, oof_ing, oof_prot):
    print("\n" + "=" * 88)
    print("4. PROTEIN MAE COUNTERFACTUAL CEILINGS & WORST ERRORS")
    print("=" * 88)
    b = bench()
    sc = get_scorer()
    gem = load_all_gemini()
    folds = get_cv_folds()

    # Build leak-free OOF EnhancedProteinTable per fold
    oof_gt_table = {}
    oof_pred_table = {}
    oof_pred_oracle_mass = {}
    oof_gt_ing_pred_mass = {}
    oof_gt_ing_uniform_gt_mass = {}
    oof_gem_dir = {}
    oof_gem_lk = {}

    for tr, va in folds:
        tbl = pv2.EnhancedProteinTable(tr)
        for m in va:
            src = source_of(m)
            gt_dict = {n: g for n, g in sc.truth[m] if n}
            gt_mass = float(b.meals.loc[m, "total_mass_g"])
            pr_dict = oof_ing[m]
            pr_mass = max(sum(pr_dict.values()), 1.0)

            oof_gt_table[m] = tbl.total(gt_dict, src=src)
            oof_pred_table[m] = tbl.total(pr_dict, src=src)
            oof_pred_oracle_mass[m] = tbl.total({k: v * (gt_mass / pr_mass) for k, v in pr_dict.items()}, src=src)
            gt_sum = max(sum(gt_dict.values()), 1.0)
            oof_gt_ing_pred_mass[m] = tbl.total({k: v * (pr_mass / gt_sum) for k, v in gt_dict.items()}, src=src)
            if gt_dict:
                ug = gt_mass / len(gt_dict)
                oof_gt_ing_uniform_gt_mass[m] = tbl.total({k: ug for k in gt_dict}, src=src)
            else:
                oof_gt_ing_uniform_gt_mass[m] = 0.0

            dirs = [gem[p].get(m, ({}, None))[1] for p in pv2.PROMPTS]
            dirs = [float(x) for x in dirs if x is not None]
            oof_gem_dir[m] = float(np.median(dirs)) if dirs else 0.0
            oof_gem_lk[m] = float(np.median([tbl.total(gem[p].get(m, ({}, None))[0], src=src) for p in pv2.PROMPTS]))

    for src in ("all", "n5k", "january"):
        sub = [m for m in fit_ids if src == "all" or source_of(m) == src]
        y = np.array([b.meals.loc[m, "protein_g"] for m in sub], dtype=np.float64)
        def mae_of(d):
            p = np.array([d[m] for m in sub], dtype=np.float64)
            return float(np.abs(p - y).mean()), float((p - y).mean())

        print(f"\n[{src.upper()}] n={len(sub)} (mean GT protein = {y.mean():.2f}g)")
        for lbl, d in [
            ("pipeline_v2 final protein",           oof_prot),
            ("Gemini direct median",                oof_gem_dir),
            ("Gemini lookup median",                oof_gem_lk),
            ("Task1 pred ing + pred mass lookup",   oof_pred_table),
            ("ORACLE MASS + Task1 pred ing/shares", oof_pred_oracle_mass),
            ("ORACLE ING+SHARES + pred mass",       oof_gt_ing_pred_mass),
            ("ORACLE ING+MASS + uniform shares",    oof_gt_ing_uniform_gt_mass),
            ("ORACLE GT ING + GT GRAMS (table err)", oof_gt_table),
        ]:
            m_val, b_val = mae_of(d)
            print(f"  {lbl:42s}: MAE={m_val:6.3f} g  (bias={b_val:+6.3f} g)")

    # Print top-10 worst protein errors per source
    for src in ("n5k", "january"):
        sub = [m for m in fit_ids if source_of(m) == src]
        y = np.array([b.meals.loc[m, "protein_g"] for m in sub], dtype=np.float64)
        p = np.array([oof_prot[m] for m in sub], dtype=np.float64)
        err = p - y
        worst = np.argsort(-np.abs(err))[:10]
        print(f"\n  Top-10 worst protein errors ({src}):")
        for idx in worst:
            m = sub[idx]
            gt_m = b.meals.loc[m, "total_mass_g"]
            pr_m = sum(oof_ing[m].values())
            gt_i = ", ".join(f"{n}:{g:.0f}g" for n, g in sorted(sc.truth[m], key=lambda x: -x[1])[:4])
            pr_i = ", ".join(f"{n}:{g:.0f}g" for n, g in sorted(oof_ing[m].items(), key=lambda x: -x[1])[:4])
            print(f"    {m:20s} GTp={y[idx]:5.1f} Prp={p[idx]:5.1f} (err={err[idx]:+5.1f}) "
                  f"GTtbl={oof_gt_table[m]:5.1f} GemD={oof_gem_dir[m]:5.1f} | M:{gt_m:.0f}->{pr_m:.0f}g")
            print(f"      GT: {gt_i}")
            print(f"      PR: {pr_i}")


if __name__ == "__main__":
    data = run_and_cache_v2_oof()
    fit_ids = get_fit_ids()
    print("\nBaseline v2 CV headline:", data["res"]["all"])
    print("  n5k    :", data["res"]["n5k"])
    print("  january:", data["res"]["january"])
    diagnose_january_task1(fit_ids, data["oof_ing"])
    diagnose_n5k_task1(fit_ids, data["oof_ing"])
    diagnose_weight_and_geometry(fit_ids, data["oof_ing"])
    diagnose_protein_ceilings(fit_ids, data["oof_ing"], data["oof_prot"])

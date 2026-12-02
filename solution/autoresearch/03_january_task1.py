"""Phase 3: Autoresearch on `january` Task 1 (5-fold CV on fit, n=522).

Baseline `january` on 5-fold CV:
  ingr_f1 = 0.7007, group_f1 = 0.8048, wMAPE = 27.93%, matched_wMAPE = 43.62%, unmapped = 32

Tests:
  1. 3-prompt candidate union + same_food clustering + smart canonical naming
  2. Learned presence classifier (LogReg + HGB) with prompt patterns, grams/shares,
     food-group / oil-butter flags, smoothed inner-OOF precision priors, and multi-backbone vision probs
  3. Exact Poisson-Binomial Dembczynski F1 maximization (+ group-F1 check)
  4. Learned L1 total-weight ensemble (all 3 Gemini masses + multi-backbone vision masses + meal structure)
  5. Multi-prompt share averaging for matched_wMAPE
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini  # noqa: E402
from fast_utils import (  # noqa: E402
    EigenKernelRidge,
    EigenRidge,
    load_features_matrix,
    normalise,
    optimal_f1_subset,
)
from foodlab import heads as H  # noqa: E402
from group_mapper import UNMAPPED  # noqa: E402
from matching import matched_pairs, same_food  # noqa: E402

PROMPTS = ("gepa", "workshop_base", "v1")
Q_VIS = [("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])]
D_912 = [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])]
QD_912 = Q_VIS + D_912

OIL_BUTTER_WORDS = {"oil", "butter", "margarine", "ghee", "lard", "shortening", "grease"}
CONDIMENT_WORDS = {"salt", "pepper", "vinegar", "garlic", "herb", "spice", "paprika", "parsley", "cilantro",
                   "oregano", "basil", "thyme", "cumin", "cinnamon", "ginger", "mustard", "lemon", "lime"}
DRINK_GROUPS = {"water_unsweetened_drinks", "fruit_juice", "sweet_drinks_juices"}


def cluster_meal_prompts(gem, meal_id, mapper, train_jan_freq=None):
    """Merge items from the 3 prompts into clusters using `same_food`.

    Returns list of dicts per cluster:
      canonical_name, norm_names, per_prompt_g {p: grams}, per_prompt_raw {p: raw_name},
      per_prompt_share {p: share}, group
    """
    train_jan_freq = train_jan_freq or {}
    # Deduplicate within each prompt by normalised name
    prompt_items = {}
    prompt_totals = {}
    for p in PROMPTS:
        gdict = gem[p].get(meal_id, ({}, None))[0]
        agg = {}
        raw_best = {}
        for rn, gr in gdict.items():
            nn = normalise(rn)
            if not nn:
                continue
            agg[nn] = agg.get(nn, 0.0) + float(gr)
            if nn not in raw_best or len(rn) < len(raw_best[nn]):
                raw_best[nn] = rn
        prompt_items[p] = [(nn, agg[nn], raw_best[nn]) for nn in agg]
        prompt_totals[p] = max(sum(agg.values()), 1.0)

    clusters = []
    # Seed clusters in priority order: gepa -> workshop_base -> v1
    for p in PROMPTS:
        used_clusters = set()
        for nn, gr, rn in prompt_items[p]:
            # Try exact norm match first, then same_food
            hit = None
            for ci, cl in enumerate(clusters):
                if ci in used_clusters:
                    continue
                if nn in cl["norms"]:
                    hit = ci
                    break
            if hit is None:
                for ci, cl in enumerate(clusters):
                    if ci in used_clusters:
                        continue
                    if any(same_food(nn, existing) for existing in cl["norms"]):
                        hit = ci
                        break
            if hit is None:
                clusters.append({
                    "norms": {nn},
                    "raws": [(p, rn, nn, gr)],
                    "g": {p: gr},
                    "share": {p: gr / prompt_totals[p]},
                })
                used_clusters.add(len(clusters) - 1)
            else:
                cl = clusters[hit]
                cl["norms"].add(nn)
                cl["raws"].append((p, rn, nn, gr))
                cl["g"][p] = cl["g"].get(p, 0.0) + gr
                cl["share"][p] = cl["g"][p] / prompt_totals[p]
                used_clusters.add(hit)

    # Pick smart canonical name for each cluster
    for cl in clusters:
        cands = []
        for p, rn, nn, gr in cl["raws"]:
            grp = mapper(rn)
            mapped = 1 if grp != UNMAPPED else 0
            # Also check if normalised name maps even if raw doesn't
            grp_n = mapper(nn)
            mapped_n = 1 if grp_n != UNMAPPED else 0
            freq = train_jan_freq.get(nn, 0)
            p_prio = {"gepa": 2, "workshop_base": 1, "v1": 0}[p]
            # Prefer mapped -> higher training january freq -> gepa/wb -> shorter name
            if mapped:
                cands.append((2, freq, p_prio, -len(rn), rn, nn, grp))
            if mapped_n:
                cands.append((1, freq, p_prio, -len(nn), nn, nn, grp_n))
            cands.append((0, freq, p_prio, -len(rn), rn, nn, grp))
        cands.sort(reverse=True)
        best = cands[0]
        cl["name"] = best[4]
        cl["norm"] = best[5]
        cl["group"] = best[6]
    return clusters, prompt_totals


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]
    gem = load_all_gemini()

    print("=== Phase 3: January Task 1 Autoresearch (5-fold CV on fit, n=522) ===", flush=True)

    # First: simple rule-based 3-prompt baselines (no ML yet)
    print("\n--- 3A. Simple 3-Prompt Consensus Baselines ---", flush=True)
    for min_votes in (1, 2, 3):
        preds = {}
        for m in jan_ids:
            cls, _ = cluster_meal_prompts(gem, m, mapper)
            kept = [c for c in cls if len(c["g"]) >= min_votes]
            if not kept:
                kept = sorted(cls, key=lambda c: -sum(c["g"].values()))[:1]
            preds[m] = {c["name"]: round(float(np.mean(list(c["g"].values()))), 1) for c in kept}
        r = sc.score(preds)
        print(f"  votes>={min_votes}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
              f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% missed={r['missed']} halluc={r['hallucinated']}", flush=True)

    # Preload multi-backbone features for all fit_ids
    X_qd_all = load_features_matrix(QD_912, fit_ids)
    X_q_all = load_features_matrix(Q_VIS, fit_ids)
    X_d_all = load_features_matrix(D_912, fit_ids)
    id2i = {m: i for i, m in enumerate(fit_ids)}

    def get_X(arr, ids):
        return arr[[id2i[m] for m in ids]]

    # Collect outer-CV OOF predictions for:
    # (1) Candidate presence classifier
    # (2) Total mass regressors
    alphas_lin = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    alphas_k = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

    # Food groups list for stable encoding
    all_groups = sorted(set(b.names.food_group.dropna().unique()) | {UNMAPPED})
    grp2id = {g: i for i, g in enumerate(all_groups)}

    oof_cand_rows = []  # for analysis
    oof_preds_lr = {}
    oof_preds_hgb = {}
    oof_preds_ens = {}
    oof_preds_dp = {}
    oof_mass_models = collections.defaultdict(dict)

    t0 = time.time()
    for fi, (tr, va) in enumerate(folds):
        tr_jan = [m for m in tr if source_of(m) == "january"]
        va_jan = [m for m in va if source_of(m) == "january"]

        # --- Vision features exact LOOCV inside `tr` -> predict `va_jan` ---
        y_m_all = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
        y_m_jan = np.log1p(b.meals.loc[tr_jan, "total_mass_g"].values.astype(np.float64))
        t_vis = H.Targets(b, tr, k=250)
        Y_vis_all, _, _ = t_vis.matrices(tr)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        tr_jan_set = set(tr_jan)
        jan_in_tr = [i for i, m in enumerate(tr) if m in tr_jan_set]
        X_tr_all_qd = get_X(X_qd_all, tr)
        X_va_jan_qd = get_X(X_qd_all, va_jan)
        X_tr_jan_qd = get_X(X_qd_all, tr_jan)

        vis_mass_tr, vis_mass_va = {}, {}

        m_ar = EigenRidge(alphas=alphas_lin, per_target=True, norm="zscore").fit(
            X_tr_all_qd, np.column_stack([y_m_all, Y_vis_all]))
        vis_mass_tr["all_ridge"] = np.expm1(m_ar.loo_pred_[jan_in_tr, 0])
        vis_P_tr = np.clip(m_ar.loo_pred_[jan_in_tr, 1:], 0, 1)
        out_va = m_ar.predict(X_va_jan_qd)
        vis_mass_va["all_ridge"] = np.expm1(out_va[:, 0])
        vis_P_va = np.clip(out_va[:, 1:], 0, 1)

        m_kr = EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=False, norm="zscore_l2").fit(X_tr_all_qd, y_m_all)
        vis_mass_tr["all_rbf"] = np.expm1(m_kr.loo_pred_[jan_in_tr])
        vis_mass_va["all_rbf"] = np.expm1(m_kr.predict(X_va_jan_qd))

        m_q = EigenRidge(alphas=alphas_lin, norm="zscore").fit(get_X(X_q_all, tr), y_m_all)
        vis_mass_tr["all_q"] = np.expm1(m_q.loo_pred_[jan_in_tr])
        vis_mass_va["all_q"] = np.expm1(m_q.predict(get_X(X_q_all, va_jan)))

        m_d = EigenRidge(alphas=alphas_lin, norm="zscore").fit(get_X(X_d_all, tr), y_m_all)
        vis_mass_tr["all_d"] = np.expm1(m_d.loo_pred_[jan_in_tr])
        vis_mass_va["all_d"] = np.expm1(m_d.predict(get_X(X_d_all, va_jan)))

        m_jr = EigenRidge(alphas=alphas_lin, norm="zscore").fit(X_tr_jan_qd, y_m_jan)
        vis_mass_tr["jan_ridge"] = np.expm1(m_jr.loo_pred_)
        vis_mass_va["jan_ridge"] = np.expm1(m_jr.predict(X_va_jan_qd))

        m_jkr = EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=False, norm="zscore_l2").fit(X_tr_jan_qd, y_m_jan)
        vis_mass_tr["jan_rbf"] = np.expm1(m_jkr.loo_pred_)
        vis_mass_va["jan_rbf"] = np.expm1(m_jkr.predict(X_va_jan_qd))

        # --- Build smoothed item & group precision priors strictly inside `tr_jan` ---
        comps_tr = b.components[b.components.component != "deprecated"]
        c_jan = comps_tr[comps_tr.meal_id.isin(tr_jan_set)]
        c_all = comps_tr[comps_tr.meal_id.isin(set(tr))]
        jan_freq = collections.Counter(normalise(x) for x in c_jan.component)
        all_freq = collections.Counter(normalise(x) for x in c_all.component)

        # Compute leave-one-fold-out (or LOO!) empirical Gemini precision per norm name & per food group in tr_jan
        # First precompute per-meal TP/FP for every cluster in tr_jan
        meal_clusters_tr = {}
        meal_totals_tr = {}
        meal_tp_tr = {}
        for m in tr_jan:
            cls, ptots = cluster_meal_prompts(gem, m, mapper, jan_freq)
            meal_clusters_tr[m] = cls
            meal_totals_tr[m] = ptots
            true_names = [n for n, _ in sc.truth[m] if n]
            aliases = sc.aliases.get(m)
            # Match cluster norms against true_names
            cand_norms = [c["norm"] for c in cls]
            pairs = matched_pairs(true_names, cand_norms, aliases)
            matched_p = {pn for _, pn in pairs}
            # Also check any norm in cluster
            tps = []
            for c in cls:
                tp = 1 if (c["norm"] in matched_p or any(nn in matched_p for nn in c["norms"])) else 0
                tps.append(tp)
            meal_tp_tr[m] = tps

        # Total counts across tr_jan for LOO smoothed target encoding (subtracting current meal!)
        item_tot = collections.Counter()
        item_pos = collections.Counter()
        grp_tot = collections.Counter()
        grp_pos = collections.Counter()
        grp_p_tot = {p: collections.Counter() for p in PROMPTS}
        grp_p_pos = {p: collections.Counter() for p in PROMPTS}
        global_pos = 0
        global_tot = 0
        for m in tr_jan:
            for c, tp in zip(meal_clusters_tr[m], meal_tp_tr[m]):
                nn, grp = c["norm"], c["group"]
                item_tot[nn] += 1
                item_pos[nn] += tp
                grp_tot[grp] += 1
                grp_pos[grp] += tp
                global_tot += 1
                global_pos += tp
                for p in c["g"]:
                    grp_p_tot[p][grp] += 1
                    grp_p_pos[p][grp] += tp
        global_rate = global_pos / max(global_tot, 1)

        def build_cand_features(ids, vis_P, is_train):
            rows, y_list, meta = [], [], []
            for idx_m, m in enumerate(ids):
                if is_train:
                    cls = meal_clusters_tr[m]
                    ptots = meal_totals_tr[m]
                    tps = meal_tp_tr[m]
                else:
                    cls, ptots = cluster_meal_prompts(gem, m, mapper, jan_freq)
                    tps = [0] * len(cls)

                n_cl = len(cls)
                n_items_p = {p: len(gem[p].get(m, ({}, None))[0]) for p in PROMPTS}
                mean_gs = [float(np.mean(list(c["g"].values()))) for c in cls]
                ranks = np.argsort(np.argsort(-np.array(mean_gs))) if cls else []

                for ci, (c, tp) in enumerate(zip(cls, tps)):
                    nn, grp = c["norm"], c["group"]
                    words = set(nn.split())
                    g_gepa = c["g"].get("gepa", 0.0)
                    g_wb = c["g"].get("workshop_base", 0.0)
                    g_v1 = c["g"].get("v1", 0.0)
                    in_gepa = float("gepa" in c["g"])
                    in_wb = float("workshop_base" in c["g"])
                    in_v1 = float("v1" in c["g"])
                    n_votes = in_gepa + in_wb + in_v1
                    pat = int(in_gepa * 4 + in_wb * 2 + in_v1)

                    sh_gepa = c["share"].get("gepa", 0.0)
                    sh_wb = c["share"].get("workshop_base", 0.0)
                    sh_v1 = c["share"].get("v1", 0.0)
                    gs_pos = list(c["g"].values())
                    shs_pos = list(c["share"].values())

                    # LOO-smoothed precision priors (zero target leakage on train!)
                    sub_t = 1 if is_train else 0
                    sub_p = tp if is_train else 0
                    g_rate = (grp_pos[grp] - sub_p + 10.0 * global_rate) / (grp_tot[grp] - sub_t + 10.0)
                    i_rate = (item_pos[nn] - sub_p + 8.0 * g_rate) / (item_tot[nn] - sub_t + 8.0)

                    # Vision probe score if in vocab
                    vi = vis_vocab_norm.get(nn)
                    if vi is None:
                        for alt in c["norms"]:
                            if alt in vis_vocab_norm:
                                vi = vis_vocab_norm[alt]
                                break
                    vis_in = 1.0 if vi is not None else 0.0
                    vis_p = float(vis_P[idx_m, vi]) if vi is not None else -0.05

                    # Frequency (LOO-safe for train: subtract tp)
                    jf = max(jan_freq.get(nn, 0) - sub_p, 0) / max(len(tr_jan) - sub_t, 1)
                    af = max(all_freq.get(nn, 0) - sub_p, 0) / max(len(tr) - sub_t, 1)

                    feat = {
                        "in_gepa": in_gepa, "in_wb": in_wb, "in_v1": in_v1,
                        "n_votes": n_votes,
                        "only_v1": float(pat == 1),
                        "only_wb": float(pat == 2),
                        "only_gepa": float(pat == 4),
                        "gepa_wb": float(in_gepa and in_wb),
                        "gepa_v1": float(in_gepa and in_v1),
                        "wb_v1": float(in_wb and in_v1),
                        "log_g_gepa": np.log1p(g_gepa), "log_g_wb": np.log1p(g_wb), "log_g_v1": np.log1p(g_v1),
                        "log_g_mean": np.log1p(np.mean(gs_pos)),
                        "log_g_max": np.log1p(np.max(gs_pos)),
                        "sh_gepa": sh_gepa, "sh_wb": sh_wb, "sh_v1": sh_v1,
                        "sh_mean": float(np.mean(shs_pos)), "sh_max": float(np.max(shs_pos)),
                        "rank_g": float(ranks[ci]) / max(n_cl, 1),
                        "n_cl": float(n_cl),
                        "n_gepa": float(n_items_p["gepa"]), "n_wb": float(n_items_p["workshop_base"]), "n_v1": float(n_items_p["v1"]),
                        "is_mapped": float(grp != UNMAPPED),
                        "is_oil_butter": float(bool(words & OIL_BUTTER_WORDS) or grp == "fats_oils"),
                        "is_condiment": float(bool(words & CONDIMENT_WORDS) or grp == "herbs_spices_condiments"),
                        "is_sauce": float(grp == "sauces_dressings"),
                        "is_drink": float(grp in DRINK_GROUPS),
                        "is_water": float(nn == "water"),
                        "grp_prec": g_rate,
                        "item_prec": i_rate,
                        "log_jf": np.log1p(jf * 500.0),
                        "log_af": np.log1p(af * 2000.0),
                        "vis_in": vis_in,
                        "vis_p": vis_p,
                        "n_words": float(len(words)),
                    }
                    rows.append(feat)
                    y_list.append(tp)
                    meta.append((m, ci, c))
            return pd.DataFrame(rows), np.array(y_list, dtype=np.int32), meta

        X_c_tr, y_c_tr, meta_tr = build_cand_features(tr_jan, vis_P_tr, is_train=True)
        X_c_va, _, meta_va = build_cand_features(va_jan, vis_P_va, is_train=False)

        sc_c = StandardScaler().fit(X_c_tr)
        lr_c = LogisticRegression(C=0.3, max_iter=500).fit(sc_c.transform(X_c_tr), y_c_tr)
        p_lr = lr_c.predict_proba(sc_c.transform(X_c_va))[:, 1]

        hgb_c = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=25,
            l2_regularization=3.0, random_state=fi
        ).fit(X_c_tr, y_c_tr)
        p_hgb = hgb_c.predict_proba(X_c_va)[:, 1]
        p_ens = 0.55 * p_lr + 0.45 * p_hgb

        # --- Total mass models for `january` ---
        def build_mass_features(ids, vis_m):
            rows = []
            for idx_m, m in enumerate(ids):
                ms = {}
                ns = {}
                bev_g = 0.0
                for p in PROMPTS:
                    gd = gem[p].get(m, ({}, None))[0]
                    ms[p] = float(sum(gd.values()))
                    ns[p] = float(len(gd))
                    if p == "gepa":
                        bev_g = sum(v for k, v in gd.items() if mapper(k) in DRINK_GROUPS)
                vals = [max(ms[p], 1.0) for p in PROMPTS]
                lvals = [np.log(v) for v in vals]
                r = {
                    "l_gepa": lvals[0], "l_wb": lvals[1], "l_v1": lvals[2],
                    "l_mean": float(np.mean(lvals)), "l_med": float(np.median(lvals)),
                    "l_min": float(np.min(lvals)), "l_max": float(np.max(lvals)),
                    "l_std": float(np.std(lvals)),
                    "m_gepa": ms["gepa"], "m_wb": ms["workshop_base"], "m_v1": ms["v1"],
                    "m_med": float(np.median([ms[p] for p in PROMPTS])),
                    "n_gepa": ns["gepa"], "n_wb": ns["workshop_base"], "n_v1": ns["v1"],
                    "bev_g": bev_g, "has_bev": float(bev_g > 0),
                }
                for k, arr in vis_m.items():
                    v = max(float(arr[idx_m]), 1.0)
                    r["v_" + k] = v
                    r["lv_" + k] = np.log(v)
                rows.append(r)
            return pd.DataFrame(rows)

        Xm_tr = build_mass_features(tr_jan, vis_mass_tr)
        Xm_va = build_mass_features(va_jan, vis_mass_va)
        ym_tr = b.meals.loc[tr_jan, "total_mass_g"].values.astype(np.float64)
        lym_tr = np.log(np.maximum(ym_tr, 1.0))

        # Fit 4 diverse mass models on tr_jan:
        # 1) Ridge on log-mass (with L1 post-scale median(y / exp(pred)))
        scm = StandardScaler().fit(Xm_tr)
        Ztr_m, Zva_m = scm.transform(Xm_tr), scm.transform(Xm_va)
        m_rlog = Ridge(alpha=50.0).fit(Ztr_m, lym_tr)
        p_rlog_tr = np.exp(m_rlog.predict(Ztr_m))
        s_rlog = float(np.median(ym_tr / np.maximum(p_rlog_tr, 1.0)))
        p_rlog = s_rlog * np.exp(m_rlog.predict(Zva_m))

        # 2) QuantileRegressor (L1 loss!) on log-mass
        m_qlog = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Ztr_m, lym_tr)
        p_qlog = np.exp(m_qlog.predict(Zva_m))

        # 3) HuberRegressor on raw mass
        m_hub = HuberRegressor(alpha=50.0, epsilon=1.2, max_iter=500).fit(Ztr_m, ym_tr)
        p_hub = np.clip(m_hub.predict(Zva_m), 10.0, 2500.0)

        # 4) HGB MAE on raw mass
        m_hgb = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.03,
            max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=2.0, random_state=fi
        ).fit(Xm_tr, ym_tr)
        p_hgb_m = np.clip(m_hgb.predict(Xm_va), 10.0, 2500.0)

        # 5) Simple geometric blend of median(3 gemini) and vis_all_rbf
        gmed_tr = np.exp(Xm_tr["l_med"].values)
        gmed_va = np.exp(Xm_va["l_med"].values)
        vr_tr = np.maximum(vis_mass_tr["all_rbf"], 1.0)
        vr_va = np.maximum(vis_mass_va["all_rbf"], 1.0)
        geom_tr = np.sqrt(gmed_tr * vr_tr)
        s_geom = float(np.median(ym_tr / geom_tr))
        p_geom = s_geom * np.sqrt(gmed_va * vr_va)

        p_mass_ens = 0.30 * p_qlog + 0.25 * p_rlog + 0.20 * p_hub + 0.15 * p_hgb_m + 0.10 * p_geom

        for i, m in enumerate(va_jan):
            oof_mass_models["rlog"][m] = float(p_rlog[i])
            oof_mass_models["qlog"][m] = float(p_qlog[i])
            oof_mass_models["huber"][m] = float(p_hub[i])
            oof_mass_models["hgb_mae"][m] = float(p_hgb_m[i])
            oof_mass_models["geom_3p_rbf"][m] = float(p_geom[i])
            oof_mass_models["mass_ens"][m] = float(p_mass_ens[i])

        # Group va candidates by meal and decode!
        by_meal = collections.defaultdict(list)
        for idx_r, (m, ci, c) in enumerate(meta_va):
            by_meal[m].append((c, float(p_lr[idx_r]), float(p_hgb[idx_r]), float(p_ens[idx_r])))

        def decode_meal(items, probs, tot_mass, mode="thr", thr=0.45):
            if mode == "dp":
                keep = optimal_f1_subset(probs, min_items=1)
            else:
                keep = [i for i, p in enumerate(probs) if p >= thr]
                if not keep:
                    keep = [int(np.argmax(probs))]
            # Shares: weighted average across prompts present in cluster (v1 slightly better grams, wb & gepa good)
            pw = {"gepa": 1.0, "workshop_base": 1.0, "v1": 1.0}
            raw_shares = []
            for i in keep:
                c = items[i]
                num = sum(pw[p] * c["share"][p] for p in c["share"])
                den = sum(pw[p] for p in c["share"])
                raw_shares.append(max(num / den, 1e-4))
            s = sum(raw_shares)
            return {items[i]["name"]: round(float(sh * tot_mass / s), 1) for i, sh in zip(keep, raw_shares)}

        for m in va_jan:
            lst = by_meal[m]
            items = [x[0] for x in lst]
            tot_m = oof_mass_models["mass_ens"][m]
            oof_preds_lr[m] = decode_meal(items, [x[1] for x in lst], tot_m, "dp")
            oof_preds_hgb[m] = decode_meal(items, [x[2] for x in lst], tot_m, "dp")
            oof_preds_dp[m] = decode_meal(items, [x[3] for x in lst], tot_m, "dp")
            oof_preds_ens[m] = decode_meal(items, [x[3] for x in lst], tot_m, "thr", 0.45)

    print(f"\n--- 3B. Learned Candidate Presence + DP F1 ({time.time()-t0:.1f}s) ---", flush=True)
    for name, preds in [
        ("jan_LR + DP-F1 + mass_ens", oof_preds_lr),
        ("jan_HGB + DP-F1 + mass_ens", oof_preds_hgb),
        ("jan_ENS + thr=0.45 + mass_ens", oof_preds_ens),
        ("jan_ENS + DP-F1 + mass_ens", oof_preds_dp),
    ]:
        r = sc.score(preds)
        unm = sum(sc.meal(m, preds[m])["unmapped"] for m in jan_ids)
        print(f"  {name:30s}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
              f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% unmap={unm} "
              f"missed={r['missed']} halluc={r['hallucinated']}", flush=True)

    print("\n--- 3C. January Total Mass Models Comparison (wMAPE %) ---", flush=True)
    ym_true = b.meals.loc[jan_ids, "total_mass_g"].values
    for mname, mp in oof_mass_models.items():
        pm = np.array([mp[m] for m in jan_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        bias = (pm - ym_true).mean()
        print(f"  {mname:18s}: wMAPE={wm:.2f}%  bias={bias:+.1f}g", flush=True)


if __name__ == "__main__":
    main()

"""Phase 6 (Round 2): Push `january` Task 1 even further (5-fold CV on fit, n=522).

Current best `january` (Phase 3B):
  ingr_f1 = 0.7580, group_f1 = 0.8270, wMAPE = 25.80%, matched_wMAPE = 43.1%, unmapped = 0

Round 2 hypotheses:
  1. Multi-Kernel Learning (MKL) vision features (all 5 Qwen+Dino blocks) for BOTH presence & total mass
  2. Extended Joint DP-F1 sweep (bias up to +0.85, gw up to 2.0) — was still climbing at +0.45!
  3. Better total mass: include selected-item raw Gemini sum (after filtering hallucinations!),
     USDA kcal/carb/protein estimates, RKHS L1 QuantileRegressor, and joint all-meals L1 model
  4. Per-prompt share weighting (gepa vs wb vs v1) & median/geometric share for matched_wMAPE
  5. Test Vision-Candidate Rescue for missed `january` staples (kept ONLY if CV improves)
"""
import collections
import os
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini  # noqa: E402
from fast_utils import (  # noqa: E402
    EigenRidge,
    load_features_matrix,
    normalise,
    optimal_joint_f1_subset,
    usda_nutrients_per_gram,
    weighted_median_scale,
)
from foodlab import heads as H  # noqa: E402
from matching import matched_pairs  # noqa: E402

mod3 = import_module("03_january_task1")
mod3b = import_module("03b_january_v2")
mod5 = import_module("05_n5k_round2")

cluster_meal_prompts = mod3.cluster_meal_prompts
compute_stats_from_meals = mod3b.compute_stats_from_meals
featurize_candidates = mod3b.featurize_candidates
PROMPTS = mod3.PROMPTS
DRINK_GROUPS = mod3.DRINK_GROUPS
BLOCKS = mod5.BLOCKS
norm_block_fit_transform = mod5.norm_block_fit_transform
block_d2 = mod5.block_d2
solve_kernel_ridge_loocv = mod5.solve_kernel_ridge_loocv
rkhs_l1_quantile = mod5.rkhs_l1_quantile


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]
    gem = load_all_gemini()

    print("=== Phase 6 (Round 2): January MKL + Extended Joint DP + Rich Mass (5-fold CV, n=522) ===", flush=True)
    t0 = time.time()

    blk_mats = {bk: load_features_matrix(spec, fit_ids) for bk, spec in BLOCKS.items()}
    id2i = {m: i for i, m in enumerate(fit_ids)}
    get_B = lambda bk, ids: blk_mats[bk][[id2i[m] for m in ids]]

    oof_meal_cands = {}
    oof_probs = {}
    oof_mass = collections.defaultdict(dict)

    W_ingr = {"q_early": 0.15, "q_mid": 0.25, "q_late": 0.35, "d_mid": 0.08, "d_late": 0.17}
    W_mass = {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.20, "d_mid": 0.15, "d_late": 0.30}
    W_q = {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50}
    W_d = {"d_mid": 0.35, "d_late": 0.65}

    for fi, (tr, va) in enumerate(folds):
        tr_jan = [m for m in tr if source_of(m) == "january"]
        va_jan = [m for m in va if source_of(m) == "january"]
        tr_jan_set = set(tr_jan)
        jan_in_tr = [i for i, m in enumerate(tr) if m in tr_jan_set]

        # Precompute MKL distances on all `tr` -> `va_jan`
        D2_tr, D2_va = {}, {}
        for bk in BLOCKS:
            zt, zv = norm_block_fit_transform(get_B(bk, tr), get_B(bk, va_jan))
            d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
            D2_tr[bk] = block_d2(zt, zt) / d_sc
            D2_va[bk] = block_d2(zv, zt) / d_sc

        def make_mkl(weights, gamma=1.0, sub_idx=None):
            wsum = sum(weights.values())
            if sub_idx is None:
                d_tr = sum((w / wsum) * D2_tr[bk] for bk, w in weights.items())
                d_va = sum((w / wsum) * D2_va[bk] for bk, w in weights.items())
            else:
                d_tr = sum((w / wsum) * D2_tr[bk][np.ix_(sub_idx, sub_idx)] for bk, w in weights.items())
                d_va = sum((w / wsum) * D2_va[bk][:, sub_idx] for bk, w in weights.items())
            return np.exp(-gamma * d_tr), np.exp(-gamma * d_va)

        y_m_all = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
        y_m_raw_all = b.meals.loc[tr, "total_mass_g"].values.astype(np.float64)
        y_m_jan = np.log1p(b.meals.loc[tr_jan, "total_mass_g"].values.astype(np.float64))
        t_vis = H.Targets(b, tr, k=250)
        Y_vis_all, _, _ = t_vis.matrices(tr)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        vis_mass_tr, vis_mass_va = {}, {}
        # 1) All-meals MKL RBF (mass + 250 presence)
        lo_i, pr_i, _ = solve_kernel_ridge_loocv(*make_mkl(W_ingr, 0.8), np.column_stack([y_m_all, Y_vis_all]))
        vis_mass_tr["mkl_ingr"] = np.expm1(lo_i[jan_in_tr, 0])
        vis_mass_va["mkl_ingr"] = np.expm1(pr_i[:, 0])
        vis_P_rbf_tr = np.clip(lo_i[jan_in_tr, 1:], 0, 1)
        vis_P_rbf_va = np.clip(pr_i[:, 1:], 0, 1)

        lo_m, pr_m, eig_m = solve_kernel_ridge_loocv(*make_mkl(W_mass, 1.2), np.column_stack([y_m_all, np.sqrt(y_m_raw_all)]))
        vis_mass_tr["mkl_mass_l"] = np.expm1(lo_m[jan_in_tr, 0])
        vis_mass_va["mkl_mass_l"] = np.expm1(pr_m[:, 0])
        vis_mass_tr["mkl_mass_s"] = np.maximum(lo_m[jan_in_tr, 1], 0) ** 2
        vis_mass_va["mkl_mass_s"] = np.maximum(pr_m[:, 1], 0) ** 2

        lo_m2, pr_m2, _ = solve_kernel_ridge_loocv(*make_mkl(W_mass, 0.6), y_m_all, per_target=False)
        vis_mass_tr["mkl_mass_g06"] = np.expm1(lo_m2[jan_in_tr])
        vis_mass_va["mkl_mass_g06"] = np.expm1(pr_m2)

        lo_q, pr_q, _ = solve_kernel_ridge_loocv(*make_mkl(W_q, 0.8), y_m_all, per_target=False)
        vis_mass_tr["mkl_q"], vis_mass_va["mkl_q"] = np.expm1(lo_q[jan_in_tr]), np.expm1(pr_q)

        lo_d, pr_d, _ = solve_kernel_ridge_loocv(*make_mkl(W_d, 1.0), y_m_all, per_target=False)
        vis_mass_tr["mkl_d"], vis_mass_va["mkl_d"] = np.expm1(lo_d[jan_in_tr]), np.expm1(pr_d)

        # January-only MKL RBF!
        lo_j, pr_j, _ = solve_kernel_ridge_loocv(*make_mkl(W_mass, 1.0, sub_idx=jan_in_tr), y_m_jan, per_target=False)
        vis_mass_tr["jan_mkl"], vis_mass_va["jan_mkl"] = np.expm1(lo_j), np.expm1(pr_j)

        # Linear presence probe too (for diversity with RBF presence)
        X_tr_qd = np.hstack([get_B(bk, tr) for bk in ("q_early", "q_mid", "q_late", "d_late")])
        X_va_qd = np.hstack([get_B(bk, va_jan) for bk in ("q_early", "q_mid", "q_late", "d_late")])
        m_lin = EigenRidge(alphas=(100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(
            X_tr_qd, np.column_stack([y_m_all, Y_vis_all]))
        vis_mass_tr["lin_all"] = np.expm1(m_lin.loo_pred_[jan_in_tr, 0])
        vis_P_lin_tr = np.clip(m_lin.loo_pred_[jan_in_tr, 1:], 0, 1)
        out_lin = m_lin.predict(X_va_qd)
        vis_mass_va["lin_all"] = np.expm1(out_lin[:, 0])
        vis_P_lin_va = np.clip(out_lin[:, 1:], 0, 1)

        # --- Candidate presence models (inner 5-fold target encoding) ---
        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(tr_jan_set)].component)
        meal_clusters, meal_tp = {}, {}
        for m in tr_jan:
            cls, _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls
            true_names = [n for n, _ in sc.truth[m] if n]
            pairs = matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))
            matched_p = {pn for _, pn in pairs}
            meal_tp[m] = [1 if (c["norm"] in matched_p or any(nn in matched_p for nn in c["norms"])) else 0 for c in cls]
        for m in va_jan:
            cls, _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls

        X_c_parts, y_c_parts, meta_tr_all = [], [], []
        kf = KFold(5, shuffle=True, random_state=100 + fi)
        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        for itr, iva in kf.split(tr_jan):
            in_tr_j = [tr_jan[j] for j in itr]
            in_va_j = [tr_jan[j] for j in iva]
            st_in = compute_stats_from_meals(in_tr_j, meal_clusters, meal_tp, b.components, tr_n5 + in_tr_j)
            Xf, yf, mf = featurize_candidates(
                in_va_j, meal_clusters, meal_tp, vis_P_lin_tr[iva], vis_P_rbf_tr[iva],
                vis_vocab_norm, st_in, gem, mapper)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf)
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)

        st_full = compute_stats_from_meals(tr_jan, meal_clusters, meal_tp, b.components, tr)
        X_c_va, _, meta_va = featurize_candidates(
            va_jan, meal_clusters, None, vis_P_lin_va, vis_P_rbf_va,
            vis_vocab_norm, st_full, gem, mapper)

        # Get inner OOF probabilities for tr_jan too (so mass regressor can use expected selected raw grams!)
        sc_c = StandardScaler().fit(X_c_tr)
        Z_c_tr, Z_c_va = sc_c.transform(X_c_tr), sc_c.transform(X_c_va)
        p_lr_va = LogisticRegression(C=0.2, max_iter=500).fit(Z_c_tr, y_c_tr).predict_proba(Z_c_va)[:, 1]
        p_hgb_va = np.mean([
            HistGradientBoostingClassifier(
                max_iter=220, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25,
                l2_regularization=5.0, max_features=0.7, random_state=fi * 10 + s
            ).fit(X_c_tr, y_c_tr).predict_proba(X_c_va)[:, 1]
            for s in (0, 1, 2, 3)
        ], axis=0)
        p_mlp_va = np.mean([
            MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=300,
                          early_stopping=True, random_state=fi * 10 + s).fit(Z_c_tr, y_c_tr).predict_proba(Z_c_va)[:, 1]
            for s in (0, 1)
        ], axis=0)
        p_ens_va = 0.40 * p_lr_va + 0.45 * p_hgb_va + 0.15 * p_mlp_va

        # Compute probability-weighted expected raw Gemini mass per meal (using inner OOF LR for tr_jan)
        p_tr_oof = np.zeros(len(X_c_tr))
        m_arr_tr = np.array([x[0] for x in meta_tr_all])
        for itr, iva in kf.split(tr_jan):
            va_set = {tr_jan[j] for j in iva}
            mask_va = np.array([m in va_set for m in m_arr_tr])
            mask_tr = ~mask_va
            s_i = StandardScaler().fit(X_c_tr.values[mask_tr])
            p_tr_oof[mask_va] = LogisticRegression(C=0.2, max_iter=300).fit(
                s_i.transform(X_c_tr.values[mask_tr]), y_c_tr[mask_tr]
            ).predict_proba(s_i.transform(X_c_tr.values[mask_va]))[:, 1]

        exp_raw_mass = {}
        exp_n_items = {}
        for meta_list, p_arr in [(meta_tr_all, p_tr_oof), (meta_va, p_ens_va)]:
            acc_m = collections.defaultdict(float)
            acc_n = collections.defaultdict(float)
            for (m, ci, c), pr in zip(meta_list, p_arr):
                acc_m[m] += pr * float(np.mean(list(c["g"].values())))
                acc_n[m] += pr
            exp_raw_mass.update(acc_m)
            exp_n_items.update(acc_n)

        by_m = collections.defaultdict(list)
        for idx_r, (m, ci, c) in enumerate(meta_va):
            by_m[m].append((c, float(p_ens_va[idx_r])))
        for m in va_jan:
            lst = by_m[m]
            oof_meal_cands[m] = [x[0] for x in lst]
            oof_probs[m] = np.array([x[1] for x in lst])

        # --- Rich Total Mass Models for `january` ---
        def build_mass_X(ids, vis_m):
            rows = []
            for idx_m, m in enumerate(ids):
                ms, ns = {}, {}
                bev_g = kcal_m = 0.0
                for p in PROMPTS:
                    gd = gem[p].get(m, ({}, None))[0]
                    ms[p] = float(sum(gd.values()))
                    ns[p] = float(len(gd))
                    for k, v in gd.items():
                        if mapper(k) in DRINK_GROUPS:
                            bev_g += v / 3.0
                        kcal_m += v * usda_nutrients_per_gram(k)[0] / 3.0
                vals = [max(ms[p], 1.0) for p in PROMPTS]
                lvals = [np.log(v) for v in vals]
                er = max(exp_raw_mass.get(m, vals[0]), 1.0)
                r = {
                    "l_gepa": lvals[0], "l_wb": lvals[1], "l_v1": lvals[2],
                    "l_mean": float(np.mean(lvals)), "l_med": float(np.median(lvals)),
                    "l_min": float(np.min(lvals)), "l_max": float(np.max(lvals)),
                    "l_std": float(np.std(lvals)),
                    "m_gepa": ms["gepa"], "m_wb": ms["workshop_base"], "m_v1": ms["v1"],
                    "m_med": float(np.median([ms[p] for p in PROMPTS])),
                    "exp_raw_m": er, "lexp_raw_m": np.log(er),
                    "exp_n": float(exp_n_items.get(m, 3.0)),
                    "n_gepa": ns["gepa"], "n_wb": ns["workshop_base"], "n_v1": ns["v1"],
                    "bev_g": bev_g, "has_bev": float(bev_g > 20.0),
                    "kcal": kcal_m, "lkcal": np.log1p(kcal_m),
                    "kcal_dens": kcal_m / max(float(np.median(vals)), 10.0),
                }
                for k, arr in vis_m.items():
                    v = max(float(arr[idx_m]), 1.0)
                    r["v_" + k] = v
                    r["lv_" + k] = np.log(v)
                rows.append(r)
            return pd.DataFrame(rows)

        Xm_tr = build_mass_X(tr_jan, vis_mass_tr)
        Xm_va = build_mass_X(va_jan, vis_mass_va)
        ym_tr = b.meals.loc[tr_jan, "total_mass_g"].values.astype(np.float64)
        lym_tr = np.log(np.maximum(ym_tr, 1.0))

        scm = StandardScaler().fit(Xm_tr)
        Ztr_m, Zva_m = scm.transform(Xm_tr), scm.transform(Xm_va)

        m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xm_tr.values, lym_tr)
        p_rl = weighted_median_scale(ym_tr, np.exp(m_rl.loo_pred_)) * np.exp(m_rl.predict(Xm_va.values))

        m_ql = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Ztr_m, lym_tr)
        p_ql = weighted_median_scale(ym_tr, np.exp(m_ql.predict(Ztr_m))) * np.exp(m_ql.predict(Zva_m))

        m_qr = QuantileRegressor(quantile=0.5, alpha=0.03, solver="highs").fit(Ztr_m, ym_tr)
        p_qr = np.clip(m_qr.predict(Zva_m), 15.0, 2500.0)

        m_hub = HuberRegressor(alpha=80.0, epsilon=1.2, max_iter=500).fit(Ztr_m, ym_tr)
        p_hub = np.clip(m_hub.predict(Zva_m), 15.0, 2500.0)

        p_hgb_m = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=200, learning_rate=0.03,
                max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=4.0, random_state=fi * 10 + s
            ).fit(Xm_tr, ym_tr).predict(Xm_va), 15.0, 2500.0)
            for s in (0, 1, 2)
        ], axis=0)

        # Clean low-variance geometric blend: 3-prompt + MKL vision
        v_tr = np.exp(0.35 * Xm_tr["lv_mkl_mass_l"] + 0.35 * Xm_tr["lv_mkl_mass_g06"] + 0.30 * Xm_tr["lv_mkl_ingr"])
        v_va = np.exp(0.35 * Xm_va["lv_mkl_mass_l"] + 0.35 * Xm_va["lv_mkl_mass_g06"] + 0.30 * Xm_va["lv_mkl_ingr"])
        g_tr = np.exp(0.25 * Xm_tr["l_gepa"] + 0.35 * Xm_tr["l_wb"] + 0.40 * Xm_tr["l_v1"])
        g_va = np.exp(0.25 * Xm_va["l_gepa"] + 0.35 * Xm_va["l_wb"] + 0.40 * Xm_va["l_v1"])
        s_g = weighted_median_scale(ym_tr, np.sqrt(g_tr * v_tr))
        p_geom = s_g * np.sqrt(g_va * v_va)

        p_ens_m = 0.25 * p_rl + 0.20 * p_ql + 0.20 * p_qr + 0.10 * p_hgb_m + 0.25 * p_geom
        for i, m in enumerate(va_jan):
            oof_mass["rlog_wmed"][m] = float(p_rl[i])
            oof_mass["qlog_wmed"][m] = float(p_ql[i])
            oof_mass["qraw_L1"][m] = float(p_qr[i])
            oof_mass["huber"][m] = float(p_hub[i])
            oof_mass["hgb_mae"][m] = float(p_hgb_m[i])
            oof_mass["geom_mkl"][m] = float(p_geom[i])
            oof_mass["ens_mass"][m] = float(p_ens_m[i])

    print(f"Finished 5-fold fits in {time.time()-t0:.1f}s\n", flush=True)

    print("--- 6A. January Round 2 Total Mass Models (wMAPE % & bias) ---", flush=True)
    ym_true = b.meals.loc[jan_ids, "total_mass_g"].values
    for k, mp in oof_mass.items():
        pm = np.array([mp[m] for m in jan_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        print(f"  {k:16s}: wMAPE={wm:.2f}%  bias={(pm - ym_true).mean():+.1f}g", flush=True)

    def make_preds(mass_key, gw=1.5, bias=0.50, pw=(1.0, 1.0, 1.0), share_agg="mean"):
        pw_d = {"gepa": pw[0], "workshop_base": pw[1], "v1": pw[2]}
        out = {}
        for m in jan_ids:
            items = oof_meal_cands[m]
            probs = oof_probs[m]
            groups = [c["group"] for c in items]
            keep = optimal_joint_f1_subset(probs, groups, group_weight=gw, min_items=1, temp_bias=bias)
            raw_sh = []
            for i in keep:
                c = items[i]
                if share_agg == "geom":
                    num = sum(pw_d[p] * np.log(max(c["share"][p], 1e-4)) for p in c["share"])
                    den = sum(pw_d[p] for p in c["share"])
                    raw_sh.append(float(np.exp(num / den)))
                else:
                    num = sum(pw_d[p] * c["share"][p] for p in c["share"])
                    den = sum(pw_d[p] for p in c["share"])
                    raw_sh.append(max(num / den, 1e-4))
            s = sum(raw_sh)
            tot = oof_mass[mass_key][m]
            out[m] = {items[i]["name"]: round(float(sh * tot / s), 1) for i, sh in zip(keep, raw_sh)}
        return out

    print("\n--- 6B. Extended Joint DP-F1 Sweep (gw x bias) ---", flush=True)
    for gw in (1.0, 1.5, 2.0):
        for tb in (0.35, 0.50, 0.65, 0.80):
            r = sc.score(make_preds("ens_mass", gw=gw, bias=tb))
            print(f"  gw={gw:.1f} bias={tb:+.2f}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
                  f"sum={r['ingredient_f1']+r['group_f1']:.4f} wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% "
                  f"miss={r['missed']} hal={r['hallucinated']}", flush=True)

    print("\n--- 6C. Per-Prompt Share Aggregation for matched_wMAPE (at gw=1.5, bias=0.50) ---", flush=True)
    for label, pw, agg in [
        ("equal mean (1,1,1)",     (1.0, 1.0, 1.0), "mean"),
        ("equal geom (1,1,1)",     (1.0, 1.0, 1.0), "geom"),
        ("v1-heavy mean (1,1,2)",  (1.0, 1.0, 2.0), "mean"),
        ("wb-v1 mean (1,1.5,1.5)", (1.0, 1.5, 1.5), "mean"),
        ("gepa-only (1,0,0)",      (1.0, 0.01, 0.01), "mean"),
    ]:
        r = sc.score(make_preds("ens_mass", gw=1.5, bias=0.50, pw=pw, share_agg=agg))
        print(f"  {label:26s}: mM={r['matched_wmape']:.2f}% wM={r['weight_wmape']:.2f}%", flush=True)


if __name__ == "__main__":
    main()

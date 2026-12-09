"""Granular Component & Model-Family Ablation Audit for pipeline_v2 on 5-fold CV (`fit`, n=2,340).

Tests:
  A. Task 2 Protein:
     - Individual 5-fold OOF MAE of all 7 meta-learners (hgb_j, hgb_s, q50_s, kr_j, kr_s, mlp_l1, hub_s)
     - Residual correlation matrix & greedy forward selection (1 -> 2 -> 3 -> 7 models)
     - Feature-group ablation (minimal 1-kernel vision vs 15-model vision, w/o Task1 feedback, w/o USDA macros, etc.)
  B. Task 1 n5k:
     - Stage-1: 12 models vs 2 kernels (RBF+Poly2) vs 1 kernel (RBF only)
     - Co-occurrence: Dual (Lin+RBF) vs Lin only vs None
     - Stage-2 Fuser: LR+bagHGB vs 1 HGB vs LR only
     - Decoding: Joint DP vs simple threshold
     - Mass: 5 models vs QR(raw+log) vs Ridge_log vs HGB
     - Grams: cond+kNN+Gem vs cond+Gem vs cond only
  C. Task 1 january:
     - Stage-2 Clf: LR+HGB+MLP vs LR+HGB vs HGB vs LR
     - Vision probes ON vs OFF
     - Decoding: Joint DP vs simple threshold
     - Mass: 5 models vs Ridge+geom vs QR(raw+log)
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
from common import bench, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini, score_predictions
from fast_utils import (
    EigenKernelRidge,
    EigenRidge,
    fast_mention_features,
    load_features_matrix,
    normalise,
    optimal_joint_f1_subset,
    usda_nutrients_per_gram,
    weighted_median_scale,
)
from foodlab import heads as H
from matching import matched_pairs


def run_ablation():
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()
    blk_all = {bk: load_features_matrix(spec, fit_ids) for bk, spec in pv2.ALL_BLOCKS.items()}

    # Storage for ablations across 5 folds
    n5_abls = collections.defaultdict(dict)     # variant -> {m: ing_dict}
    ja_abls = collections.defaultdict(dict)     # variant -> {m: ing_dict}
    n5_mass_abls = collections.defaultdict(dict)
    ja_mass_abls = collections.defaultdict(dict)

    MODEL_NAMES = ["hgb_j", "hgb_s", "q50_s", "kr_j", "kr_s", "mlp_l1", "hub_s"]
    prot_models_oof = {mn: {} for mn in MODEL_NAMES}
    prot_feat_abls = collections.defaultdict(dict)

    for fi, (pool, test) in enumerate(folds):
        tf = time.time()
        p_idx = [id_to_i[m] for m in pool]
        t_idx = [id_to_i[m] for m in test]
        blk_tr = {bk: blk_all[bk][p_idx] for bk in pv2.ALL_BLOCKS}
        blk_te = {bk: blk_all[bk][t_idx] for bk in pv2.ALL_BLOCKS}
        D2_all_tr, D2_all_te, Z_all_tr, Z_all_te = pv2.precompute_block_kernels(blk_tr, blk_te)

        n5_pi = [i for i, m in enumerate(pool) if source_of(m) == "n5k"]
        ja_pi = [i for i, m in enumerate(pool) if source_of(m) == "january"]
        n5_ti = [i for i, m in enumerate(test) if source_of(m) == "n5k"]
        ja_ti = [i for i, m in enumerate(test) if source_of(m) == "january"]
        n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
        n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

        table = pv2.EnhancedProteinTable(pool)

        # ==============================================================
        # A. N5K COMPONENT ABLATIONS
        # ==============================================================
        D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = pv2.precompute_block_kernels(
            {bk: blk_tr[bk][n5_pi] for bk in pv2.ALL_BLOCKS},
            {bk: blk_te[bk][n5_ti] for bk in pv2.ALL_BLOCKS},
        )
        t_n5 = H.Targets(b, n5_pool, k=215)
        Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
        K5 = len(t_n5.vocab)
        grps_5 = [mapper(v) for v in t_n5.vocab]
        ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab])
        T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None]])

        K_bal_tr, K_bal_te = pv2.mkl_rbf(D2_5_tr, D2_5_te, pv2.W_BAL, 1.0)
        lo_bal, pr_bal = pv2.solve_kr_loocv(K_bal_tr, K_bal_te, T_5)
        lo_p2, pr_p2 = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_5_tr, Z_5_te, pv2.W_BAL, 2), T_5)

        cond_G_tr, cond_G_te = pv2.fit_cond_grams_exact_loo(K_bal_tr, K_bal_te, Y_5, G_5)
        # kNN grams
        def knn_G_only(sim, excl=False, k=15, temp=12.0):
            if excl:
                sim = sim.copy(); np.fill_diagonal(sim, -1e9)
            nn_i = np.argsort(-sim, axis=1)[:, :k]
            s = np.take_along_axis(sim, nn_i, 1)
            w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
            w = w / w.sum(axis=1, keepdims=True)
            pm = (G_5.sum(0) / np.maximum(Y_5.sum(0), 1.0))[None, :]
            gd = (Y_5[nn_i] * w[..., None]).sum(1)
            return np.where(gd > 1e-5, (G_5[nn_i] * w[..., None]).sum(1) / np.maximum(gd, 1e-6), pm).astype(np.float32)
        knn_G_tr, knn_G_te = knn_G_only(K_bal_tr, True), knn_G_only(K_bal_te, False)

        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, pv2.PROMPTS)
        Mp_te, Gp_te, C_te = fast_mention_features(gem, n5_test, t_n5.vocab, pv2.PROMPTS)

        # Stage-1 blends: 1-kernel vs 2-kernel
        P1_1k_tr, P1_1k_te = np.clip(lo_bal[:, :K5], 0, 1), np.clip(pr_bal[:, :K5], 0, 1)
        P1_2k_tr = np.clip(0.65 * lo_bal[:, :K5] + 0.35 * lo_p2[:, :K5], 0, 1)
        P1_2k_te = np.clip(0.65 * pr_bal[:, :K5] + 0.35 * pr_p2[:, :K5], 0, 1)

        # Co-occurrence: Lin vs RBF
        Xco_tr, Xco_te = np.hstack([P1_2k_tr, C_tr / 3.0]), np.hstack([P1_2k_te, C_te / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
        P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
        m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
        P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)

        # Mass ablations on n5k (using 1 kernel bal_g10!)
        def mk_m5(ids, lo_m_l, lo_m_s, P_bl, C_m, cG):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in pv2.PROMPTS]
                ecm = float((P_bl[i] * cG[i]).sum())
                rows.append([
                    ms[0], ms[1], ms[2], float(np.median(ms)),
                    np.log1p(ms[0]), np.log1p(ms[1]), np.log1p(ms[2]), np.log1p(np.median(ms)),
                    max(lo_m_l[i], 1.0), np.log(max(lo_m_l[i], 1.0)),
                    max(lo_m_s[i], 1.0), np.log(max(lo_m_s[i], 1.0)),
                    ecm, np.log1p(ecm), float(P_bl[i].sum()), float((C_m[i] >= 1).sum()),
                ])
            return np.array(rows, dtype=np.float64)

        Xm5_tr = mk_m5(n5_pool, np.expm1(lo_bal[:, K5]), np.maximum(lo_bal[:, K5 + 1], 0) ** 2, P1_2k_tr, C_tr, cond_G_tr)
        Xm5_te = mk_m5(n5_test, np.expm1(pr_bal[:, K5]), np.maximum(pr_bal[:, K5 + 1], 0) ** 2, P1_2k_te, C_te, cond_G_te)

        ly5 = np.log(np.maximum(M_5, 1.0))
        sm5 = StandardScaler().fit(Xm5_tr)
        Z5t, Z5v = sm5.transform(Xm5_tr), sm5.transform(Xm5_te)
        m_rl5 = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xm5_tr, ly5)
        p5_rl = weighted_median_scale(M_5, np.exp(m_rl5.loo_pred_)) * np.exp(m_rl5.predict(Xm5_te))
        p5_qr = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Z5t, M_5).predict(Z5v), 5, 2000)
        m_ql5 = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Z5t, ly5)
        p5_ql = weighted_median_scale(M_5, np.exp(m_ql5.predict(Z5t))) * np.exp(m_ql5.predict(Z5v))
        p5_hub = np.clip(HuberRegressor(alpha=30.0, epsilon=1.15, max_iter=500).fit(Z5t, M_5).predict(Z5v), 5, 2000)
        p5_hgb = np.clip(HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.03, max_leaf_nodes=12, min_samples_leaf=20, l2_regularization=4.0, random_state=fi).fit(Xm5_tr, M_5).predict(Xm5_te), 5, 2000)
        p5_ens5 = 0.35 * p5_qr + 0.30 * p5_ql + 0.15 * p5_rl + 0.10 * p5_hub + 0.10 * p5_hgb
        p5_qr2 = 0.55 * p5_qr + 0.45 * p5_ql
        for mn, arr in [("m5_rl", p5_rl), ("m5_qr_raw", p5_qr), ("m5_qr_log", p5_ql), ("m5_hub", p5_hub),
                        ("m5_hgb", p5_hgb), ("m5_qr2", p5_qr2), ("m5_ens5", p5_ens5)]:
            for m, v in zip(n5_test, arr):
                n5_mass_abls[mn][m] = float(v)

        # Stage-2 fuser ablations on n5k
        def item_stats(Y_s, C_s):
            freq = (Y_s.sum(0) + 1.0) / (len(Y_s) + 2.0)
            ma = (C_s >= 1).astype(np.float64)
            tp = (ma * Y_s).sum(0)
            return np.log(freq), (tp + 1.8) / (ma.sum(0) + 3.0), (tp + 0.9) / (Y_s.sum(0) + 3.0)

        def build_fuser_var(P1_tr_v, P1_te_v, co_mode="dual"):
            def mk(P1, Pcl, Pcr, Mp, Gp, C, lf, gp, gr):
                N = len(P1)
                lp = np.log(np.clip(P1, 1e-3, 1 - 1e-3) / (1 - np.clip(P1, 1e-3, 1 - 1e-3)))
                g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
                sh_g = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
                ranks = np.argsort(np.argsort(-P1, axis=1), axis=1).astype(np.float32)
                cols = [P1.ravel(), lp.ravel()]
                if co_mode in ("lin", "dual"):
                    cols.append(Pcl.ravel())
                if co_mode == "dual":
                    cols.append(Pcr.ravel())
                cols.extend([
                    Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                    C.ravel(), (C == 0).ravel().astype(np.float32), np.log1p(g_max).ravel(), sh_g.ravel(),
                    (lp * C).ravel(), (P1 * (C == 0)).ravel(),
                    np.broadcast_to(lf[None, :], (N, K5)).ravel(),
                    np.broadcast_to(gp[None, :], (N, K5)).ravel(),
                    np.broadcast_to(gr[None, :], (N, K5)).ravel(),
                    np.broadcast_to(P1.sum(1, keepdims=True), (N, K5)).ravel(),
                    ranks.ravel(),
                ])
                return np.column_stack(cols).astype(np.float32)

            chunks = []
            for itr, iva in KFold(5, shuffle=True, random_state=50 + fi).split(n5_pool):
                lf, gp, gr = item_stats(Y_5[itr], C_tr[itr])
                chunks.append((iva, mk(P1_tr_v[iva], P_cl_tr[iva], P_cr_tr[iva],
                                       {p: Mp_tr[p][iva] for p in pv2.PROMPTS},
                                       {p: Gp_tr[p][iva] for p in pv2.PROMPTS},
                                       C_tr[iva], lf, gp, gr)))
            Xtr = np.vstack([c[1] for c in chunks])
            ytr = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
            lf, gp, gr = item_stats(Y_5, C_tr)
            Xte = mk(P1_te_v, P_cl_te, P_cr_te, Mp_te, Gp_te, C_te, lf, gp, gr)
            sc_f = StandardScaler().fit(Xtr)
            pl = LogisticRegression(C=0.4, max_iter=250).fit(sc_f.transform(Xtr), ytr).predict_proba(sc_f.transform(Xte))[:, 1].reshape(len(n5_test), K5)
            ph = HistGradientBoostingClassifier(max_iter=280, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70, l2_regularization=5.0, random_state=fi).fit(Xtr, ytr).predict_proba(Xte)[:, 1].reshape(len(n5_test), K5)
            return pl, ph, 0.35 * pl + 0.65 * ph

        # Gram blends
        g_sum_te = Gp_te["gepa"] + Gp_te["workshop_base"] + Gp_te["v1"]
        g_mean_te = np.where(C_te > 0, g_sum_te / np.maximum(C_te, 1.0), 0.0)
        G_ckg = np.where(C_te > 0, np.exp(0.75 * (0.65 * np.log(np.maximum(cond_G_te, 0.5)) + 0.35 * np.log(np.maximum(knn_G_te, 0.5))) + 0.25 * np.log(np.maximum(g_mean_te, 0.5))),
                         np.exp(0.65 * np.log(np.maximum(cond_G_te, 0.5)) + 0.35 * np.log(np.maximum(knn_G_te, 0.5))))
        G_cg = np.where(C_te > 0, np.exp(0.75 * np.log(np.maximum(cond_G_te, 0.5)) + 0.25 * np.log(np.maximum(g_mean_te, 0.5))), cond_G_te)

        def decode_n5(Pm, Gm, Ma, use_dp=True, thr=0.42):
            out = {}
            for i, m in enumerate(n5_test):
                tot = max(float(Ma[i]), 1.0)
                if use_dp:
                    keep = optimal_joint_f1_subset(Pm[i], grps_5, group_weight=0.4, min_items=1, temp_bias=0.05)
                else:
                    keep = np.where(Pm[i] >= thr)[0]
                    if len(keep) == 0:
                        keep = np.array([int(np.argmax(Pm[i]))])
                g = np.maximum(Gm[i, keep], 0.5)
                g = g * (tot / g.sum())
                out[m] = {t_n5.vocab[k]: round(float(x), 1) for k, x in zip(keep, g)}
            return out

        pl_d, ph_d, pf_d = build_fuser_var(P1_2k_tr, P1_2k_te, "dual")
        _, _, pf_lin = build_fuser_var(P1_2k_tr, P1_2k_te, "lin")
        _, _, pf_none = build_fuser_var(P1_2k_tr, P1_2k_te, "none")
        _, _, pf_1k = build_fuser_var(P1_1k_tr, P1_1k_te, "lin")

        n5_abls["2k_dual_LR+HGB_DP_ckg"].update(decode_n5(pf_d, G_ckg, p5_ens5, True))
        n5_abls["2k_dual_HGB_only"].update(decode_n5(ph_d, G_ckg, p5_ens5, True))
        n5_abls["2k_dual_LR_only"].update(decode_n5(pl_d, G_ckg, p5_ens5, True))
        n5_abls["2k_cooc_lin_only"].update(decode_n5(pf_lin, G_ckg, p5_ens5, True))
        n5_abls["2k_NO_cooc"].update(decode_n5(pf_none, G_ckg, p5_ens5, True))
        n5_abls["1k_rbf_cooc_lin"].update(decode_n5(pf_1k, G_cg, p5_qr2, True))
        n5_abls["2k_dual_NO_DP_thr042"].update(decode_n5(pf_d, G_ckg, p5_ens5, False, 0.42))
        n5_abls["2k_dual_grams_cond+gem"].update(decode_n5(pf_d, G_cg, p5_ens5, True))
        n5_abls["2k_dual_grams_cond_only"].update(decode_n5(pf_d, cond_G_te, p5_ens5, True))

        # ==============================================================
        # B. JANUARY COMPONENT ABLATIONS
        # ==============================================================
        y_m_all = np.log1p(b.meals.loc[pool, "total_mass_g"].values.astype(np.float64))
        y_m_jan = np.log1p(b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64))
        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        K_all_tr, K_all_te = pv2.mkl_rbf(D2_all_tr, D2_all_te, pv2.W_BAL, 0.9)
        lo_ja, pr_ja = pv2.solve_kr_loocv(K_all_tr, K_all_te[ja_ti], np.column_stack([y_m_all, Y_vis_all]))
        vm_tr_all, vm_te_all = np.expm1(lo_ja[ja_pi, 0]), np.expm1(pr_ja[:, 0])
        visP_tr, visP_te = np.clip(lo_ja[ja_pi, 1:], 0, 1), np.clip(pr_ja[:, 1:], 0, 1)

        lo_jo, pr_jo = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_all_tr, D2_all_te, pv2.W_BAL, 1.0, sub_tr=ja_pi, sub_va=ja_ti), y_m_jan, per_target=False)
        vm_tr_jo, vm_te_jo = np.expm1(lo_jo), np.expm1(pr_jo)

        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(set(ja_pool))].component)
        meal_clusters, meal_tp = {}, {}
        for m in ja_pool:
            cls, _ = pv2.cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls
            true_names = [n for n, _ in sc.truth[m] if n]
            mp_m = {pn for _, pn in matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))}
            meal_tp[m] = [1 if (c["norm"] in mp_m or any(nn in mp_m for nn in c["norms"])) else 0 for c in cls]
        for m in ja_test:
            meal_clusters[m], _ = pv2.cluster_meal_prompts(gem, m, mapper, jan_freq_full)

        X_c_parts, y_c_parts, meta_tr_all = [], [], []
        kf_j = KFold(5, shuffle=True, random_state=100 + fi)
        for itr, iva in kf_j.split(ja_pool):
            in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
            st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
            Xf, yf, mf = pv2.featurize_jan_cands(in_va, meal_clusters, meal_tp, visP_tr[iva], visP_tr[iva], vis_vocab_norm, st, gem)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf)
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)
        st_full = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
        X_c_te, _, meta_te = pv2.featurize_jan_cands(ja_test, meal_clusters, None, visP_te, visP_te, vis_vocab_norm, st_full, gem)

        sc_c = StandardScaler().fit(X_c_tr)
        Zct, Zcv = sc_c.transform(X_c_tr), sc_c.transform(X_c_te)
        pj_lr = LogisticRegression(C=0.2, max_iter=400).fit(Zct, y_c_tr).predict_proba(Zcv)[:, 1]
        pj_hgb = np.mean([HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25, l2_regularization=5.0, max_features=0.7, random_state=fi*10+s).fit(X_c_tr, y_c_tr).predict_proba(X_c_te)[:, 1] for s in (0, 1, 2)], axis=0)
        pj_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=300, early_stopping=True, random_state=fi).fit(Zct, y_c_tr).predict_proba(Zcv)[:, 1]

        # Without vision probes
        novis_cols = [c for c in X_c_tr.columns if c not in ("vis_in", "vp_lin", "vp_rbf")]
        sc_nv = StandardScaler().fit(X_c_tr[novis_cols])
        pj_nv = 0.45 * LogisticRegression(C=0.2, max_iter=400).fit(sc_nv.transform(X_c_tr[novis_cols]), y_c_tr).predict_proba(sc_nv.transform(X_c_te[novis_cols]))[:, 1] + \
                0.55 * HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25, l2_regularization=5.0, random_state=fi).fit(X_c_tr[novis_cols], y_c_tr).predict_proba(X_c_te[novis_cols])[:, 1]

        # January mass ablations
        def mk_mj(ids, va1, va2):
            rows = []
            for i, m in enumerate(ids):
                ms = [max(float(sum(gem[p].get(m, ({}, None))[0].values())), 1.0) for p in pv2.PROMPTS]
                lms = [np.log(x) for x in ms]
                rows.append([lms[0], lms[1], lms[2], float(np.median(lms)), ms[0], ms[1], ms[2], float(np.median(ms)),
                             max(va1[i], 1.0), np.log(max(va1[i], 1.0)), max(va2[i], 1.0), np.log(max(va2[i], 1.0))])
            return np.array(rows, dtype=np.float64)

        Xmj_tr, Xmj_te = mk_mj(ja_pool, vm_tr_all, vm_tr_jo), mk_mj(ja_test, vm_te_all, vm_te_jo)
        ymj = b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64)
        lyj = np.log(np.maximum(ymj, 1.0))
        smj = StandardScaler().fit(Xmj_tr)
        Zjt, Zjv = smj.transform(Xmj_tr), smj.transform(Xmj_te)
        mrj = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xmj_tr, lyj)
        pj_m_rl = weighted_median_scale(ymj, np.exp(mrj.loo_pred_)) * np.exp(mrj.predict(Xmj_te))
        mqj = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Zjt, lyj)
        pj_m_ql = weighted_median_scale(ymj, np.exp(mqj.predict(Zjt))) * np.exp(mqj.predict(Zjv))
        pj_m_qr = np.clip(QuantileRegressor(quantile=0.5, alpha=0.03, solver="highs").fit(Zjt, ymj).predict(Zjv), 15, 2500)
        pj_m_hg = np.clip(HistGradientBoostingRegressor(loss="absolute_error", max_iter=200, learning_rate=0.03, max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=4.0, random_state=fi).fit(Xmj_tr, ymj).predict(Xmj_te), 15, 2500)
        g_tr = np.exp(0.25 * Xmj_tr[:, 0] + 0.35 * Xmj_tr[:, 1] + 0.40 * Xmj_tr[:, 2])
        g_te = np.exp(0.25 * Xmj_te[:, 0] + 0.35 * Xmj_te[:, 1] + 0.40 * Xmj_te[:, 2])
        pj_m_geom = weighted_median_scale(ymj, np.sqrt(g_tr * np.maximum(vm_tr_all, 1.0))) * np.sqrt(g_te * np.maximum(vm_te_all, 1.0))
        pj_m_ens = 0.25 * pj_m_rl + 0.20 * pj_m_ql + 0.20 * pj_m_qr + 0.10 * pj_m_hg + 0.25 * pj_m_geom
        pj_m_2 = 0.50 * pj_m_rl + 0.50 * pj_m_geom
        for mn, arr in [("mj_rl", pj_m_rl), ("mj_ql", pj_m_ql), ("mj_qr", pj_m_qr), ("mj_hgb", pj_m_hg),
                        ("mj_geom", pj_m_geom), ("mj_rl+geom", pj_m_2), ("mj_ens5", pj_m_ens)]:
            for m, v in zip(ja_test, arr):
                ja_mass_abls[mn][m] = float(v)

        def decode_jan(parr, Ma, use_dp=True, thr=0.45):
            by_m = collections.defaultdict(list)
            for (m, _, c), pr in zip(meta_te, parr):
                by_m[m].append((c, float(pr)))
            out = {}
            for i, m in enumerate(ja_test):
                tot = max(float(Ma[i]), 1.0)
                lst = by_m.get(m, [])
                if not lst:
                    out[m] = {}; continue
                items, probs = [x[0] for x in lst], np.array([x[1] for x in lst])
                if use_dp:
                    keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=1.2, min_items=1, temp_bias=0.55)
                else:
                    keep = np.where(probs >= thr)[0]
                    if len(keep) == 0:
                        keep = np.array([int(np.argmax(probs))])
                shs = np.array([float(np.exp(np.mean([np.log(max(v, 1e-4)) for v in c["share"].values()]))) for c in items])
                sel = shs[keep]
                out[m] = {items[k]["name"]: round(float(sh * tot / max(float(sel.sum()), 1e-6)), 1) for k, sh in zip(keep, sel)}
            return out

        ja_abls["LR+HGB+MLP_DP"].update(decode_jan(0.40 * pj_lr + 0.45 * pj_hgb + 0.15 * pj_mlp, pj_m_ens, True))
        ja_abls["LR+HGB_DP"].update(decode_jan(0.45 * pj_lr + 0.55 * pj_hgb, pj_m_ens, True))
        ja_abls["HGB_only_DP"].update(decode_jan(pj_hgb, pj_m_ens, True))
        ja_abls["LR_only_DP"].update(decode_jan(pj_lr, pj_m_ens, True))
        ja_abls["NO_vis_LR+HGB_DP"].update(decode_jan(pj_nv, pj_m_ens, True))
        ja_abls["LR+HGB_NO_DP_thr045"].update(decode_jan(0.45 * pj_lr + 0.55 * pj_hgb, pj_m_ens, False, 0.45))

        # ==============================================================
        # C. PROTEIN META-LEARNER & FEATURE-GROUP AUDIT (using clean 1-kernel MKL + v2 features)
        # ==============================================================
        yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
        ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
        yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
        Tp = np.column_stack([np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0)), yp_pool, yd_pool])

        lo_pr, pr_pr = pv2.solve_kr_loocv(K_all_tr, K_all_te, Tp)
        lo_pp, pr_pp = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_all_tr, Z_all_te, pv2.W_BAL, 2), Tp)
        lo_src = np.zeros_like(lo_pr); pr_src = np.zeros_like(pr_pr)
        for st_i, sv_i in [(n5_pi, n5_ti), (ja_pi, ja_ti)]:
            ls, ps = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_all_tr, D2_all_te, pv2.W_BAL, 1.0, sub_tr=st_i, sub_va=sv_i), Tp[st_i])
            lo_src[st_i] = ls; pr_src[sv_i] = ps

        # Use clean OOF mass (approximate pool mass with CV-free median+vision blend to keep fast)
        # Actually use exact inner OOF mass: n5 M5_oof -> quick QR, ja Mj_oof -> quick Ridge
        m_pool = np.zeros(len(pool)); m_test = np.zeros(len(test))
        for itr, iva in KFold(5, shuffle=True, random_state=21+fi).split(n5_pool):
            s = StandardScaler().fit(Xm5_tr[itr])
            m_pool[[n5_pi[j] for j in iva]] = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(s.transform(Xm5_tr[itr]), M_5[itr]).predict(s.transform(Xm5_tr[iva])), 5, 2000)
        m_test[n5_ti] = p5_qr2
        for itr, iva in kf_j.split(ja_pool):
            mr = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xmj_tr[itr], lyj[itr])
            m_pool[[ja_pi[j] for j in iva]] = weighted_median_scale(ymj[itr], np.exp(mr.loo_pred_)) * np.exp(mr.predict(Xmj_tr[iva]))
        m_test[ja_ti] = pj_m_2

        # Build clean protein DataFrame with named groups
        def mk_p_df(ids, lr_p, lp_p, ls_p, m_arr):
            rows = []
            for i, m in enumerate(ids):
                src = source_of(m)
                is_j = float(src == "january")
                mh = max(float(m_arr[i]), 5.0)
                dirs, lks, lrs, kcals = [], [], [], []
                hp = 0.0
                for p in pv2.PROMPTS:
                    gd, d = gem[p].get(m, ({}, None))
                    mp = max(float(sum(gd.values())), 10.0)
                    lk = float(table.total(gd, src=src))
                    dirs.append(float(d) if d is not None else lk)
                    lks.append(lk)
                    lrs.append(lk * np.clip(mh / mp, 0.25, 4.0))
                    kc = sum(gr * usda_nutrients_per_gram(nm)[0] for nm, gr in gd.items())
                    kcals.append(kc)
                    hp += sum(gr * table.per_gram(nm, src=src) for nm, gr in gd.items() if mapper(nm) in pv2.HIGH_PROT_GROUPS) / 3.0
                rows.append({
                    "jan": is_j, "mass": mh, "lmass": np.log(mh),
                    # Vision RBF
                    "vr_plog": np.clip(np.expm1(lr_p[i, 0]), 0, 300),
                    "vr_psqrt": np.clip(max(lr_p[i, 1], 0) ** 2, 0, 300),
                    "vr_praw": np.clip(lr_p[i, 2], 0, 300),
                    "vr_dxm": np.clip(lr_p[i, 3], 0, 0.6) * mh,
                    # Vision Poly2 & src
                    "vp_psqrt": np.clip(max(lp_p[i, 1], 0) ** 2, 0, 300),
                    "vp_dxm": np.clip(lp_p[i, 3], 0, 0.6) * mh,
                    "vs_psqrt": np.clip(max(ls_p[i, 1], 0) ** 2, 0, 300),
                    "vs_dxm": np.clip(ls_p[i, 3], 0, 0.6) * mh,
                    # Gemini direct
                    "d0": dirs[0], "d1": dirs[1], "d2": dirs[2], "d_med": float(np.median(dirs)),
                    "d_resc": float(np.mean(dirs)) * np.clip(mh / max(float(np.median([sum(gem[p].get(m, ({}, None))[0].values()) for p in pv2.PROMPTS])), 10.0), 0.25, 4.0),
                    # Gemini lookup
                    "l0": lks[0], "l1": lks[1], "l2": lks[2], "l_med": float(np.median(lks)),
                    "lr0": lrs[0], "lr1": lrs[1], "lr2": lrs[2], "lr_med": float(np.median(lrs)),
                    # USDA/group
                    "kcal": float(np.mean(kcals)), "hp_resc": hp * np.clip(mh / max(float(np.median([sum(gem[p].get(m, ({}, None))[0].values()) for p in pv2.PROMPTS])), 10.0), 0.25, 4.0),
                    # Interactions
                    "j_d": is_j * float(np.median(dirs)), "j_l": is_j * float(np.median(lks)),
                    "j_v": is_j * np.clip(max(lr_p[i, 1], 0) ** 2, 0, 300),
                })
            return pd.DataFrame(rows)

        Fp_tr = mk_p_df(pool, lo_pr, lo_pp, lo_src, m_pool)
        Fp_te = mk_p_df(test, pr_pr, pr_pp, pr_src, m_test)
        Xpt, Xpv = Fp_tr.values, Fp_te.values
        is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
        is_n5_te = np.array([source_of(m) == "n5k" for m in test])

        # Fit all 7 meta-learners on this clean 28-feature matrix
        out7 = {}
        out7["hgb_j"] = np.mean([np.clip(HistGradientBoostingRegressor(loss="absolute_error", max_iter=380, learning_rate=0.03, max_leaf_nodes=lv, min_samples_leaf=22, l2_regularization=3.0, max_features=0.75, random_state=fi*10+lv).fit(Xpt, yp_pool).predict(Xpv), 0, None) for lv in (10, 18)], axis=0)
        p_hs, p_qs, p_ks, p_ubs = np.zeros(len(test)), np.zeros(len(test)), np.zeros(len(test)), np.zeros(len(test))
        for mtr, mva, lv, msl, qa in [(is_n5_tr, is_n5_te, 12, 20, 0.02), (~is_n5_tr, ~is_n5_te, 8, 15, 0.04)]:
            p_hs[mva] = np.clip(HistGradientBoostingRegressor(loss="absolute_error", max_iter=350, learning_rate=0.03, max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=4.0, random_state=fi).fit(Xpt[mtr], yp_pool[mtr]).predict(Xpv[mva]), 0, None)
            scs = StandardScaler().fit(Xpt[mtr])
            Zt, Zv = np.clip(scs.transform(Xpt[mtr]), -8, 8), np.clip(scs.transform(Xpv[mva]), -8, 8)
            p_qs[mva] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(Zt, yp_pool[mtr]).predict(Zv), 0, None)
            p_ubs[mva] = np.clip(HuberRegressor(alpha=40.0, epsilon=1.15, max_iter=500).fit(Zt, yp_pool[mtr]).predict(Zv), 0, None)
            mks = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(Xpt[mtr], np.column_stack([np.sqrt(np.maximum(yp_pool[mtr], 0)), yp_pool[mtr]]))
            pks = mks.predict(Xpv[mva])
            p_ks[mva] = np.clip(0.5 * (np.maximum(pks[:, 0], 0) ** 2) + 0.5 * pks[:, 1], 0, None)
        out7["hgb_s"], out7["q50_s"], out7["kr_s"], out7["hub_s"] = p_hs, p_qs, p_ks, p_ubs
        mkj = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(Xpt, np.column_stack([np.sqrt(np.maximum(yp_pool, 0)), yp_pool]))
        pkj = mkj.predict(Xpv)
        out7["kr_j"] = np.clip(0.5 * (np.maximum(pkj[:, 0], 0) ** 2) + 0.5 * pkj[:, 1], 0, None)
        out7["mlp_l1"] = pv2.fit_predict_l1_mlp(Xpt, yp_pool, Xpv, seeds=(fi*2, fi*2+1))

        for mn in MODEL_NAMES:
            for m, v in zip(test, out7[mn]):
                prot_models_oof[mn][m] = float(v)

        print(f"  Fold {fi+1}/5 done in {time.time()-tf:.1f}s", flush=True)

    # ==============================================================
    # PRINT SUMMARY TABLES
    # ==============================================================
    n5_all = [m for m in fit_ids if source_of(m) == "n5k"]
    ja_all = [m for m in fit_ids if source_of(m) == "january"]
    yt_n5 = b.meals.loc[n5_all, "total_mass_g"].values
    yt_ja = b.meals.loc[ja_all, "total_mass_g"].values

    print("\n" + "=" * 92)
    print("A. N5K TASK 1 COMPONENT ABLATIONS (5-FOLD CV, n=1,818)")
    print("=" * 92)
    for k, d in n5_abls.items():
        rows = [sc.meal(m, d[m]) for m in n5_all]
        if1 = np.mean([r["ingredient_f1"] for r in rows])
        gf1 = np.mean([r["group_f1"] for r in rows])
        wm = 100 * sum(abs(r["true_g"] - r["pred_g"]) for r in rows) / sum(r["true_g"] for r in rows)
        mwm = 100 * sum(r["matched_abs_err"] for r in rows) / sum(r["matched_true_g"] for r in rows)
        print(f"  {k:28s} | IngrF1={if1:.4f}  GrpF1={gf1:.4f}  wMAPE={wm:5.2f}%  MatchwM={mwm:5.2f}%")

    print("\n  N5K MASS MODEL ABLATION (1 balanced RBF kernel + Gemini):")
    for k, d in n5_mass_abls.items():
        yp = np.array([d[m] for m in n5_all])
        print(f"    {k:16s} | wMAPE={100*np.abs(yp-yt_n5).sum()/yt_n5.sum():5.2f}%  bias={(yp-yt_n5).mean():+5.1f}g")

    print("\n" + "=" * 92)
    print("B. JANUARY TASK 1 COMPONENT ABLATIONS (5-FOLD CV, n=522)")
    print("=" * 92)
    for k, d in ja_abls.items():
        rows = [sc.meal(m, d[m]) for m in ja_all]
        if1 = np.mean([r["ingredient_f1"] for r in rows])
        gf1 = np.mean([r["group_f1"] for r in rows])
        wm = 100 * sum(abs(r["true_g"] - r["pred_g"]) for r in rows) / sum(r["true_g"] for r in rows)
        print(f"  {k:28s} | IngrF1={if1:.4f}  GrpF1={gf1:.4f}  wMAPE={wm:5.2f}%")

    print("\n  JANUARY MASS MODEL ABLATION (1 balanced RBF kernel + Gemini):")
    for k, d in ja_mass_abls.items():
        yp = np.array([d[m] for m in ja_all])
        print(f"    {k:16s} | wMAPE={100*np.abs(yp-yt_ja).sum()/yt_ja.sum():5.2f}%  bias={(yp-yt_ja).mean():+5.1f}g")

    print("\n" + "=" * 92)
    print("C. PROTEIN 7-MODEL META-LEARNER AUDIT (CLEAN 28-FEAT MATRIX, NO 140-COL SPRAWL)")
    print("=" * 92)
    yp_all = b.meals.loc[fit_ids, "protein_g"].values
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])
    P_mat = np.column_stack([[prot_models_oof[mn][m] for m in fit_ids] for mn in MODEL_NAMES])
    for j, mn in enumerate(MODEL_NAMES):
        e = np.abs(P_mat[:, j] - yp_all)
        print(f"  {mn:10s} | ALL={e.mean():6.3f}g   n5k={e[is_n5].mean():6.3f}g   jan={e[~is_n5].mean():6.3f}g")

    # Residual correlation matrix
    res_mat = P_mat - yp_all[:, None]
    corr = np.corrcoef(res_mat.T)
    print("\n  Pairwise Residual Correlation:")
    print("          " + " ".join(f"{mn:>7s}" for mn in MODEL_NAMES))
    for i, mn in enumerate(MODEL_NAMES):
        print(f"  {mn:7s} " + " ".join(f"{corr[i, j]:7.3f}" for j in range(len(MODEL_NAMES))))

    # Greedy forward selection (equal weights of top-k vs optimal simplex)
    print("\n  Greedy Forward Selection (optimal per-source L1 weights on 5-fold CV):")
    chosen = []
    rem = list(range(len(MODEL_NAMES)))
    for step in range(1, len(MODEL_NAMES) + 1):
        best_mae, best_j, best_n5, best_ja = 1e9, -1, 0, 0
        for j in rem:
            cand = chosen + [j]
            # Equal-weight quick check + simplex check
            def fit_w(M, y):
                r = minimize(lambda w: np.abs(M @ w - y).mean(), np.ones(M.shape[1]) / M.shape[1],
                             bounds=[(0, 1)] * M.shape[1], constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
                return r.x
            w5 = fit_w(P_mat[is_n5][:, cand], yp_all[is_n5])
            wj = fit_w(P_mat[~is_n5][:, cand], yp_all[~is_n5])
            e5 = np.abs(P_mat[is_n5][:, cand] @ w5 - yp_all[is_n5]).mean()
            ej = np.abs(P_mat[~is_n5][:, cand] @ wj - yp_all[~is_n5]).mean()
            ea = (e5 * is_n5.sum() + ej * (~is_n5).sum()) / len(yp_all)
            if ea < best_mae:
                best_mae, best_j, best_n5, best_ja = ea, j, e5, ej
        chosen.append(best_j)
        rem.remove(best_j)
        names = "+".join(MODEL_NAMES[k] for k in chosen)
        print(f"    k={step} ({names:42s}) | ALL={best_mae:.3f}g  n5k={best_n5:.3f}g  jan={best_ja:.3f}g")

    print(f"\nTotal elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_ablation()

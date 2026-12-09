"""Mechanistic Backbone CKA, End-to-End 1/2/3/4-Backbone Matrix, and Component Ablation Audit.

Strict CV hygiene: ONLY uses 5-fold CV on `fit` (2,340 meals). Never touches `heldout` (583).
Designed to answer:
  1. How redundant are the 4 vision backbones (CKA matrix)?
  2. After fusing with the 3 Gemini prompts, what is the EXACT 4-metric score of every
     1-backbone, 2-backbone, 3-backbone, and 4-backbone subset?
  3. How much does every architectural piece in pipeline_v2 actually contribute
     (12 Stage-1 kernels -> 1 kernel, dual co-occurrence -> 0/1, 5 mass models -> 1/2,
      7 protein meta-learners -> 1/2, etc.)?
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

BACKBONE_BLOCKS = {
    "Q": ["q_early", "q_mid", "q_late"],
    "D": ["d_mid", "d_late"],
    "S": ["s_sem", "s_mid"],
    "C": ["c_s3", "c_s4"],
    "T": ["txt_all", "txt_items"],
}


def load_minilm(ids):
    from common import HERE as SOL_HERE
    z = np.load(os.path.join(SOL_HERE, "cache", "features", "gemini_minilm_all.npz"))
    idx = {str(m): i for i, m in enumerate(z["ids"])}
    sel = [idx[m] for m in ids]
    return {
        "txt_all": np.hstack([z["gepa_txt"][sel], z["wb_txt"][sel], z["v1_txt"][sel]]).astype(np.float32),
        "txt_items": z["items_only"][sel].astype(np.float32),
    }


def linear_cka(K1, K2):
    """Centered Kernel Alignment between two centered or uncentered Gram/kernel matrices."""
    def center(K):
        mu = K.mean(0, keepdims=True)
        return K - mu - mu.T + K.mean()
    A, B = center(K1), center(K2)
    num = np.sum(A * B)
    den = np.sqrt(np.sum(A * A) * np.sum(B * B)) + 1e-12
    return float(num / den)


def run_cka_analysis(fit_ids, blk_all):
    print("\n" + "=" * 88)
    print("1. CENTERED KERNEL ALIGNMENT (CKA) ACROSS BACKBONES (RBF gamma=1.0)")
    print("=" * 88)
    D2, _, _, _ = pv2.precompute_block_kernels(blk_all, blk_all)
    n5_idx = [i for i, m in enumerate(fit_ids) if source_of(m) == "n5k"]
    ja_idx = [i for i, m in enumerate(fit_ids) if source_of(m) == "january"]

    b_weights = {"Q": pv2.W_Q, "D": pv2.W_D, "S": pv2.W_S, "C": pv2.W_C}
    for slice_name, idx in [("ALL (2340)", None), ("n5k (1818)", n5_idx), ("january (522)", ja_idx)]:
        Ks = {}
        for bn, wb in b_weights.items():
            K, _ = pv2.mkl_rbf(D2, D2, wb, 1.0, sub_tr=idx, sub_va=idx)
            Ks[bn] = K
        print(f"\n  Backbone RBF-CKA [{slice_name}]:")
        print("        " + "  ".join(f"{b:>6s}" for b in ("Q", "D", "S", "C")))
        for b1 in ("Q", "D", "S", "C"):
            row = "  ".join(f"{linear_cka(Ks[b1], Ks[b2]):6.3f}" for b2 in ("Q", "D", "S", "C"))
            print(f"    {b1:>2s}  {row}")


def eval_backbone_subset(sub_name, active_bns, folds, fit_ids, blk_all, gem):
    """Clean, fast, unified end-to-end 5-fold CV for ANY subset of backbones!
    Uses 1 unified MKL RBF kernel (uniform per-backbone equal weight across its blocks) + 1 linear ridge
    so every backbone subset is judged fairly with zero hand-tuned advantage.
    """
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    id_to_i = {m: i for i, m in enumerate(fit_ids)}

    active_blocks = [bk for bn in active_bns for bk in BACKBONE_BLOCKS[bn]]
    # Vision backbones get equal share; if "T" (MiniLM Gemini-text) is included, give it 0.25 weight and vision 0.75
    vis_bns = [bn for bn in active_bns if bn != "T"]
    has_t = "T" in active_bns
    vis_tot = 0.75 if (has_t and vis_bns) else (1.0 if vis_bns else 0.0)
    w_map = {}
    for bn in vis_bns:
        wb = {"Q": pv2.W_Q, "D": pv2.W_D, "S": pv2.W_S, "C": pv2.W_C}[bn]
        for bk, w in wb.items():
            w_map[bk] = w * (vis_tot / len(vis_bns))
    if has_t:
        t_tot = 0.25 if vis_bns else 1.0
        w_map["txt_all"] = 0.65 * t_tot
        w_map["txt_items"] = 0.35 * t_tot

    oof_ing, oof_prot = {}, {}
    # Also track pure vision-only Stage-1 metrics!
    s1_n5_f1, s1_n5_wmape, s1_ja_wmape, s1_n5_pmae, s1_ja_pmae = [], [], [], [], []

    for fi, (pool, test) in enumerate(folds):
        p_idx = [id_to_i[m] for m in pool]
        t_idx = [id_to_i[m] for m in test]
        blk_tr = {bk: blk_all[bk][p_idx] for bk in active_blocks}
        blk_te = {bk: blk_all[bk][t_idx] for bk in active_blocks}
        D2_tr, D2_te, Z_tr, Z_te = pv2.precompute_block_kernels(blk_tr, blk_te)

        n5_pi = [i for i, m in enumerate(pool) if source_of(m) == "n5k"]
        ja_pi = [i for i, m in enumerate(pool) if source_of(m) == "january"]
        n5_ti = [i for i, m in enumerate(test) if source_of(m) == "n5k"]
        ja_ti = [i for i, m in enumerate(test) if source_of(m) == "january"]
        n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
        n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

        table = pv2.EnhancedProteinTable(pool)
        ing_pool, ing_test = {}, {}
        mass_pool = np.zeros(len(pool))
        mass_test = np.zeros(len(test))
        sp_pool = np.zeros(len(pool))
        sp_test = np.zeros(len(test))

        # --- N5K Task 1 (Clean: 1 RBF MKL + 1 Poly2 + 1 Co-oc + LR/HGB fuser + Cond Grams) ---
        D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = pv2.precompute_block_kernels(
            {bk: blk_tr[bk][n5_pi] for bk in active_blocks},
            {bk: blk_te[bk][n5_ti] for bk in active_blocks},
        )
        t_n5 = H.Targets(b, n5_pool, k=215)
        Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
        K5 = len(t_n5.vocab)
        grps_5 = [mapper(v) for v in t_n5.vocab]
        ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab])
        T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None]])

        K5_tr, K5_te = pv2.mkl_rbf(D2_5_tr, D2_5_te, w_map, 1.0)
        lo_r, pr_r = pv2.solve_kr_loocv(K5_tr, K5_te, T_5)
        lo_p2, pr_p2 = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_5_tr, Z_5_te, w_map, 2), T_5)

        P1_tr = np.clip(0.65 * lo_r[:, :K5] + 0.35 * lo_p2[:, :K5], 0, 1)
        P1_te = np.clip(0.65 * pr_r[:, :K5] + 0.35 * pr_p2[:, :K5], 0, 1)
        M1_tr = 0.5 * np.expm1(lo_r[:, K5]) + 0.5 * (np.maximum(lo_r[:, K5 + 1], 0) ** 2)
        M1_te = 0.5 * np.expm1(pr_r[:, K5]) + 0.5 * (np.maximum(pr_r[:, K5 + 1], 0) ** 2)

        # Raw vision metrics on n5_test
        Y5_te, _, M5_te_gt = t_n5.matrices(n5_test)
        pred_bin = (P1_te > 0.35).astype(float)
        tp_s = (pred_bin * Y5_te).sum(1)
        f1_s = np.where(pred_bin.sum(1) + Y5_te.sum(1) > 0, 2 * tp_s / np.maximum(pred_bin.sum(1) + Y5_te.sum(1), 1), 1.0)
        s1_n5_f1.append(float(f1_s.mean()))
        s1_n5_wmape.append(float(100 * np.abs(M1_te - M5_te_gt).sum() / M5_te_gt.sum()))

        cond_G_tr, cond_G_te = pv2.fit_cond_grams_exact_loo(K5_tr, K5_te, Y_5, G_5)
        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, pv2.PROMPTS)
        Mp_te, Gp_te, C_te = fast_mention_features(gem, n5_test, t_n5.vocab, pv2.PROMPTS)

        # Single Linear Co-occurrence
        Xco_tr, Xco_te = np.hstack([P1_tr, C_tr / 3.0]), np.hstack([P1_te, C_te / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
        P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)

        # Clean n5k mass (QR raw + QR log)
        def mk_m5(M_l, M_s, P_bl, C_m, cG, ids):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in pv2.PROMPTS]
                ecm = float((P_bl[i] * cG[i]).sum())
                rows.append([
                    ms[0], ms[1], ms[2], float(np.median(ms)),
                    np.log1p(ms[0]), np.log1p(ms[1]), np.log1p(ms[2]), np.log1p(np.median(ms)),
                    max(M_l[i], 1.0), np.log(max(M_l[i], 1.0)),
                    max(M_s[i], 1.0), np.log(max(M_s[i], 1.0)),
                    ecm, np.log1p(ecm), float(P_bl[i].sum()), float((C_m[i] >= 1).sum()),
                ])
            return np.array(rows, dtype=np.float64)

        Xm5_tr = mk_m5(np.expm1(lo_r[:, K5]), np.maximum(lo_r[:, K5 + 1], 0) ** 2, P1_tr, C_tr, cond_G_tr, n5_pool)
        Xm5_te = mk_m5(np.expm1(pr_r[:, K5]), np.maximum(pr_r[:, K5 + 1], 0) ** 2, P1_te, C_te, cond_G_te, n5_test)

        def fit_m_simple(Xtr, ytr, Xva):
            ly = np.log(np.maximum(ytr, 1.0))
            s = StandardScaler().fit(Xtr)
            Zt, Zv = s.transform(Xtr), s.transform(Xva)
            p1 = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Zt, ytr).predict(Zv), 5, 2000)
            mq = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Zt, ly)
            p2 = weighted_median_scale(ytr, np.exp(mq.predict(Zt))) * np.exp(mq.predict(Zv))
            return 0.55 * p1 + 0.45 * p2

        M5_oof = np.zeros(len(n5_pool))
        for itr, iva in KFold(5, shuffle=True, random_state=21 + fi).split(n5_pool):
            M5_oof[iva] = fit_m_simple(Xm5_tr[itr], M_5[itr], Xm5_tr[iva])
        M5_te_hat = fit_m_simple(Xm5_tr, M_5, Xm5_te)

        # Clean Stage-2 fuser (HGB + LR)
        def item_stats(Y_s, C_s):
            freq = (Y_s.sum(0) + 1.0) / (len(Y_s) + 2.0)
            ma = (C_s >= 1).astype(np.float64)
            tp = (ma * Y_s).sum(0)
            return np.log(freq), (tp + 1.8) / (ma.sum(0) + 3.0), (tp + 0.9) / (Y_s.sum(0) + 3.0)

        def mk_fuser(Pr, Pp2, Pbl, Pcl, Mp, Gp, C, lf, gp, gr, Mh):
            N = len(Pbl)
            lp = np.log(np.clip(Pbl, 1e-3, 1 - 1e-3) / (1 - np.clip(Pbl, 1e-3, 1 - 1e-3)))
            g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
            sh_g = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
            ranks = np.argsort(np.argsort(-Pbl, axis=1), axis=1).astype(np.float32)
            return np.column_stack([
                Pr.ravel(), Pp2.ravel(), Pbl.ravel(), lp.ravel(), Pcl.ravel(),
                Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                C.ravel(), (C == 0).ravel().astype(np.float32), np.log1p(g_max).ravel(), sh_g.ravel(),
                (lp * C).ravel(), (Pbl * (C == 0)).ravel(),
                np.broadcast_to(lf[None, :], (N, K5)).ravel(),
                np.broadcast_to(gp[None, :], (N, K5)).ravel(),
                np.broadcast_to(gr[None, :], (N, K5)).ravel(),
                np.broadcast_to(Pbl.sum(1, keepdims=True), (N, K5)).ravel(),
                np.broadcast_to(np.log1p(np.maximum(Mh, 1.0))[:, None], (N, K5)).ravel(),
                ranks.ravel(),
            ]).astype(np.float32)

        chunks = []
        for itr, iva in KFold(5, shuffle=True, random_state=50 + fi).split(n5_pool):
            lf, gp, gr = item_stats(Y_5[itr], C_tr[itr])
            chunks.append((iva, mk_fuser(lo_r[iva, :K5], lo_p2[iva, :K5], P1_tr[iva], P_cl_tr[iva],
                                         {p: Mp_tr[p][iva] for p in pv2.PROMPTS},
                                         {p: Gp_tr[p][iva] for p in pv2.PROMPTS},
                                         C_tr[iva], lf, gp, gr, M5_oof[iva])))
        Xf_tr = np.vstack([c[1] for c in chunks])
        yf_tr = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
        lf, gp, gr = item_stats(Y_5, C_tr)
        Xf_te = mk_fuser(pr_r[:, :K5], pr_p2[:, :K5], P1_te, P_cl_te, Mp_te, Gp_te, C_te, lf, gp, gr, M5_te_hat)

        sf = StandardScaler().fit(Xf_tr)
        p_lr = LogisticRegression(C=0.4, max_iter=250).fit(sf.transform(Xf_tr), yf_tr).predict_proba(sf.transform(Xf_te))[:, 1].reshape(len(n5_test), K5)
        p_hg = HistGradientBoostingClassifier(max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70, l2_regularization=5.0, random_state=fi).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1].reshape(len(n5_test), K5)
        P5_te = 0.35 * p_lr + 0.65 * p_hg

        P5_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
        for ci, (iva, Xsub) in enumerate(chunks):
            Xo = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
            yo = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
            si = StandardScaler().fit(Xo)
            pl = LogisticRegression(C=0.4, max_iter=200).fit(si.transform(Xo), yo).predict_proba(si.transform(Xsub))[:, 1].reshape(len(iva), K5)
            ph = HistGradientBoostingClassifier(max_iter=220, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70, l2_regularization=5.0, random_state=ci).fit(Xo, yo).predict_proba(Xsub)[:, 1].reshape(len(iva), K5)
            P5_oof[iva] = 0.35 * pl + 0.65 * ph

        def bl_g(cG, Gp, C):
            gs = Gp["gepa"] + Gp["workshop_base"] + Gp["v1"]
            gm = np.where(C > 0, gs / np.maximum(C, 1.0), 0.0)
            return np.where(C > 0, np.exp(0.75 * np.log(np.maximum(cG, 0.5)) + 0.25 * np.log(np.maximum(gm, 0.5))), cG)

        G5_tr, G5_te = bl_g(cond_G_tr, Gp_tr, C_tr), bl_g(cond_G_te, Gp_te, C_te)
        for ids, gidxs, Pm, Gm, Ma, oi, om, osp in [
            (n5_pool, n5_pi, P5_oof, G5_tr, M5_oof, ing_pool, mass_pool, sp_pool),
            (n5_test, n5_ti, P5_te, G5_te, M5_te_hat, ing_test, mass_test, sp_test),
        ]:
            for i, (m, gi) in enumerate(zip(ids, gidxs)):
                tot = max(float(Ma[i]), 1.0)
                keep = optimal_joint_f1_subset(Pm[i], grps_5, group_weight=0.4, min_items=1, temp_bias=0.05)
                g = np.maximum(Gm[i, keep], 0.5)
                g = g * (tot / g.sum())
                oi[m] = {t_n5.vocab[k]: round(float(x), 1) for k, x in zip(keep, g)}
                om[gi] = tot
                eg = Pm[i] * np.maximum(Gm[i], 0.5)
                osp[gi] = float((eg * (tot / max(float(eg.sum()), 1e-6)) * ppg_5).sum())

        # --- JANUARY Task 1 (Clean: 1 all-meals RBF MKL + 1 jan-only MKL + LR/HGB) ---
        y_m_all = np.log1p(b.meals.loc[pool, "total_mass_g"].values.astype(np.float64))
        y_m_jan = np.log1p(b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64))
        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        K_all_tr, K_all_te = pv2.mkl_rbf(D2_tr, D2_te, w_map, 0.9)
        lo_ja, pr_ja = pv2.solve_kr_loocv(K_all_tr, K_all_te[ja_ti], np.column_stack([y_m_all, Y_vis_all]))
        vm_tr_all, vm_te_all = np.expm1(lo_ja[ja_pi, 0]), np.expm1(pr_ja[:, 0])
        visP_tr, visP_te = np.clip(lo_ja[ja_pi, 1:], 0, 1), np.clip(pr_ja[:, 1:], 0, 1)

        lo_jo, pr_jo = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_tr, D2_te, w_map, 1.0, sub_tr=ja_pi, sub_va=ja_ti), y_m_jan, per_target=False)
        vm_tr_jo, vm_te_jo = np.expm1(lo_jo), np.expm1(pr_jo)

        ymj_te_gt = b.meals.loc[ja_test, "total_mass_g"].values.astype(np.float64)
        s1_ja_wmape.append(float(100 * np.abs(vm_te_all - ymj_te_gt).sum() / ymj_te_gt.sum()))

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

        X_c_parts, y_c_parts, meta_tr_all, f_row = [], [], [], []
        kf_j = KFold(5, shuffle=True, random_state=100 + fi)
        for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
            in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
            st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
            Xf, yf, mf = pv2.featurize_jan_cands(in_va, meal_clusters, meal_tp, visP_tr[iva], visP_tr[iva], vis_vocab_norm, st, gem)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf); f_row.extend([fi_j] * len(Xf))
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)
        f_row = np.array(f_row)
        st_full = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
        X_c_te, _, meta_te = pv2.featurize_jan_cands(ja_test, meal_clusters, None, visP_te, visP_te, vis_vocab_norm, st_full, gem)

        def fit_jan_clf(Xtr, ytr, Xva, s=0):
            sc_c = StandardScaler().fit(Xtr)
            pl = LogisticRegression(C=0.2, max_iter=400).fit(sc_c.transform(Xtr), ytr).predict_proba(sc_c.transform(Xva))[:, 1]
            ph = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25, l2_regularization=5.0, random_state=s).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
            return 0.45 * pl + 0.55 * ph

        p_ja_oof = np.zeros(len(X_c_tr))
        for fi_j in range(5):
            mv = f_row == fi_j
            p_ja_oof[mv] = fit_jan_clf(X_c_tr.iloc[~mv], y_c_tr[~mv], X_c_tr.iloc[mv], s=fi_j)
        p_ja_te = fit_jan_clf(X_c_tr, y_c_tr, X_c_te, s=99)

        # Clean january mass (Ridge log + QR log + QR raw + geom)
        def mk_mj(ids, va1, va2):
            rows = []
            for i, m in enumerate(ids):
                ms = [max(float(sum(gem[p].get(m, ({}, None))[0].values())), 1.0) for p in pv2.PROMPTS]
                lms = [np.log(x) for x in ms]
                rows.append([
                    lms[0], lms[1], lms[2], float(np.median(lms)),
                    ms[0], ms[1], ms[2], float(np.median(ms)),
                    max(va1[i], 1.0), np.log(max(va1[i], 1.0)),
                    max(va2[i], 1.0), np.log(max(va2[i], 1.0)),
                ])
            return np.array(rows, dtype=np.float64)

        Xmj_tr, Xmj_te = mk_mj(ja_pool, vm_tr_all, vm_tr_jo), mk_mj(ja_test, vm_te_all, vm_te_jo)
        ymj = b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64)

        def fit_mj_simple(Xtr, ytr, Xva):
            ly = np.log(np.maximum(ytr, 1.0))
            sc_m = StandardScaler().fit(Xtr)
            Zt, Zv = sc_m.transform(Xtr), sc_m.transform(Xva)
            mr = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xtr, ly)
            p1 = weighted_median_scale(ytr, np.exp(mr.loo_pred_)) * np.exp(mr.predict(Xva))
            mq = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Zt, ly)
            p2 = weighted_median_scale(ytr, np.exp(mq.predict(Zt))) * np.exp(mq.predict(Zv))
            p3 = np.clip(QuantileRegressor(quantile=0.5, alpha=0.03, solver="highs").fit(Zt, ytr).predict(Zv), 15, 2500)
            return 0.40 * p1 + 0.35 * p2 + 0.25 * p3

        Mj_oof = np.zeros(len(ja_pool))
        for itr, iva in kf_j.split(ja_pool):
            Mj_oof[iva] = fit_mj_simple(Xmj_tr[itr], ymj[itr], Xmj_tr[iva])
        Mj_te_hat = fit_mj_simple(Xmj_tr, ymj, Xmj_te)

        for ids, gidxs, mlist, parr, Ma, oi, om, osp in [
            (ja_pool, ja_pi, meta_tr_all, p_ja_oof, Mj_oof, ing_pool, mass_pool, sp_pool),
            (ja_test, ja_ti, meta_te, p_ja_te, Mj_te_hat, ing_test, mass_test, sp_test),
        ]:
            by_m = collections.defaultdict(list)
            for (m, _, c), pr in zip(mlist, parr):
                by_m[m].append((c, float(pr)))
            for i, (m, gi) in enumerate(zip(ids, gidxs)):
                tot = max(float(Ma[i]), 1.0)
                om[gi] = tot
                lst = by_m.get(m, [])
                if not lst:
                    oi[m] = {}; continue
                items, probs = [x[0] for x in lst], np.array([x[1] for x in lst])
                keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=1.2, min_items=1, temp_bias=0.55)
                shs = np.array([float(np.exp(np.mean([np.log(max(v, 1e-4)) for v in c["share"].values()]))) for c in items])
                sel = shs[keep]
                oi[m] = {items[k]["name"]: round(float(sh * tot / max(float(sel.sum()), 1e-6)), 1) for k, sh in zip(keep, sel)}
                eg = probs * shs
                eg = eg * (tot / max(float(eg.sum()), 1e-6))
                osp[gi] = float((eg * np.array([table.per_gram(c["name"], src="january") for c in items])).sum())

        # --- PROTEIN (Clean: 1 joint MKL RBF + 1 Poly2 + 1 src MKL -> HGB + QR50) ---
        yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
        ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
        yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
        Tp = np.column_stack([np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0)), yp_pool, yd_pool])

        lo_pr, pr_pr = pv2.solve_kr_loocv(K_all_tr, K_all_te, Tp)
        lo_pp, pr_pp = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_tr, Z_te, w_map, 2), Tp)

        # Raw vision protein MAE on test
        yp_te_gt = b.meals.loc[test, "protein_g"].values.astype(np.float64)
        vp_raw_te = np.clip(0.5 * np.expm1(pr_pr[:, 0]) + 0.5 * (np.maximum(pr_pr[:, 1], 0) ** 2), 0, 300)
        s1_n5_pmae.append(float(np.abs(vp_raw_te[n5_ti] - yp_te_gt[n5_ti]).mean()))
        s1_ja_pmae.append(float(np.abs(vp_raw_te[ja_ti] - yp_te_gt[ja_ti]).mean()))

        def mk_prot_X(ids, lr_p, lp_p, ing_d, m_arr, sp_arr):
            rows = []
            for i, m in enumerate(ids):
                src = source_of(m)
                mh = max(float(m_arr[i]), 5.0)
                lk_t1 = float(table.total(ing_d.get(m, {}), src=src))
                dirs, lks, lrs = [], [], []
                for p in pv2.PROMPTS:
                    gd, d = gem[p].get(m, ({}, None))
                    mp = max(float(sum(gd.values())), 10.0)
                    lk = float(table.total(gd, src=src))
                    dirs.append(float(d) if d is not None else lk)
                    lks.append(lk)
                    lrs.append(lk * np.clip(mh / mp, 0.25, 4.0))
                rows.append([
                    float(src == "january"), mh, np.log(mh), lk_t1, float(sp_arr[i]),
                    np.clip(np.expm1(lr_p[i, 0]), 0, 300), np.clip(max(lr_p[i, 1], 0) ** 2, 0, 300),
                    np.clip(lr_p[i, 2], 0, 300), np.clip(lr_p[i, 3], 0, 0.6) * mh,
                    np.clip(np.expm1(lp_p[i, 0]), 0, 300), np.clip(max(lp_p[i, 1], 0) ** 2, 0, 300),
                    np.clip(lp_p[i, 3], 0, 0.6) * mh,
                    dirs[0], dirs[1], dirs[2], float(np.median(dirs)),
                    lks[0], lks[1], lks[2], float(np.median(lks)),
                    lrs[0], lrs[1], lrs[2], float(np.median(lrs)),
                ])
            return np.array(rows, dtype=np.float64)

        Xp_tr = mk_prot_X(pool, lo_pr, lo_pp, ing_pool, mass_pool, sp_pool)
        Xp_te = mk_prot_X(test, pr_pr, pr_pp, ing_test, mass_test, sp_test)
        is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
        is_n5_te = np.array([source_of(m) == "n5k" for m in test])

        # Clean 2-family protein stacker (HGB joint + QR50 per-source)
        p_hgb = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=350, learning_rate=0.03,
                max_leaf_nodes=14, min_samples_leaf=22, l2_regularization=3.0, random_state=fi * 10 + s
            ).fit(Xp_tr, yp_pool).predict(Xp_te), 0, None)
            for s in (0, 1)
        ], axis=0)
        p_q50 = np.zeros(len(test))
        for mtr, mte, qa in [(is_n5_tr, is_n5_te, 0.02), (~is_n5_tr, ~is_n5_te, 0.04)]:
            s = StandardScaler().fit(Xp_tr[mtr])
            p_q50[mte] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(
                np.clip(s.transform(Xp_tr[mtr]), -8, 8), yp_pool[mtr]).predict(np.clip(s.transform(Xp_te[mte]), -8, 8)), 0, None)
        p_hat = 0.5 * p_hgb + 0.5 * p_q50

        oof_ing.update(ing_test)
        oof_prot.update(dict(zip(test, np.round(p_hat, 1))))

    res = score_predictions(fit_ids, oof_ing, oof_prot)
    vis_stats = dict(
        v_n5_f1=np.mean(s1_n5_f1), v_n5_wm=np.mean(s1_n5_wmape),
        v_ja_wm=np.mean(s1_ja_wmape), v_n5_pm=np.mean(s1_n5_pmae), v_ja_pm=np.mean(s1_ja_pmae),
    )
    return res, vis_stats


if __name__ == "__main__":
    t0 = time.time()
    fit_ids = get_fit_ids()
    folds = get_cv_folds()
    gem = load_all_gemini()
    blk_all = {bk: load_features_matrix(spec, fit_ids) for bk, spec in pv2.ALL_BLOCKS.items()}
    blk_all.update(load_minilm(fit_ids))

    print("\n" + "=" * 114)
    print("END-TO-END POST-GEMINI-FUSION BACKBONE MATRIX (5-FOLD CV, SIMPLIFIED 2-KERNEL / 2-MODEL PIPELINE)")
    print("=" * 114)
    print(f"{'Subset':12s} | {'InF1':>6s} {'GrF1':>6s} {'wMAPE':>6s} {'P_MAE':>6s} | "
          f"{'n5_F1':>6s} {'n5_wM':>6s} {'n5_PM':>6s} | {'ja_F1':>6s} {'ja_wM':>6s} {'ja_PM':>6s} | "
          f"{'vis_n5w':>7s} {'vis_jaw':>7s} {'vis_jaP':>7s}")
    print("-" * 114)

    subsets = [
        # 1-backbone
        ("1B: Q",        ["Q"]),
        ("1B: D",        ["D"]),
        ("1B: S",        ["S"]),
        ("1B: C",        ["C"]),
        # 2-backbone
        ("2B: Q+D",      ["Q", "D"]),
        ("2B: Q+S",      ["Q", "S"]),
        ("2B: Q+C",      ["Q", "C"]),
        # 3-backbone
        ("3B: Q+D+S",    ["Q", "D", "S"]),
        # 4-backbone
        ("4B: Q+D+S+C",  ["Q", "D", "S", "C"]),
        # Multi-modal (+ MiniLM Gemini-Text)
        ("1B: Q+T",      ["Q", "T"]),
        ("2B: Q+D+T",    ["Q", "D", "T"]),
        ("2B: Q+S+T",    ["Q", "S", "T"]),
        ("4B: QDSC+T",   ["Q", "D", "S", "C", "T"]),
    ]
    for name, bns in subsets:
        ts = time.time()
        res, vs = eval_backbone_subset(name, bns, folds, fit_ids, blk_all, gem)
        a, n5, ja = res["all"], res["n5k"], res["january"]
        print(f"{name:12s} | {a['ingr_f1']:6.4f} {a['group_f1']:6.4f} {a['wMAPE']:5.2f}% {a['prot_mae']:6.3f} | "
              f"{n5['ingr_f1']:6.4f} {n5['wMAPE']:5.2f}% {n5['prot_mae']:6.3f} | "
              f"{ja['ingr_f1']:6.4f} {ja['wMAPE']:5.2f}% {ja['prot_mae']:6.3f} | "
              f"{vs['v_n5_wm']:6.2f}% {vs['v_ja_wm']:6.2f}% {vs['v_ja_pm']:6.2f}g  ({time.time()-ts:.0f}s)", flush=True)

    print(f"\nTotal elapsed: {time.time()-t0:.1f}s", flush=True)

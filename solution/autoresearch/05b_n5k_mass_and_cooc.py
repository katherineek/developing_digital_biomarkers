"""Phase 5B: Fix exact-LOO `cond_G` + push `n5k` mass <10.4% & Stage-2.5 iterative co-occurrence (5-fold CV, n=1,818)."""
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
    fast_mention_features,
    load_features_matrix,
    optimal_f1_subset,
    optimal_joint_f1_subset,
    weighted_median_scale,
)
from foodlab import heads as H  # noqa: E402

mod5 = import_module("05_n5k_round2")
PROMPTS = mod5.PROMPTS
BLOCKS = mod5.BLOCKS
norm_block_fit_transform = mod5.norm_block_fit_transform
block_d2 = mod5.block_d2
solve_kernel_ridge_loocv = mod5.solve_kernel_ridge_loocv


def fit_cond_grams_exact_loo(K_tr, K_va, Y_tr, G_tr):
    """Conditional log(G) per vocab item with EXACT LOO predictions on train (zero in-sample leak!)."""
    n_tr, K = Y_tr.shape
    n_va = K_va.shape[0]
    G_loo = np.zeros((n_tr, K), dtype=np.float32)
    G_va = np.zeros((n_va, K), dtype=np.float32)
    alphas = (0.15, 0.5, 1.5, 5.0)

    for j in range(K):
        pos = np.where(Y_tr[:, j] > 0.5)[0]
        if len(pos) == 0:
            G_loo[:, j] = 10.0
            G_va[:, j] = 10.0
            continue
        y = np.log(np.maximum(G_tr[pos, j], 0.5))
        ym = float(y.mean())
        if len(pos) < 8:
            val = float(np.exp(ym))
            G_loo[:, j] = val
            G_va[:, j] = val
            continue
        Kp = K_tr[np.ix_(pos, pos)]
        m_p = len(pos)
        ev, Q = np.linalg.eigh(Kp)
        ev = np.maximum(ev, 0.0)
        Qty = Q.T @ (y - ym)
        Q2 = Q ** 2
        best_a, best_loss, best_loo_pos = 0.5, 1e18, None
        for a in alphas:
            f = ev / (ev + a)
            hd = np.clip((1.0 / m_p) + Q2 @ f, 0.0, 0.995)
            err = (Q @ ((1.0 - f) * Qty)) / (1.0 - hd)
            loss = float(np.abs(err).mean())
            if loss < best_loss:
                best_loss, best_a, best_loo_pos = loss, a, y - err
        c = Q @ (Qty / (ev + best_a))
        G_va[:, j] = np.clip(np.exp(ym + K_va[:, pos] @ c), 0.5, 1000.0)
        # Non-positive train rows are already out-of-sample; replace positive rows with EXACT LOO!
        pred_tr = ym + K_tr[:, pos] @ c
        pred_tr[pos] = best_loo_pos
        G_loo[:, j] = np.clip(np.exp(pred_tr), 0.5, 1000.0)
    return G_loo, G_va


def main():
    b = bench()
    sc = get_scorer()
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]
    gem = load_all_gemini()

    print("=== Phase 5B: Exact-LOO Cond-G + Clean MKL+Lin Mass + Stage-2.5 Cooc (5-fold CV, n=1,818) ===", flush=True)
    t0 = time.time()

    blk_mats = {bk: load_features_matrix(spec, n5_ids) for bk, spec in BLOCKS.items()}
    id2i = {m: i for i, m in enumerate(n5_ids)}
    get_B = lambda bk, ids: blk_mats[bk][[id2i[m] for m in ids]]

    oof_vocabs, oof_groups = {}, {}
    oof_P = collections.defaultdict(dict)
    oof_G = {}
    oof_M = collections.defaultdict(dict)

    for fi, (tr, va) in enumerate(folds):
        ft0 = time.time()
        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        va_n5 = [m for m in va if source_of(m) == "n5k"]
        t_n5 = H.Targets(b, tr_n5, k=215)
        Y_tr, G_tr, M_tr = t_n5.matrices(tr_n5)
        K = len(t_n5.vocab)
        grps = [sc.mapper(v) for v in t_n5.vocab]
        for m in va_n5:
            oof_vocabs[m] = t_n5.vocab
            oof_groups[m] = grps

        D2_tr, D2_va, Z_tr_b, Z_va_b = {}, {}, {}, {}
        for bk in BLOCKS:
            zt, zv = norm_block_fit_transform(get_B(bk, tr_n5), get_B(bk, va_n5))
            Z_tr_b[bk], Z_va_b[bk] = zt, zv
            d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
            D2_tr[bk] = block_d2(zt, zt) / d_sc
            D2_va[bk] = block_d2(zv, zt) / d_sc

        def make_mkl(weights, gamma=1.0):
            wsum = sum(weights.values())
            d_tr = sum((w / wsum) * D2_tr[bk] for bk, w in weights.items())
            d_va = sum((w / wsum) * D2_va[bk] for bk, w in weights.items())
            return np.exp(-gamma * d_tr), np.exp(-gamma * d_va)

        def make_poly(weights, deg=2):
            wsum = sum(weights.values())
            dot_tr = sum((w / wsum) * (Z_tr_b[bk] @ Z_tr_b[bk].T) for bk, w in weights.items())
            dot_va = sum((w / wsum) * (Z_va_b[bk] @ Z_tr_b[bk].T) for bk, w in weights.items())
            return (1.0 + dot_tr) ** deg, (1.0 + dot_va) ** deg

        lM = np.log1p(M_tr)[:, None]
        sM = np.sqrt(M_tr)[:, None]
        T_all = np.hstack([Y_tr, lM, sM])

        W_ingr = {"q_early": 0.15, "q_mid": 0.25, "q_late": 0.35, "d_mid": 0.08, "d_late": 0.17}
        W_mass = {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.20, "d_mid": 0.15, "d_late": 0.30}
        W_bal  = {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.30, "d_mid": 0.10, "d_late": 0.25}
        W_q    = {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50}
        W_d    = {"d_mid": 0.35, "d_late": 0.65}

        s1_P_tr, s1_P_va = {}, {}
        s1_M_tr, s1_M_va = {}, {}

        K_bal_tr, K_bal_va = make_mkl(W_bal, 1.0)
        for mname, Ktr, Kva in [
            ("mkl_ingr_g05", *make_mkl(W_ingr, 0.5)),
            ("mkl_ingr_g10", *make_mkl(W_ingr, 1.0)),
            ("mkl_bal_g10",  K_bal_tr, K_bal_va),
            ("mkl_mass_g10", *make_mkl(W_mass, 1.0)),
            ("mkl_mass_g20", *make_mkl(W_mass, 2.0)),
            ("mkl_poly2",    *make_poly(W_ingr, 2)),
            ("mkl_q_g06",    *make_mkl(W_q, 0.6)),
            ("mkl_d_g10",    *make_mkl(W_d, 1.0)),
        ]:
            lo, pr, _ = solve_kernel_ridge_loocv(Ktr, Kva, T_all)
            s1_P_tr[mname], s1_P_va[mname] = lo[:, :K], pr[:, :K]
            s1_M_tr[mname + "_l"], s1_M_va[mname + "_l"] = np.expm1(lo[:, K]), np.expm1(pr[:, K])
            s1_M_tr[mname + "_s"], s1_M_va[mname + "_s"] = np.maximum(lo[:, K + 1], 0) ** 2, np.maximum(pr[:, K + 1], 0) ** 2

        # Also add linear zscore Ridge (adds linear diversity to MKL!)
        Xtr_lin = np.hstack([get_B(bk, tr_n5) for bk in ("q_early", "q_mid", "q_late", "d_late")])
        Xva_lin = np.hstack([get_B(bk, va_n5) for bk in ("q_early", "q_mid", "q_late", "d_late")])
        m_lin = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(Xtr_lin, T_all)
        lo_lin, pr_lin = m_lin.loo_pred_, m_lin.predict(Xva_lin)
        s1_P_tr["lin_qd"], s1_P_va["lin_qd"] = lo_lin[:, :K], pr_lin[:, :K]
        s1_M_tr["lin_qd_l"], s1_M_va["lin_qd_l"] = np.expm1(lo_lin[:, K]), np.expm1(pr_lin[:, K])
        s1_M_tr["lin_qd_s"], s1_M_va["lin_qd_s"] = np.maximum(lo_lin[:, K + 1], 0) ** 2, np.maximum(pr_lin[:, K + 1], 0) ** 2

        # kNN on K_bal
        sim_tr = K_bal_tr.copy(); np.fill_diagonal(sim_tr, -1e9)
        def knn_sim(sim, k=15, temp=12.0):
            nn = np.argsort(-sim, axis=1)[:, :k]
            s = np.take_along_axis(sim, nn, 1)
            w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
            w = w / w.sum(axis=1, keepdims=True)
            P = (Y_tr[nn] * w[..., None]).sum(1)
            pos_mean = (G_tr.sum(0) / np.maximum(Y_tr.sum(0), 1.0))[None, :]
            gd = (Y_tr[nn] * w[..., None]).sum(1)
            G = np.where(gd > 1e-5, (G_tr[nn] * w[..., None]).sum(1) / np.maximum(gd, 1e-6), pos_mean)
            M = np.expm1((np.log1p(M_tr)[nn] * w).sum(1))
            return P.astype(np.float32), G.astype(np.float32), M.astype(np.float32)

        knn_P_tr, knn_G_tr, knn_M_tr = knn_sim(sim_tr)
        knn_P_va, knn_G_va, knn_M_va = knn_sim(K_bal_va)
        s1_P_tr["knn"], s1_P_va["knn"] = knn_P_tr, knn_P_va
        s1_M_tr["knn"], s1_M_va["knn"] = knn_M_tr, knn_M_va

        # EXACT-LOO conditional grams!
        cond_G_tr, cond_G_va = fit_cond_grams_exact_loo(K_bal_tr, K_bal_va, Y_tr, G_tr)

        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, tr_n5, t_n5.vocab, PROMPTS)
        Mp_va, Gp_va, C_va = fast_mention_features(gem, va_n5, t_n5.vocab, PROMPTS)

        P1_tr_bl = (0.25 * s1_P_tr["mkl_ingr_g05"] + 0.20 * s1_P_tr["mkl_ingr_g10"]
                    + 0.18 * s1_P_tr["mkl_poly2"] + 0.14 * s1_P_tr["mkl_bal_g10"]
                    + 0.10 * s1_P_tr["mkl_q_g06"] + 0.08 * s1_P_tr["lin_qd"] + 0.05 * s1_P_tr["knn"]).clip(0, 1)
        P1_va_bl = (0.25 * s1_P_va["mkl_ingr_g05"] + 0.20 * s1_P_va["mkl_ingr_g10"]
                    + 0.18 * s1_P_va["mkl_poly2"] + 0.14 * s1_P_va["mkl_bal_g10"]
                    + 0.10 * s1_P_va["mkl_q_g06"] + 0.08 * s1_P_va["lin_qd"] + 0.05 * s1_P_va["knn"]).clip(0, 1)

        # --- CLEAN TOTAL MASS STACKER (zero in-sample leak!) ---
        def build_mass_X(s1_M, P_bl, C_mat, cond_G, ids):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in PROMPTS]
                lms = [np.log1p(max(x, 0.0)) for x in ms]
                ecm = float((P_bl[i] * cond_G[i]).sum())
                r = {
                    "g_gepa": ms[0], "g_wb": ms[1], "g_v1": ms[2], "g_med": float(np.median(ms)),
                    "lg_gepa": lms[0], "lg_wb": lms[1], "lg_v1": lms[2], "lg_med": float(np.median(lms)),
                    "exp_n_items": float(P_bl[i].sum()), "n_gem_items": float((C_mat[i] >= 1).sum()),
                    "exp_cond_mass": ecm, "lexp_cond_mass": float(np.log1p(ecm)),
                }
                for mk, arr in s1_M.items():
                    v = max(float(arr[i]), 1.0)
                    r["m_" + mk] = v
                    r["lm_" + mk] = np.log(v)
                rows.append(r)
            return pd.DataFrame(rows)

        Xm_tr = build_mass_X(s1_M_tr, P1_tr_bl, C_tr, cond_G_tr, tr_n5)
        Xm_va = build_mass_X(s1_M_va, P1_va_bl, C_va, cond_G_va, va_n5)
        ym_tr = M_tr.astype(np.float64)
        lym_tr = np.log(np.maximum(ym_tr, 1.0))

        scm = StandardScaler().fit(Xm_tr)
        Ztr_m, Zva_m = scm.transform(Xm_tr), scm.transform(Xm_va)

        m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xm_tr.values, lym_tr)
        p_rl = weighted_median_scale(ym_tr, np.exp(m_rl.loo_pred_)) * np.exp(m_rl.predict(Xm_va.values))

        p_qr = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Ztr_m, ym_tr).predict(Zva_m), 5.0, 2000.0)
        m_ql = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr_m, lym_tr)
        p_ql = weighted_median_scale(ym_tr, np.exp(m_ql.predict(Ztr_m))) * np.exp(m_ql.predict(Zva_m))
        p_hub = np.clip(HuberRegressor(alpha=30.0, epsilon=1.15, max_iter=500).fit(Ztr_m, ym_tr).predict(Zva_m), 5.0, 2000.0)
        p_hgb_m = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, learning_rate=0.03,
                max_leaf_nodes=12, min_samples_leaf=20, l2_regularization=4.0, random_state=fi * 10 + s
            ).fit(Xm_tr, ym_tr).predict(Xm_va), 5.0, 2000.0)
            for s in (0, 1, 2)
        ], axis=0)
        p_mass_ens = 0.35 * p_qr + 0.30 * p_ql + 0.15 * p_rl + 0.10 * p_hub + 0.10 * p_hgb_m

        # Also test mass WITHOUT exp_cond_mass to confirm zero leak!
        cols_no_ecm = [c for c in Xm_tr.columns if "cond_mass" not in c]
        scm2 = StandardScaler().fit(Xm_tr[cols_no_ecm])
        p_qr_noecm = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(
            scm2.transform(Xm_tr[cols_no_ecm]), ym_tr).predict(scm2.transform(Xm_va[cols_no_ecm])), 5.0, 2000.0)

        # Stage 1.5 Co-occurrence
        X_cooc_tr = np.hstack([P1_tr_bl, C_tr / 3.0])
        X_cooc_va = np.hstack([P1_va_bl, C_va / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(X_cooc_tr, Y_tr)
        P_cl_tr, P_cl_va = m_cl.loo_pred_, m_cl.predict(X_cooc_va)
        m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(X_cooc_tr, Y_tr)
        P_cr_tr, P_cr_va = m_cr.loo_pred_, m_cr.predict(X_cooc_va)

        # Stage 2 Fuser + Stage 2.5 iterative co-occurrence!
        def item_stats(Y_sub, C_sub):
            n_s = len(Y_sub)
            freq = (Y_sub.sum(0) + 1.0) / (n_s + 2.0)
            m_any = (C_sub >= 1).astype(np.float64)
            tp = (m_any * Y_sub).sum(0)
            return np.log(freq), (tp + 3.0 * 0.6) / (m_any.sum(0) + 3.0), (tp + 3.0 * 0.3) / (Y_sub.sum(0) + 3.0)

        def build_fuser_X(P_dict, P_bl, P_cl, P_cr, Mp, Gp, C, ids, lf, gp, gr, M_hat):
            N = len(ids)
            sum_p = np.broadcast_to(P_bl.sum(1, keepdims=True), (N, K))
            max_p = np.broadcast_to(P_bl.max(1, keepdims=True), (N, K))
            n_gem = np.broadcast_to((C >= 1).sum(1, keepdims=True).astype(np.float32), (N, K))
            l_mass = np.broadcast_to(np.log1p(np.maximum(M_hat, 1.0))[:, None], (N, K))
            ranks = np.argsort(np.argsort(-P_bl, axis=1), axis=1).astype(np.float32)
            g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
            sh_gem = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
            lf_b, gp_b, gr_b = np.broadcast_to(lf[None, :], (N, K)), np.broadcast_to(gp[None, :], (N, K)), np.broadcast_to(gr[None, :], (N, K))
            vis_stack = np.stack([P_dict["mkl_ingr_g05"], P_dict["mkl_ingr_g10"], P_dict["mkl_bal_g10"],
                                  P_dict["mkl_poly2"], P_dict["mkl_q_g06"], P_dict["lin_qd"]], axis=0)
            lp = np.log(np.clip(P_bl, 1e-3, 1 - 1e-3) / (1 - np.clip(P_bl, 1e-3, 1 - 1e-3)))
            return np.column_stack([
                P_dict["mkl_ingr_g05"].ravel(), P_dict["mkl_ingr_g10"].ravel(),
                P_dict["mkl_bal_g10"].ravel(), P_dict["mkl_mass_g10"].ravel(),
                P_dict["mkl_poly2"].ravel(), P_dict["mkl_q_g06"].ravel(),
                P_dict["mkl_d_g10"].ravel(), P_dict["lin_qd"].ravel(), P_dict["knn"].ravel(),
                P_bl.ravel(), lp.ravel(), P_cl.ravel(), P_cr.ravel(), vis_stack.std(0).ravel(),
                Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                C.ravel(), (C == 0).ravel().astype(np.float32),
                np.log1p(g_max).ravel(), sh_gem.ravel(),
                (lp * C).ravel(), (P_bl * (C == 0)).ravel(), (P_bl * gr_b).ravel(), ((C >= 1) * gp_b).ravel(),
                lf_b.ravel(), gp_b.ravel(), gr_b.ravel(),
                sum_p.ravel(), max_p.ravel(), n_gem.ravel(), l_mass.ravel(), ranks.ravel(),
            ]).astype(np.float32)

        kf_in = KFold(5, shuffle=True, random_state=50 + fi)
        Xf_tr_by_idx = [None] * len(tr_n5)
        Xf_chunks = []
        for itr, iva in kf_in.split(tr_n5):
            lf_i, gp_i, gr_i = item_stats(Y_tr[itr], C_tr[itr])
            Xf_sub = build_fuser_X({k: v[iva] for k, v in s1_P_tr.items()}, P1_tr_bl[iva], P_cl_tr[iva], P_cr_tr[iva],
                                   {p: Mp_tr[p][iva] for p in PROMPTS}, {p: Gp_tr[p][iva] for p in PROMPTS},
                                   C_tr[iva], [tr_n5[j] for j in iva], lf_i, gp_i, gr_i, s1_M_tr["mkl_mass_g10_l"][iva])
            Xf_chunks.append((iva, Xf_sub))

        Xf_tr = np.vstack([c[1] for c in Xf_chunks])
        yf_tr = np.concatenate([Y_tr[c[0]].ravel().astype(np.int32) for c in Xf_chunks])
        lf_f, gp_f, gr_f = item_stats(Y_tr, C_tr)
        Xf_va = build_fuser_X(s1_P_va, P1_va_bl, P_cl_va, P_cr_va, Mp_va, Gp_va, C_va, va_n5,
                              lf_f, gp_f, gr_f, s1_M_va["mkl_mass_g10_l"])

        sc_f = StandardScaler().fit(Xf_tr)
        p_lr_va = LogisticRegression(C=0.4, max_iter=300).fit(sc_f.transform(Xf_tr), yf_tr).predict_proba(sc_f.transform(Xf_va))[:, 1].reshape(len(va_n5), K)
        p_hgb_va = np.mean([
            HistGradientBoostingClassifier(
                max_iter=320, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=fi * 30 + lv
            ).fit(Xf_tr, yf_tr).predict_proba(Xf_va)[:, 1].reshape(len(va_n5), K)
            for lv in (23, 35, 47)
        ], axis=0)
        p2_va = 0.35 * p_lr_va + 0.65 * p_hgb_va

        # Stage 2.5: Out-of-fold P2 on tr_n5 -> RBF co-occurrence refinement!
        p2_tr_oof = np.zeros((len(tr_n5), K), dtype=np.float32)
        for ci, (iva, Xf_sub) in enumerate(Xf_chunks):
            X_ot = np.vstack([c[1] for j, c in enumerate(Xf_chunks) if j != ci])
            y_ot = np.concatenate([Y_tr[c[0]].ravel().astype(np.int32) for j, c in enumerate(Xf_chunks) if j != ci])
            m_h2 = HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, random_state=fi * 10 + ci
            ).fit(X_ot, y_ot)
            p2_tr_oof[iva] = m_h2.predict_proba(Xf_sub)[:, 1].reshape(len(iva), K)

        m_cooc2 = EigenKernelRidge("rbf", 0.8, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore_l2").fit(p2_tr_oof, Y_tr)
        p25_va = np.clip(m_cooc2.predict(p2_va), 0.0, 1.0)
        p2_plus_25 = 0.85 * p2_va + 0.15 * p25_va

        gem_g_sum = Gp_va["gepa"] + Gp_va["workshop_base"] + Gp_va["v1"]
        gem_g_mean = np.where(C_va > 0, gem_g_sum / np.maximum(C_va, 1.0), 0.0)
        base_g = np.exp(0.65 * np.log(np.maximum(cond_G_va, 0.5)) + 0.35 * np.log(np.maximum(knn_G_va, 0.5)))
        blended_g = np.where(C_va > 0, np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(gem_g_mean, 0.5))), base_g)

        for i, m in enumerate(va_n5):
            oof_P["p2"][m] = p2_va[i]
            oof_P["p2_plus_25"][m] = p2_plus_25[i]
            oof_G[m] = blended_g[i]
            oof_M["mkl_mass_raw"][m] = float(s1_M_va["mkl_mass_g10_l"][i])
            oof_M["rlog_wmed"][m] = float(p_rl[i])
            oof_M["qraw_L1"][m] = float(p_qr[i])
            oof_M["qraw_no_ecm"][m] = float(p_qr_noecm[i])
            oof_M["qlog_wmed"][m] = float(p_ql[i])
            oof_M["huber"][m] = float(p_hub[i])
            oof_M["hgb_mae"][m] = float(p_hgb_m[i])
            oof_M["mass_ens"][m] = float(p_mass_ens[i])

        print(f"  Fold {fi+1}/5 done in {time.time()-ft0:.1f}s", flush=True)

    print(f"\nTotal time: {time.time()-t0:.1f}s\n", flush=True)
    ym_true = b.meals.loc[n5_ids, "total_mass_g"].values
    print("--- 5B-1. Clean n5k Total Mass Models (wMAPE % & bias) ---", flush=True)
    for k, mp in oof_M.items():
        pm = np.array([mp[m] for m in n5_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        print(f"  {k:16s}: wMAPE={wm:.2f}%  bias={(pm - ym_true).mean():+.1f}g", flush=True)

    print("\n--- 5B-2. Stage-2 vs Stage-2.5 Co-occurrence ---", flush=True)
    for pkey in ("p2", "p2_plus_25"):
        for gw, tb in [(0.4, 0.0), (0.4, 0.1)]:
            preds = {}
            for m in n5_ids:
                keep = optimal_joint_f1_subset(oof_P[pkey][m], oof_groups[m], group_weight=gw, min_items=1, temp_bias=tb)
                g = np.maximum(oof_G[m][keep], 0.5)
                g = g * (max(oof_M["mass_ens"][m], 1.0) / g.sum())
                preds[m] = {oof_vocabs[m][i]: round(float(x), 1) for i, x in zip(keep, g)}
            r = sc.score(preds)
            print(f"  {pkey:12s} gw={gw} tb={tb:+.1f}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
                  f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}%", flush=True)


if __name__ == "__main__":
    main()

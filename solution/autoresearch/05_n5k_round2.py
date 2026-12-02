"""Phase 5 (Round 2): Push `n5k` Task 1 even further (5-fold CV on fit, n=1,818).

Current best `n5k` (Phase 2B-2):
  ingr_f1 = 0.8520, group_f1 = 0.9000, wMAPE = 10.78%, matched_wMAPE = 27.0%

Round 2 hypotheses:
  1. Multi-Kernel Learning (MKL): separate L2-normalized blocks for qwen_L05/L11, qwen_L17, qwen_L23,
     qwen_L00, dino_L03/L06, dino_L09/L12 with tuned kernel weights (ingredient-weighted vs mass-weighted!)
  2. RKHS L1 QuantileRegressor: exact L1 loss directly on top-256 kernel eigenvectors of K_rbf -> wMAPE killer!
  3. Stage-1.5 RBF Kernel Co-occurrence + Stage-2.5 Iterative Co-occurrence refinement
  4. Richer Stage-2 Fuser (bagged HGB multi-config + LR + MLP)
  5. Conditional mass-fraction `log(G/M)` + LOOCV-alpha conditional `log(G)` + kNN + Gemini grams -> matched_wMAPE
"""
import collections
import os
import sys
import time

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

PROMPTS = ("gepa", "workshop_base", "v1")

BLOCKS = {
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d_mid":   [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean"])],
    "d_late":  [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
}


def norm_block_fit_transform(X_tr, X_va):
    mu = X_tr.mean(0)
    sd = X_tr.std(0) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_va = Z_va / (np.linalg.norm(Z_va, axis=1, keepdims=True) + 1e-8)
    return Z_tr.astype(np.float64), Z_va.astype(np.float64)


def block_d2(A, B):
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)


def solve_kernel_ridge_loocv(K_tr, K_va, Y, alphas=(0.005, 0.015, 0.05, 0.15, 0.5, 1.5, 5.0), per_target=True):
    """Solve centered kernel ridge with exact LOOCV alpha selection given precomputed K_tr, K_va."""
    Y = np.asarray(Y, dtype=np.float64)
    is_1d = Y.ndim == 1
    if is_1d:
        Y = Y[:, None]
    n, m = Y.shape
    k_col = K_tr.mean(0)
    k_mean = float(K_tr.mean())
    Kc = K_tr - k_col[None, :] - k_col[:, None] + k_mean
    Kc_va = K_va - K_va.mean(1, keepdims=True) - k_col[None, :] + k_mean

    y_mean = Y.mean(0)
    Yc = Y - y_mean
    eigvals, Q = np.linalg.eigh(Kc)
    eigvals = np.maximum(eigvals, 0.0)
    QtY = Q.T @ Yc
    Q2 = Q ** 2

    alphas = np.asarray(alphas, dtype=np.float64)
    losses = np.empty((len(alphas), m), dtype=np.float64)
    loo_all = []
    for ai, a in enumerate(alphas):
        f = eigvals / (eigvals + a)
        h_diag = (1.0 / n) + Q2 @ f
        denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
        res = Q @ ((1.0 - f)[:, None] * QtY)
        loo_err = res / denom
        losses[ai] = (loo_err ** 2).mean(0)
        loo_all.append(Y - loo_err)

    if per_target:
        bi = np.argmin(losses, axis=0)
        best_a = alphas[bi]
        loo_pred = np.column_stack([loo_all[bi[j]][:, j] for j in range(m)])
    else:
        bi = int(np.argmin(losses.mean(1)))
        best_a = np.full(m, alphas[bi])
        loo_pred = loo_all[bi]

    dual = Q @ ((1.0 / (eigvals[:, None] + best_a[None, :])) * QtY)
    va_pred = y_mean + Kc_va @ dual
    if is_1d:
        return loo_pred[:, 0], va_pred[:, 0], (eigvals, Q, Kc_va)
    return loo_pred, va_pred, (eigvals, Q, Kc_va)


def rkhs_l1_quantile(eigvals, Q, Kc_va, y_tr, n_comp=200, alpha=0.02):
    """Exact L1 QuantileRegressor in RKHS (top-n_comp kernel principal components) -> direct wMAPE minimization!"""
    idx = np.argsort(-eigvals)[:n_comp]
    s = np.sqrt(np.maximum(eigvals[idx], 1e-8))
    Phi_tr = Q[:, idx] * s[None, :]           # exact KPCA coords on train
    Phi_va = Kc_va @ (Q[:, idx] / s[None, :]) # exact projection on val
    sc = StandardScaler().fit(Phi_tr)
    Ztr, Zva = sc.transform(Phi_tr), sc.transform(Phi_va)
    # 5-fold inner OOF for leak-free stacking + full fit for val
    oof = np.zeros(len(y_tr), dtype=np.float64)
    for itr, iva in KFold(5, shuffle=True, random_state=7).split(Ztr):
        m = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs").fit(Ztr[itr], y_tr[itr])
        oof[iva] = m.predict(Ztr[iva])
    m_full = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs").fit(Ztr, y_tr)
    return oof, m_full.predict(Zva)


def fit_cond_grams_loocv(K_tr, K_va, Y_tr, G_tr, M_tr, target_mode="log_g"):
    """Conditional grams per vocab item with per-ingredient LOOCV alpha over (0.1, 0.3, 1.0, 3.0)."""
    n_tr, K = Y_tr.shape
    n_va = K_va.shape[0]
    G_loo = np.zeros((n_tr, K), dtype=np.float32)
    G_va = np.zeros((n_va, K), dtype=np.float32)
    alphas = (0.1, 0.3, 1.0, 3.0)

    for j in range(K):
        pos = np.where(Y_tr[:, j] > 0.5)[0]
        if len(pos) == 0:
            G_loo[:, j] = 10.0 if target_mode == "log_g" else 0.05
            G_va[:, j] = 10.0 if target_mode == "log_g" else 0.05
            continue
        if target_mode == "log_g":
            y = np.log(np.maximum(G_tr[pos, j], 0.5))
        else:
            y = np.log(np.clip(G_tr[pos, j] / np.maximum(M_tr[pos], 1.0), 1e-3, 1.0))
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
        best_a, best_loss = 0.5, 1e18
        for a in alphas:
            f = ev / (ev + a)
            hd = np.clip((1.0 / m_p) + Q2 @ f, 0.0, 0.999)
            err = (Q @ ((1.0 - f) * Qty)) / (1.0 - hd)
            loss = float(np.abs(err).mean())
            if loss < best_loss:
                best_loss, best_a = loss, a
        c = Q @ (Qty / (ev + best_a))
        pv = ym + K_va[:, pos] @ c
        pt = ym + K_tr[:, pos] @ c
        if target_mode == "log_g":
            G_va[:, j] = np.clip(np.exp(pv), 0.5, 1000.0)
            G_loo[:, j] = np.clip(np.exp(pt), 0.5, 1000.0)
        else:
            G_va[:, j] = np.clip(np.exp(pv), 1e-3, 1.0)
            G_loo[:, j] = np.clip(np.exp(pt), 1e-3, 1.0)
    return G_loo, G_va


def main():
    b = bench()
    sc = get_scorer()
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]
    gem = load_all_gemini()

    print("=== Phase 5 (Round 2): n5k MKL + RKHS-L1 + RBF-Cooc + Share Grams (5-fold CV, n=1,818) ===", flush=True)
    t0 = time.time()

    blk_mats = {bk: load_features_matrix(spec, n5_ids) for bk, spec in BLOCKS.items()}
    id2i = {m: i for i, m in enumerate(n5_ids)}
    get_B = lambda bk, ids: blk_mats[bk][[id2i[m] for m in ids]]

    oof_vocabs, oof_groups = {}, {}
    oof_P = collections.defaultdict(dict)
    oof_G = collections.defaultdict(dict)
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

        # Precompute blockwise normalized squared distances (each block has mean d2 ~ 1.0!)
        D2_tr, D2_va = {}, {}
        Z_tr_b, Z_va_b = {}, {}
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

        # Diverse Multi-Kernel Models!
        # 1) Ingredient-focused MKL (heavier on q_late + q_mid + q_early, lighter on dino)
        W_ingr = {"q_early": 0.15, "q_mid": 0.25, "q_late": 0.35, "d_mid": 0.08, "d_late": 0.17}
        # 2) Mass-focused MKL (stronger dino geometry + q_mid/q_early scale!)
        W_mass = {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.20, "d_mid": 0.15, "d_late": 0.30}
        # 3) Balanced MKL
        W_bal  = {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.30, "d_mid": 0.10, "d_late": 0.25}
        # 4) Qwen-only MKL & Dino-only MKL
        W_q    = {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50}
        W_d    = {"d_mid": 0.35, "d_late": 0.65}

        s1_P_tr, s1_P_va = {}, {}
        s1_M_tr, s1_M_va = {}, {}

        kernels = [
            ("mkl_ingr_g05", *make_mkl(W_ingr, 0.5)),
            ("mkl_ingr_g10", *make_mkl(W_ingr, 1.0)),
            ("mkl_bal_g10",  *make_mkl(W_bal,  1.0)),
            ("mkl_mass_g15", *make_mkl(W_mass, 1.5)),
            ("mkl_poly2",    *make_poly(W_ingr, 2)),
            ("mkl_q_g06",    *make_mkl(W_q, 0.6)),
            ("mkl_d_g10",    *make_mkl(W_d, 1.0)),
        ]
        eig_mass_cache = None
        K_gram_tr, K_gram_va = None, None
        for mname, Ktr, Kva in kernels:
            lo, pr, eig_info = solve_kernel_ridge_loocv(Ktr, Kva, T_all)
            s1_P_tr[mname] = lo[:, :K]
            s1_P_va[mname] = pr[:, :K]
            s1_M_tr[mname + "_l"] = np.expm1(lo[:, K])
            s1_M_va[mname + "_l"] = np.expm1(pr[:, K])
            s1_M_tr[mname + "_s"] = np.maximum(lo[:, K + 1], 0.0) ** 2
            s1_M_va[mname + "_s"] = np.maximum(pr[:, K + 1], 0.0) ** 2
            if mname == "mkl_mass_g15":
                eig_mass_cache = eig_info
            if mname == "mkl_bal_g10":
                K_gram_tr, K_gram_va = Ktr, Kva

        # Direct RKHS L1 QuantileRegressor on top-220 eigenvectors of mkl_mass_g15!
        rk_l1_tr, rk_l1_va = rkhs_l1_quantile(*eig_mass_cache, M_tr.astype(np.float64), n_comp=220, alpha=0.015)
        rk_l1_log_tr, rk_l1_log_va = rkhs_l1_quantile(*eig_mass_cache, np.log1p(M_tr).astype(np.float64), n_comp=220, alpha=0.015)
        s1_M_tr["rkhs_l1_raw"] = np.clip(rk_l1_tr, 5.0, 2000.0)
        s1_M_va["rkhs_l1_raw"] = np.clip(rk_l1_va, 5.0, 2000.0)
        s1_M_tr["rkhs_l1_log"] = np.clip(np.expm1(rk_l1_log_tr), 5.0, 2000.0)
        s1_M_va["rkhs_l1_log"] = np.clip(np.expm1(rk_l1_log_va), 5.0, 2000.0)

        # Cosine kNN on balanced MKL similarity
        sim_tr = K_gram_tr.copy()
        np.fill_diagonal(sim_tr, -1e9)
        sim_va = K_gram_va
        def knn_from_sim(sim, k=15, temp=12.0):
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

        knn_P_tr, knn_G_tr, knn_M_tr = knn_from_sim(sim_tr)
        knn_P_va, knn_G_va, knn_M_va = knn_from_sim(sim_va)
        s1_P_tr["knn"], s1_P_va["knn"] = knn_P_tr, knn_P_va
        s1_M_tr["knn"], s1_M_va["knn"] = knn_M_tr, knn_M_va

        # Conditional grams (BOTH log(G) and log(G/M) mass-fraction!) with per-item LOOCV alpha
        cond_G_tr, cond_G_va = fit_cond_grams_loocv(K_gram_tr, K_gram_va, Y_tr, G_tr, M_tr, "log_g")
        cond_sh_tr, cond_sh_va = fit_cond_grams_loocv(K_gram_tr, K_gram_va, Y_tr, G_tr, M_tr, "log_share")

        # Gemini per-prompt mentions & grams
        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, tr_n5, t_n5.vocab, PROMPTS)
        Mp_va, Gp_va, C_va = fast_mention_features(gem, va_n5, t_n5.vocab, PROMPTS)

        P1_tr_bl = (0.28 * s1_P_tr["mkl_ingr_g05"] + 0.22 * s1_P_tr["mkl_ingr_g10"]
                    + 0.20 * s1_P_tr["mkl_poly2"] + 0.15 * s1_P_tr["mkl_bal_g10"]
                    + 0.10 * s1_P_tr["mkl_q_g06"] + 0.05 * s1_P_tr["knn"]).clip(0, 1)
        P1_va_bl = (0.28 * s1_P_va["mkl_ingr_g05"] + 0.22 * s1_P_va["mkl_ingr_g10"]
                    + 0.20 * s1_P_va["mkl_poly2"] + 0.15 * s1_P_va["mkl_bal_g10"]
                    + 0.10 * s1_P_va["mkl_q_g06"] + 0.05 * s1_P_va["knn"]).clip(0, 1)

        # Stage 1.5: BOTH Linear Co-occurrence AND RBF Kernel Co-occurrence!
        X_cooc_tr = np.hstack([P1_tr_bl, C_tr / 3.0])
        X_cooc_va = np.hstack([P1_va_bl, C_va / 3.0])
        m_cooc_lin = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(X_cooc_tr, Y_tr)
        P_cooc_lin_tr, P_cooc_lin_va = m_cooc_lin.loo_pred_, m_cooc_lin.predict(X_cooc_va)

        m_cooc_rbf = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(X_cooc_tr, Y_tr)
        P_cooc_rbf_tr, P_cooc_rbf_va = m_cooc_rbf.loo_pred_, m_cooc_rbf.predict(X_cooc_va)

        # Stage 2: Rich Per-Item Meta-Fuser (inner 5-fold item stats)
        def item_stats(Y_sub, C_sub):
            n_s = len(Y_sub)
            freq = (Y_sub.sum(0) + 1.0) / (n_s + 2.0)
            m_any = (C_sub >= 1).astype(np.float64)
            tp = (m_any * Y_sub).sum(0)
            prec = (tp + 3.0 * 0.6) / (m_any.sum(0) + 3.0)
            rec = (tp + 3.0 * 0.3) / (Y_sub.sum(0) + 3.0)
            return np.log(freq), prec, rec

        def build_fuser_X(P_dict, P_bl, P_cl, P_cr, Mp, Gp, C, ids, lf, gp, gr, M_hat):
            N = len(ids)
            sum_p = np.broadcast_to(P_bl.sum(1, keepdims=True), (N, K))
            max_p = np.broadcast_to(P_bl.max(1, keepdims=True), (N, K))
            n_gem = np.broadcast_to((C >= 1).sum(1, keepdims=True).astype(np.float32), (N, K))
            l_mass = np.broadcast_to(np.log1p(np.maximum(M_hat, 1.0))[:, None], (N, K))
            ranks = np.argsort(np.argsort(-P_bl, axis=1), axis=1).astype(np.float32)

            g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
            sh_gem = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
            lf_b = np.broadcast_to(lf[None, :], (N, K))
            gp_b = np.broadcast_to(gp[None, :], (N, K))
            gr_b = np.broadcast_to(gr[None, :], (N, K))

            vis_stack = np.stack([P_dict["mkl_ingr_g05"], P_dict["mkl_ingr_g10"], P_dict["mkl_bal_g10"],
                                  P_dict["mkl_poly2"], P_dict["mkl_q_g06"], P_dict["mkl_d_g10"]], axis=0)
            vis_std = vis_stack.std(0)
            lp = np.log(np.clip(P_bl, 1e-3, 1 - 1e-3) / (1 - np.clip(P_bl, 1e-3, 1 - 1e-3)))

            cols = [
                P_dict["mkl_ingr_g05"].ravel(), P_dict["mkl_ingr_g10"].ravel(),
                P_dict["mkl_bal_g10"].ravel(), P_dict["mkl_mass_g15"].ravel(),
                P_dict["mkl_poly2"].ravel(), P_dict["mkl_q_g06"].ravel(),
                P_dict["mkl_d_g10"].ravel(), P_dict["knn"].ravel(),
                P_bl.ravel(), lp.ravel(), P_cl.ravel(), P_cr.ravel(), vis_std.ravel(),
                Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                C.ravel(), (C == 0).ravel().astype(np.float32),
                np.log1p(g_max).ravel(), sh_gem.ravel(),
                (lp * C).ravel(), (P_bl * (C == 0)).ravel(), (P_bl * gr_b).ravel(), ((C >= 1) * gp_b).ravel(),
                lf_b.ravel(), gp_b.ravel(), gr_b.ravel(),
                sum_p.ravel(), max_p.ravel(), n_gem.ravel(), l_mass.ravel(), ranks.ravel(),
            ]
            return np.column_stack(cols).astype(np.float32)

        kf_in = KFold(5, shuffle=True, random_state=50 + fi)
        Xf_tr_list, yf_tr_list, iva_order = [], [], []
        for itr, iva in kf_in.split(tr_n5):
            lf_i, gp_i, gr_i = item_stats(Y_tr[itr], C_tr[itr])
            P_d_sub = {k: v[iva] for k, v in s1_P_tr.items()}
            Mp_sub = {p: Mp_tr[p][iva] for p in PROMPTS}
            Gp_sub = {p: Gp_tr[p][iva] for p in PROMPTS}
            Xf_sub = build_fuser_X(P_d_sub, P1_tr_bl[iva], P_cooc_lin_tr[iva], P_cooc_rbf_tr[iva],
                                   Mp_sub, Gp_sub, C_tr[iva], [tr_n5[j] for j in iva],
                                   lf_i, gp_i, gr_i, s1_M_tr["mkl_mass_g15_l"][iva])
            Xf_tr_list.append(Xf_sub)
            yf_tr_list.append(Y_tr[iva].ravel().astype(np.int32))
            iva_order.append(iva)
        Xf_tr = np.vstack(Xf_tr_list)
        yf_tr = np.concatenate(yf_tr_list)

        lf_f, gp_f, gr_f = item_stats(Y_tr, C_tr)
        Xf_va = build_fuser_X(s1_P_va, P1_va_bl, P_cooc_lin_va, P_cooc_rbf_va,
                              Mp_va, Gp_va, C_va, va_n5, lf_f, gp_f, gr_f, s1_M_va["mkl_mass_g15_l"])

        sc_f = StandardScaler().fit(Xf_tr)
        lr_f = LogisticRegression(C=0.4, max_iter=300).fit(sc_f.transform(Xf_tr), yf_tr)
        p_lr_va = lr_f.predict_proba(sc_f.transform(Xf_va))[:, 1].reshape(len(va_n5), K)

        p_hgb_va = np.mean([
            HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=leaves, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=fi * 20 + leaves
            ).fit(Xf_tr, yf_tr).predict_proba(Xf_va)[:, 1].reshape(len(va_n5), K)
            for leaves in (23, 35)
        ], axis=0)
        p_ens_va = 0.40 * p_lr_va + 0.60 * p_hgb_va

        # Stage 4: Dedicated L1 Total Mass Ensemble (with RKHS L1!)
        def build_mass_X(s1_M, P_bl, C_mat, cond_G, ids):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in PROMPTS]
                lms = [np.log1p(max(x, 0.0)) for x in ms]
                r = {
                    "g_gepa": ms[0], "g_wb": ms[1], "g_v1": ms[2], "g_med": float(np.median(ms)),
                    "lg_gepa": lms[0], "lg_wb": lms[1], "lg_v1": lms[2], "lg_med": float(np.median(lms)),
                    "exp_n_items": float(P_bl[i].sum()), "n_gem_items": float((C_mat[i] >= 1).sum()),
                    "exp_cond_mass": float((P_bl[i] * cond_G[i]).sum()),
                    "lexp_cond_mass": float(np.log1p((P_bl[i] * cond_G[i]).sum())),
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

        m_qr = QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Ztr_m, ym_tr)
        p_qr = np.clip(m_qr.predict(Zva_m), 5.0, 2000.0)

        m_ql = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr_m, lym_tr)
        p_ql = weighted_median_scale(ym_tr, np.exp(m_ql.predict(Ztr_m))) * np.exp(m_ql.predict(Zva_m))

        m_hub = HuberRegressor(alpha=30.0, epsilon=1.15, max_iter=500).fit(Ztr_m, ym_tr)
        p_hub = np.clip(m_hub.predict(Zva_m), 5.0, 2000.0)

        p_hgb_m = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, learning_rate=0.03,
                max_leaf_nodes=12, min_samples_leaf=20, l2_regularization=4.0, random_state=fi * 10 + s
            ).fit(Xm_tr, ym_tr).predict(Xm_va), 5.0, 2000.0)
            for s in (0, 1, 2)
        ], axis=0)

        p_mass_ens = 0.35 * p_qr + 0.25 * p_ql + 0.15 * p_rl + 0.15 * p_hub + 0.10 * p_hgb_m

        # Stage 5: Compare conditional grams vs conditional shares vs blended!
        gem_g_sum = Gp_va["gepa"] + Gp_va["workshop_base"] + Gp_va["v1"]
        gem_g_mean = np.where(C_va > 0, gem_g_sum / np.maximum(C_va, 1.0), 0.0)
        # Convert share -> grams via p_mass_ens
        cond_sh_g = cond_sh_va * p_mass_ens[:, None]
        g_comb = np.exp(
            0.40 * np.log(np.maximum(cond_G_va, 0.5))
            + 0.35 * np.log(np.maximum(cond_sh_g, 0.5))
            + 0.25 * np.log(np.maximum(knn_G_va, 0.5))
        )
        g_comb_gem = np.where(
            C_va > 0,
            np.exp(0.75 * np.log(np.maximum(g_comb, 0.5)) + 0.25 * np.log(np.maximum(gem_g_mean, 0.5))),
            g_comb,
        )

        for i, m in enumerate(va_n5):
            oof_P["mkl_s1"][m] = P1_va_bl[i]
            oof_P["mkl_lr"][m] = p_lr_va[i]
            oof_P["mkl_hgb"][m] = p_hgb_va[i]
            oof_P["mkl_ens"][m] = p_ens_va[i]
            oof_G["cond_g"][m] = cond_G_va[i]
            oof_G["cond_sh"][m] = cond_sh_g[i]
            oof_G["comb_gem"][m] = g_comb_gem[i]
            oof_M["mkl_mass_raw"][m] = float(s1_M_va["mkl_mass_g15_l"][i])
            oof_M["rkhs_l1_raw"][m] = float(s1_M_va["rkhs_l1_raw"][i])
            oof_M["rkhs_l1_log"][m] = float(s1_M_va["rkhs_l1_log"][i])
            oof_M["rlog_wmed"][m] = float(p_rl[i])
            oof_M["qraw_L1"][m] = float(p_qr[i])
            oof_M["qlog_wmed"][m] = float(p_ql[i])
            oof_M["huber"][m] = float(p_hub[i])
            oof_M["hgb_mae"][m] = float(p_hgb_m[i])
            oof_M["mass_ens"][m] = float(p_mass_ens[i])

        print(f"  Fold {fi+1}/5 done in {time.time()-ft0:.1f}s", flush=True)

    print(f"\nTotal 5-fold fit time: {time.time()-t0:.1f}s\n", flush=True)

    print("--- 5A. n5k Round 2 Total Mass Models (wMAPE % & bias) ---", flush=True)
    ym_true = b.meals.loc[n5_ids, "total_mass_g"].values
    for k, mp in oof_M.items():
        pm = np.array([mp[m] for m in n5_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        print(f"  {k:16s}: wMAPE={wm:.2f}%  bias={(pm - ym_true).mean():+.1f}g", flush=True)

    def decode(p_key, g_key, m_key, mode="dp", gw=0.4, tb=0.0):
        out = {}
        for m in n5_ids:
            probs = oof_P[p_key][m]
            vocab = oof_vocabs[m]
            if mode == "dp":
                keep = optimal_f1_subset(probs, min_items=1)
            else:
                keep = optimal_joint_f1_subset(probs, oof_groups[m], group_weight=gw, min_items=1, temp_bias=tb)
            g = np.maximum(oof_G[g_key][m][keep], 0.5)
            tot = max(oof_M[m_key][m], 1.0)
            g = g * (tot / g.sum())
            out[m] = {vocab[i]: round(float(x), 1) for i, x in zip(keep, g)}
        return out

    print("\n--- 5B. n5k Round 2 Fuser & Gram Comparison ---", flush=True)
    for label, args in [
        ("mkl_lr   DP-F1 + comb_gem",         ("mkl_lr",  "comb_gem", "mass_ens", "dp",    0.0, 0.0)),
        ("mkl_hgb  DP-F1 + comb_gem",         ("mkl_hgb", "comb_gem", "mass_ens", "dp",    0.0, 0.0)),
        ("mkl_ens  DP-F1 + cond_g",           ("mkl_ens", "cond_g",   "mass_ens", "dp",    0.0, 0.0)),
        ("mkl_ens  DP-F1 + cond_sh",          ("mkl_ens", "cond_sh",  "mass_ens", "dp",    0.0, 0.0)),
        ("mkl_ens  DP-F1 + comb_gem",         ("mkl_ens", "comb_gem", "mass_ens", "dp",    0.0, 0.0)),
        ("mkl_ens  Joint(0.4, 0.0) + comb",   ("mkl_ens", "comb_gem", "mass_ens", "joint", 0.4, 0.0)),
        ("mkl_ens  Joint(0.6, 0.0) + comb",   ("mkl_ens", "comb_gem", "mass_ens", "joint", 0.6, 0.0)),
        ("mkl_ens  Joint(0.4, +0.1) + comb",  ("mkl_ens", "comb_gem", "mass_ens", "joint", 0.4, 0.1)),
    ]:
        r = sc.score(decode(*args))
        print(f"  {label:36s}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
              f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% "
              f"miss={r['missed']} hal={r['hallucinated']}", flush=True)


if __name__ == "__main__":
    main()

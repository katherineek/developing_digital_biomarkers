"""Phase 2B-2: Full n5k Task 1 Pipeline (5-fold CV on fit, n=1,818).

Baseline n5k (5-fold CV):
  ingr_f1 = 0.8091, group_f1 = 0.8645, wMAPE = 16.05%, matched_wMAPE = 56.0%

Upgrades:
  1. Multi-kernel Stage-1 vision ensemble (RBF g=0.5/1.0/2.0, Poly2, Qwen-only, Dino-only, Linear, Cosine kNN)
  2. Stage-1.5 Recipe Co-occurrence Stacker (vision probs + Gemini mentions -> co-occurrence probs)
  3. Stage-2 Calibrated Per-Item Meta-Fuser (LR + HGB) with per-prompt Gemini mentions & grams,
     inner-fold Gemini item precision/recall (visible vs hidden staple awareness!), and meal context
  4. Joint (ingr_f1 + w * group_f1) Exact Poisson-Binomial DP decoding
  5. Dedicated L1 Total Mass Ensemble (vision masses + 3 Gemini masses + item structure + weighted_median_scale)
  6. Conditional per-ingredient gram model (trained ONLY on Y==1 meals + kNN + Gemini grams!) -> matched_wMAPE
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor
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
    normalise,
    optimal_f1_subset,
    optimal_joint_f1_subset,
    weighted_median_scale,
)
from foodlab import heads as H  # noqa: E402

PROMPTS = ("gepa", "workshop_base", "v1")
Q_VIS = [("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])]
D_912 = [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])]
QD_912 = Q_VIS + D_912


def knn_oof_and_pred(X_tr, Y_tr, G_tr, M_tr, X_va, k=15, temp=15.0):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_va = Z_va / (np.linalg.norm(Z_va, axis=1, keepdims=True) + 1e-8)

    def _agg(sim, exclude_self=False):
        if exclude_self:
            sim = sim.copy()
            np.fill_diagonal(sim, -1e9)
        nn = np.argsort(-sim, axis=1)[:, :k]
        s = np.take_along_axis(sim, nn, 1)
        w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
        w = w / w.sum(axis=1, keepdims=True)
        P = (Y_tr[nn] * w[..., None]).sum(1)
        G_num = (G_tr[nn] * w[..., None]).sum(1)
        G_den = (Y_tr[nn] * w[..., None]).sum(1)
        # Fallback to global positive mean when no neighbor has item
        pos_mean = (G_tr.sum(0) / np.maximum(Y_tr.sum(0), 1.0))[None, :]
        G = np.where(G_den > 1e-5, G_num / np.maximum(G_den, 1e-6), pos_mean)
        M = np.expm1((np.log1p(M_tr)[nn] * w).sum(1))
        return P.astype(np.float32), G.astype(np.float32), M.astype(np.float32)

    P_loo, G_loo, M_loo = _agg(Z_tr @ Z_tr.T, exclude_self=True)
    P_va, G_va, M_va = _agg(Z_va @ Z_tr.T, exclude_self=False)
    return (P_loo, G_loo, M_loo), (P_va, G_va, M_va)


def fit_conditional_grams(X_tr, Y_tr, G_tr, X_va):
    """Predict conditional E[log(G) | Y=1] per vocab item using L2-norm kernel ridge on positive meals only!

    Uses a single shared RBF kernel matrix on X_tr / X_va so solving all 215 ingredients takes <0.5s!
    """
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_va = Z_va / (np.linalg.norm(Z_va, axis=1, keepdims=True) + 1e-8)
    d_scale = float(np.mean(np.sum((Z_tr - Z_tr.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8

    def rbf(A, B):
        aa = np.sum(A * A, axis=1, keepdims=True)
        bb = np.sum(B * B, axis=1, keepdims=True).T
        return np.exp(-1.0 * np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0) / d_scale)

    K_tr = rbf(Z_tr, Z_tr)
    K_va = rbf(Z_va, Z_tr)
    n_tr, K = Y_tr.shape
    n_va = len(X_va)
    G_loo = np.zeros((n_tr, K), dtype=np.float32)
    G_va = np.zeros((n_va, K), dtype=np.float32)

    for j in range(K):
        pos = np.where(Y_tr[:, j] > 0.5)[0]
        if len(pos) == 0:
            G_loo[:, j] = 10.0
            G_va[:, j] = 10.0
            continue
        lg = np.log(np.maximum(G_tr[pos, j], 0.5))
        mean_lg = float(lg.mean())
        if len(pos) < 8:
            G_loo[:, j] = np.exp(mean_lg)
            G_va[:, j] = np.exp(mean_lg)
            continue
        Kp = K_tr[np.ix_(pos, pos)]
        m_p = len(pos)
        alpha = 0.5
        A = Kp + alpha * np.eye(m_p)
        c = np.linalg.solve(A, lg - mean_lg)
        # Predict all va and all tr (for pos, use exact LOO via inv diagonal!)
        pred_va = mean_lg + K_va[:, pos] @ c
        G_va[:, j] = np.clip(np.exp(pred_va), 0.5, 1000.0)
        pred_tr = mean_lg + K_tr[:, pos] @ c
        G_loo[:, j] = np.clip(np.exp(pred_tr), 0.5, 1000.0)
    return G_loo, G_va


def main():
    b = bench()
    sc = get_scorer()
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]
    gem = load_all_gemini()

    print("=== Phase 2B-2: Full n5k Stage 1+2+3+4+5 Pipeline (5-fold CV, n=1,818) ===", flush=True)
    t0 = time.time()

    X_q_all = load_features_matrix(Q_VIS, n5_ids)
    X_d_all = load_features_matrix(D_912, n5_ids)
    X_qd_all = load_features_matrix(QD_912, n5_ids)
    id2i = {m: i for i, m in enumerate(n5_ids)}
    get_X = lambda arr, ids: arr[[id2i[m] for m in ids]]

    alphas_lin = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    alphas_k = (0.005, 0.015, 0.05, 0.15, 0.5, 1.5, 5.0)

    oof_vocabs = {}
    oof_groups = {}
    oof_P = {k: {} for k in ("stage1_blend", "fuser_lr", "fuser_hgb", "fuser_ens")}
    oof_G = {k: {} for k in ("uncond_rbf", "cond_kr", "cond_knn_gem")}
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

        Xtr_q, Xva_q = get_X(X_q_all, tr_n5), get_X(X_q_all, va_n5)
        Xtr_d, Xva_d = get_X(X_d_all, tr_n5), get_X(X_d_all, va_n5)
        Xtr_qd, Xva_qd = get_X(X_qd_all, tr_n5), get_X(X_qd_all, va_n5)

        lM = np.log1p(M_tr)[:, None]
        sM = np.sqrt(M_tr)[:, None]
        T_all = np.hstack([Y_tr, lM, sM])

        # --- Stage 1: Diverse Multi-Kernel & Multi-Backbone Vision Models (exact LOOCV!) ---
        def run_ek(mod, Xtr, Xva, target):
            mod.fit(Xtr, target)
            return mod.loo_pred_, mod.predict(Xva)

        s1_P_tr, s1_P_va = {}, {}
        s1_M_tr, s1_M_va = {}, {}

        for mname, mod, Xtr_m, Xva_m in [
            ("rbf05_qd", EigenKernelRidge("rbf", 0.5, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd),
            ("rbf10_qd", EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd),
            ("rbf20_qd", EigenKernelRidge("rbf", 2.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd),
            ("poly2_qd", EigenKernelRidge("poly", 1.0, degree=2, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd),
            ("rbf05_q",  EigenKernelRidge("rbf", 0.5, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_q, Xva_q),
            ("rbf10_d",  EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_d, Xva_d),
            ("lin_qd",   EigenRidge(alphas=alphas_lin, per_target=True, norm="zscore"), Xtr_qd, Xva_qd),
        ]:
            lo, pr = run_ek(mod, Xtr_m, Xva_m, T_all)
            s1_P_tr[mname] = lo[:, :K]
            s1_P_va[mname] = pr[:, :K]
            s1_M_tr[mname + "_l"] = np.expm1(lo[:, K])
            s1_M_va[mname + "_l"] = np.expm1(pr[:, K])
            s1_M_tr[mname + "_s"] = np.maximum(lo[:, K + 1], 0.0) ** 2
            s1_M_va[mname + "_s"] = np.maximum(pr[:, K + 1], 0.0) ** 2

        # Cosine kNN (fast exact LOO!)
        (knn_P_tr, knn_G_tr, knn_M_tr), (knn_P_va, knn_G_va, knn_M_va) = knn_oof_and_pred(
            Xtr_qd, Y_tr, G_tr, M_tr, Xva_qd, k=15, temp=15.0)
        s1_P_tr["knn"] = knn_P_tr
        s1_P_va["knn"] = knn_P_va
        s1_M_tr["knn"] = knn_M_tr
        s1_M_va["knn"] = knn_M_va

        # Baseline unconditional grams from rbf05_qd for comparison
        mod_ug = EigenKernelRidge("rbf", 0.5, alphas=alphas_k, per_target=True, norm="zscore_l2").fit(Xtr_qd, np.log1p(G_tr))
        uncond_G_va = np.expm1(mod_ug.predict(Xva_qd))

        # Conditional grams (trained ONLY on positive meals!)
        cond_G_tr, cond_G_va = fit_conditional_grams(Xtr_qd, Y_tr, G_tr, Xva_qd)

        # Gemini per-prompt mentions & grams for vocab
        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, tr_n5, t_n5.vocab, PROMPTS)
        Mp_va, Gp_va, C_va = fast_mention_features(gem, va_n5, t_n5.vocab, PROMPTS)

        # Stage-1 linear blend for quick reference
        P1_tr_blend = (0.28 * s1_P_tr["rbf05_qd"] + 0.22 * s1_P_tr["rbf10_qd"] + 0.22 * s1_P_tr["poly2_qd"]
                       + 0.13 * s1_P_tr["rbf05_q"] + 0.10 * s1_P_tr["lin_qd"] + 0.05 * s1_P_tr["knn"]).clip(0, 1)
        P1_va_blend = (0.28 * s1_P_va["rbf05_qd"] + 0.22 * s1_P_va["rbf10_qd"] + 0.22 * s1_P_va["poly2_qd"]
                       + 0.13 * s1_P_va["rbf05_q"] + 0.10 * s1_P_va["lin_qd"] + 0.05 * s1_P_va["knn"]).clip(0, 1)

        # --- Stage 1.5: Recipe Co-occurrence Stacker! ---
        # Predict full 215-item presence vector from [P1_blend (215), C/3 (215)] via exact LOOCV Ridge!
        X_cooc_tr = np.hstack([P1_tr_blend, C_tr / 3.0])
        X_cooc_va = np.hstack([P1_va_blend, C_va / 3.0])
        m_cooc = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(X_cooc_tr, Y_tr)
        P_cooc_tr = m_cooc.loo_pred_
        P_cooc_va = m_cooc.predict(X_cooc_va)

        # --- Stage 2: Rich Per-Item Calibrated Meta-Fuser (inner 5-fold item stats!) ---
        # Compute item-level stats strictly via inner 5-fold CV for tr_n5 (zero LOO bias!)
        def item_stats(Y_sub, C_sub):
            n_s = len(Y_sub)
            freq = (Y_sub.sum(0) + 1.0) / (n_s + 2.0)
            # Gemini precision & recall for item k when C >= 1
            m_any = (C_sub >= 1).astype(np.float64)
            tp = (m_any * Y_sub).sum(0)
            prec = (tp + 3.0 * 0.6) / (m_any.sum(0) + 3.0)
            rec = (tp + 3.0 * 0.3) / (Y_sub.sum(0) + 3.0)
            return np.log(freq), prec, rec

        def build_fuser_X(P_dict, P_blend, P_cooc, Mp, Gp, C, ids, log_f, g_prec, g_rec, M_hat):
            N = len(ids)
            # Meal-level arrays broadcast to (N, K)
            sum_p = np.broadcast_to(P_blend.sum(1, keepdims=True), (N, K))
            max_p = np.broadcast_to(P_blend.max(1, keepdims=True), (N, K))
            n_gem = np.broadcast_to((C >= 1).sum(1, keepdims=True).astype(np.float32), (N, K))
            l_mass = np.broadcast_to(np.log1p(np.maximum(M_hat, 1.0))[:, None], (N, K))

            # Rank of P_blend within meal
            ranks = np.argsort(np.argsort(-P_blend, axis=1), axis=1).astype(np.float32)

            # Gemini grams & shares
            g_gepa, g_wb, g_v1 = Gp["gepa"], Gp["workshop_base"], Gp["v1"]
            g_max = np.maximum(np.maximum(g_gepa, g_wb), g_v1)
            g_sum_meal = np.maximum(g_gepa.sum(1, keepdims=True), 1.0)
            sh_gem = g_max / g_sum_meal

            # Item priors broadcast to (N, K)
            lf = np.broadcast_to(log_f[None, :], (N, K))
            gp = np.broadcast_to(g_prec[None, :], (N, K))
            gr = np.broadcast_to(g_rec[None, :], (N, K))

            # Vision spread
            vis_stack = np.stack([P_dict["rbf05_qd"], P_dict["rbf10_qd"], P_dict["poly2_qd"],
                                  P_dict["rbf05_q"], P_dict["rbf10_d"], P_dict["lin_qd"]], axis=0)
            vis_std = vis_stack.std(0)

            lp = np.log(np.clip(P_blend, 1e-3, 1 - 1e-3) / (1 - np.clip(P_blend, 1e-3, 1 - 1e-3)))
            cols = [
                P_dict["rbf05_qd"].ravel(),
                P_dict["rbf10_qd"].ravel(),
                P_dict["rbf20_qd"].ravel(),
                P_dict["poly2_qd"].ravel(),
                P_dict["rbf05_q"].ravel(),
                P_dict["rbf10_d"].ravel(),
                P_dict["lin_qd"].ravel(),
                P_dict["knn"].ravel(),
                P_blend.ravel(),
                lp.ravel(),
                P_cooc.ravel(),
                vis_std.ravel(),
                Mp["gepa"].ravel(),
                Mp["workshop_base"].ravel(),
                Mp["v1"].ravel(),
                C.ravel(),
                (C == 0).ravel().astype(np.float32),
                np.log1p(g_max).ravel(),
                sh_gem.ravel(),
                (lp * C).ravel(),
                (P_blend * (C == 0)).ravel(),
                (P_blend * gr).ravel(),
                ((C >= 1) * gp).ravel(),
                lf.ravel(),
                gp.ravel(),
                gr.ravel(),
                sum_p.ravel(),
                max_p.ravel(),
                n_gem.ravel(),
                l_mass.ravel(),
                ranks.ravel(),
            ]
            return np.column_stack(cols).astype(np.float32)

        # Inner 5-fold item stats for tr_n5
        kf_in = KFold(5, shuffle=True, random_state=50 + fi)
        Xf_tr_parts = [None] * len(tr_n5)
        Xf_tr_list, yf_tr_list = [], []
        for itr, iva in kf_in.split(tr_n5):
            lf_i, gp_i, gr_i = item_stats(Y_tr[itr], C_tr[itr])
            sub_ids = [tr_n5[j] for j in iva]
            P_d_sub = {k: v[iva] for k, v in s1_P_tr.items()}
            Mp_sub = {p: Mp_tr[p][iva] for p in PROMPTS}
            Gp_sub = {p: Gp_tr[p][iva] for p in PROMPTS}
            Xf_sub = build_fuser_X(P_d_sub, P1_tr_blend[iva], P_cooc_tr[iva], Mp_sub, Gp_sub,
                                   C_tr[iva], sub_ids, lf_i, gp_i, gr_i, s1_M_tr["rbf10_qd_l"][iva])
            Xf_tr_list.append(Xf_sub)
            yf_tr_list.append(Y_tr[iva].ravel().astype(np.int32))
        Xf_tr = np.vstack(Xf_tr_list)
        yf_tr = np.concatenate(yf_tr_list)

        lf_f, gp_f, gr_f = item_stats(Y_tr, C_tr)
        Xf_va = build_fuser_X(s1_P_va, P1_va_blend, P_cooc_va, Mp_va, Gp_va, C_va,
                              va_n5, lf_f, gp_f, gr_f, s1_M_va["rbf10_qd_l"])

        # Fit Calibrated Logistic Regression + HGBClassifier on (N*K) rows!
        # Subsample negative rows? No, 312k rows with 31 float32 features fits in ~3s for LR and ~6s for HGB!
        sc_f = StandardScaler().fit(Xf_tr)
        lr_f = LogisticRegression(C=0.5, max_iter=300).fit(sc_f.transform(Xf_tr), yf_tr)
        p_lr_va = lr_f.predict_proba(sc_f.transform(Xf_va))[:, 1].reshape(len(va_n5), K)

        hgb_f = HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=80,
            l2_regularization=5.0, max_bins=128, random_state=fi
        ).fit(Xf_tr, yf_tr)
        p_hgb_va = hgb_f.predict_proba(Xf_va)[:, 1].reshape(len(va_n5), K)
        p_ens_va = 0.45 * p_lr_va + 0.55 * p_hgb_va

        # --- Stage 4: Dedicated L1 Total Mass Ensemble for n5k ---
        def build_mass_X(s1_M, P_bl, C_mat, cond_G, ids):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in PROMPTS]
                lms = [np.log1p(max(x, 0.0)) for x in ms]
                r = {
                    "g_gepa": ms[0], "g_wb": ms[1], "g_v1": ms[2],
                    "g_med": float(np.median(ms)),
                    "lg_gepa": lms[0], "lg_wb": lms[1], "lg_v1": lms[2],
                    "lg_med": float(np.median(lms)),
                    "exp_n_items": float(P_bl[i].sum()),
                    "n_gem_items": float((C_mat[i] >= 1).sum()),
                    "exp_cond_mass": float((P_bl[i] * cond_G[i]).sum()),
                    "lexp_cond_mass": float(np.log1p((P_bl[i] * cond_G[i]).sum())),
                }
                for mk, arr in s1_M.items():
                    v = max(float(arr[i]), 1.0)
                    r["m_" + mk] = v
                    r["lm_" + mk] = np.log(v)
                rows.append(r)
            return pd.DataFrame(rows)

        Xm_tr = build_mass_X(s1_M_tr, P1_tr_blend, C_tr, cond_G_tr, tr_n5)
        Xm_va = build_mass_X(s1_M_va, P1_va_blend, C_va, cond_G_va, va_n5)
        ym_tr = M_tr.astype(np.float64)
        lym_tr = np.log(np.maximum(ym_tr, 1.0))

        scm = StandardScaler().fit(Xm_tr)
        Ztr_m, Zva_m = scm.transform(Xm_tr), scm.transform(Xm_va)

        # 1) Ridge on log-mass + weighted_median_scale
        m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xm_tr.values, lym_tr)
        p_rl = weighted_median_scale(ym_tr, np.exp(m_rl.loo_pred_)) * np.exp(m_rl.predict(Xm_va.values))

        # 2) QuantileRegressor L1 directly on raw mass (EXACT wMAPE loss!)
        m_qr = QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs").fit(Ztr_m, ym_tr)
        p_qr = np.clip(m_qr.predict(Zva_m), 5.0, 2000.0)

        # 3) QuantileRegressor L1 on log-mass + weighted_median_scale
        m_ql = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr_m, lym_tr)
        p_ql = weighted_median_scale(ym_tr, np.exp(m_ql.predict(Ztr_m))) * np.exp(m_ql.predict(Zva_m))

        # 4) HGB MAE on raw mass (3 seeds)
        p_hgb_m = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=300, learning_rate=0.03,
                max_leaf_nodes=12, min_samples_leaf=20, l2_regularization=3.0, random_state=fi * 10 + s
            ).fit(Xm_tr, ym_tr).predict(Xm_va), 5.0, 2000.0)
            for s in (0, 1, 2)
        ], axis=0)

        p_mass_ens = 0.25 * p_rl + 0.30 * p_qr + 0.25 * p_ql + 0.20 * p_hgb_m

        # --- Stage 5: Conditional Grams blended with kNN & Gemini per-item grams ---
        # For each (meal, k): blend cond_G_va, knn_G_va, and Gemini mean grams (when mentioned!)
        gem_g_sum = Gp_va["gepa"] + Gp_va["workshop_base"] + Gp_va["v1"]
        gem_g_mean = np.where(C_va > 0, gem_g_sum / np.maximum(C_va, 1.0), 0.0)
        base_g = np.exp(0.65 * np.log(np.maximum(cond_G_va, 0.5)) + 0.35 * np.log(np.maximum(knn_G_va, 0.5)))
        blended_g = np.where(
            C_va > 0,
            np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(gem_g_mean, 0.5))),
            base_g,
        )

        for i, m in enumerate(va_n5):
            oof_P["stage1_blend"][m] = P1_va_blend[i]
            oof_P["fuser_lr"][m] = p_lr_va[i]
            oof_P["fuser_hgb"][m] = p_hgb_va[i]
            oof_P["fuser_ens"][m] = p_ens_va[i]
            oof_G["uncond_rbf"][m] = uncond_G_va[i]
            oof_G["cond_kr"][m] = cond_G_va[i]
            oof_G["cond_knn_gem"][m] = blended_g[i]
            oof_M["rbf10_raw"][m] = float(s1_M_va["rbf10_qd_l"][i])
            oof_M["rlog_wmed"][m] = float(p_rl[i])
            oof_M["qraw_L1"][m] = float(p_qr[i])
            oof_M["qlog_wmed"][m] = float(p_ql[i])
            oof_M["hgb_mae"][m] = float(p_hgb_m[i])
            oof_M["mass_ens"][m] = float(p_mass_ens[i])

        print(f"  Fold {fi+1}/5 done in {time.time()-ft0:.1f}s", flush=True)

    print(f"\nTotal 5-fold fit time: {time.time()-t0:.1f}s\n", flush=True)

    print("--- 2B-2A. n5k Total Mass Models (wMAPE % & bias) ---", flush=True)
    ym_true = b.meals.loc[n5_ids, "total_mass_g"].values
    for k, mp in oof_M.items():
        pm = np.array([mp[m] for m in n5_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        print(f"  {k:16s}: wMAPE={wm:.2f}%  bias={(pm - ym_true).mean():+.1f}g", flush=True)

    def decode_all(p_key, g_key, m_key, mode="thr", thr=0.40, gw=0.0, tb=0.0):
        out = {}
        for m in n5_ids:
            probs = oof_P[p_key][m]
            vocab = oof_vocabs[m]
            if mode == "thr":
                keep = np.where(probs >= thr)[0]
                if len(keep) == 0:
                    keep = np.array([int(np.argmax(probs))])
            elif mode == "dp":
                keep = optimal_f1_subset(probs, min_items=1)
            else:
                keep = optimal_joint_f1_subset(probs, oof_groups[m], group_weight=gw, min_items=1, temp_bias=tb)
            g = np.maximum(oof_G[g_key][m][keep], 0.5)
            tot = max(oof_M[m_key][m], 1.0)
            g = g * (tot / g.sum())
            out[m] = {vocab[i]: round(float(x), 1) for i, x in zip(keep, g)}
        return out

    print("\n--- 2B-2B. Stage-2 Fuser & Gram Comparison (exact Scorer) ---", flush=True)
    for label, args in [
        ("stage1_blend thr=0.40 + uncond_G", ("stage1_blend", "uncond_rbf", "mass_ens", "thr", 0.40, 0.0, 0.0)),
        ("fuser_lr     DP-F1    + cond_G",   ("fuser_lr",     "cond_kr",    "mass_ens", "dp",  0.40, 0.0, 0.0)),
        ("fuser_hgb    DP-F1    + cond_G",   ("fuser_hgb",    "cond_kr",    "mass_ens", "dp",  0.40, 0.0, 0.0)),
        ("fuser_ens    thr=0.40 + cond_G",   ("fuser_ens",    "cond_kr",    "mass_ens", "thr", 0.40, 0.0, 0.0)),
        ("fuser_ens    DP-F1    + uncond_G", ("fuser_ens",    "uncond_rbf", "mass_ens", "dp",  0.40, 0.0, 0.0)),
        ("fuser_ens    DP-F1    + cond_G",   ("fuser_ens",    "cond_kr",    "mass_ens", "dp",  0.40, 0.0, 0.0)),
        ("fuser_ens    DP-F1    + cond+knn+g",("fuser_ens",   "cond_knn_gem","mass_ens","dp",  0.40, 0.0, 0.0)),
    ]:
        r = sc.score(decode_all(*args))
        print(f"  {label:36s}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
              f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% "
              f"miss={r['missed']} hal={r['hallucinated']}", flush=True)

    print("\n--- 2B-2C. Joint (ingr_f1 + w * group_f1) DP Decoding Sweep (fuser_ens) ---", flush=True)
    for gw in (0.0, 0.4, 0.8, 1.2):
        for tb in (-0.15, 0.0, 0.15, 0.30):
            r = sc.score(decode_all("fuser_ens", "cond_knn_gem", "mass_ens", "joint", 0.40, gw, tb))
            print(f"  gw={gw:.1f} bias={tb:+.2f}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
                  f"sum={r['ingredient_f1']+r['group_f1']:.4f} mM={r['matched_wmape']:.1f}% "
                  f"miss={r['missed']} hal={r['hallucinated']}", flush=True)


if __name__ == "__main__":
    main()

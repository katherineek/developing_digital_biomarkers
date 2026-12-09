"""Phase 3 End-to-End 5-Fold CV Showdown: Simplified 2-Backbone `pipeline_v3` Architectures!

Strict CV hygiene: ONLY touches `fit` (2,340 meals). Never touches `heldout` (583).
Target to beat (`pipeline_v2`, 4 backbones, 12 kernels, 7 prot models, 941s):
  CV: Ingr F1 = 0.8365 | Group F1 = 0.8872 | Weight wMAPE = 15.19% | Protein MAE = 4.127 g

Candidates tested head-to-head on exact 5-fold CV:
  V3-A: 2B (S384 + D518) + TXT         [Pure Kernel+Tab, ZERO Qwen, ZERO ConvNeXt, ZERO neural training!]
  V3-B: 2B (Q + D518) + TXT            [2 workshop-native models, Pure Kernel+Tab!]
  V3-C: 2B (S384 + D518) + TXT + GPU_MT [Adds 1 clean GPU Multi-Task Exact-Loss Residual Net!]
  V3-D: 2B (Q + D518) + TXT + GPU_MT   [Qwen + D518 + GPU Multi-Task Net!]
  V3-E: 3B (Q + S384 + D518) + TXT     [3-backbone ceiling check!]
  V3-F: 1B (S384) + TXT + GPU_MT       [Ultra-minimal 1-backbone test!]
"""
import collections
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(8)

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
import v3_04_breakthrough_suite as v34
from v3_06_gpu_multitask_head import fit_predict_gpu_multitask
from common import bench, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini, score_predictions
from fast_utils import (
    EigenKernelRidge,
    EigenRidge,
    fast_mention_features,
    load_features_matrix,
    normalise,
    optimal_joint_f1_subset,
    usda_protein_per_gram,
    weighted_median_scale,
)
from foodlab import heads as H
from group_mapper import UNMAPPED
from matching import matched_pairs

V3_BLOCKS = {
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d518_m":  [("dinov2-b518", ["L06_cls", "L06_mean", "L09_cls", "L09_mean"])],
    "d518_l":  [("dinov2-b518", ["L12_cls", "L12_mean"])],
    "s384_s":  [("siglip-b384", ["pooler", "L12_mean"])],
    "s384_m":  [("siglip-b384", ["L09_mean", "L12_std"])],
}

BN_W = {
    "Q":    {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50},
    "D518": {"d518_m": 0.40, "d518_l": 0.60},
    "S384": {"s384_s": 0.65, "s384_m": 0.35},
}

LIN_TOP = {"Q": ["q_mid", "q_late"], "D518": ["d518_l"], "S384": ["s384_s"]}


def build_v3(pool, test, blk_all, id_to_i, gem, all_groups, g2i, Y_grp_all, G_grp_all, aux_all,
             bns=("S384", "D518"), use_gpu_mt=False, seed=0):
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    n_grps = len(all_groups)

    # Equal weights across chosen vision backbones (ZERO hand-tuned per-task weight vectors!)
    w_vis = {}
    for bn in bns:
        for bk, val in BN_W[bn].items():
            w_vis[bk] = val / len(bns)
    w_mm = {bk: val * 0.72 for bk, val in w_vis.items()}
    w_mm["txt_all"] = 0.65 * 0.28
    w_mm["txt_items"] = 0.35 * 0.28
    all_bks = list(w_mm.keys())

    p_idx = [id_to_i[m] for m in pool]
    t_idx = [id_to_i[m] for m in test]
    blk_tr = {bk: blk_all[bk][p_idx] for bk in all_bks}
    blk_te = {bk: blk_all[bk][t_idx] for bk in all_bks}
    D2_tr, D2_te, Z_tr, Z_te = pv2.precompute_block_kernels(blk_tr, blk_te)

    is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
    is_n5_te = np.array([source_of(m) == "n5k" for m in test])
    src_tr = (~is_n5_tr).astype(np.int64)
    src_te = (~is_n5_te).astype(np.int64)
    n5_pi = [i for i, f in enumerate(is_n5_tr) if f]
    ja_pi = [i for i, f in enumerate(is_n5_tr) if not f]
    n5_ti = [i for i, f in enumerate(is_n5_te) if f]
    ja_ti = [i for i, f in enumerate(is_n5_te) if not f]
    n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
    n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

    table = v34.UpgradedProteinTable(pool, src_shrink=50.0)

    def gem_anchors(ids):
        m_med, p_lk, p_dir = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
        for i, m in enumerate(ids):
            src = source_of(m)
            ms, lks, dirs = [], [], []
            for p in pv2.PROMPTS:
                gd, d = gem[p].get(m, ({}, None))
                ms.append(max(float(sum(gd.values())), 10.0))
                lk = float(table.total(gd, src=src))
                lks.append(lk); dirs.append(float(d) if d is not None else lk)
            m_med[i], p_lk[i], p_dir[i] = np.median(ms), np.median(lks), np.median(dirs)
        return m_med, p_lk, p_dir

    gm_tr, gpl_tr, gpd_tr = gem_anchors(pool)
    gm_te, gpl_te, gpd_te = gem_anchors(test)
    p_anc_tr = 0.5 * gpl_tr + 0.5 * gpd_tr
    p_anc_te = 0.5 * gpl_te + 0.5 * gpd_te

    # =====================================================================
    # BOX 1: UNIFIED MULTI-MODAL REPRESENTATION & MULTI-TASK HEADS (ALL MEALS)
    # =====================================================================
    ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
    yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
    yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
    log_m_rat = np.log(np.maximum(ym_pool, 5.0) / np.maximum(gm_tr, 10.0))
    p_resid_tr = yp_pool - p_anc_tr
    p_lrat_tr = np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(p_anc_tr, 0.0) + 5.0))

    # ONE unified matrix solve across ALL 2,340 meals!
    T_all = np.column_stack([
        np.log1p(ym_pool), np.sqrt(ym_pool), log_m_rat,
        np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0.0)), yp_pool, yd_pool,
        p_resid_tr, p_lrat_tr, aux_all[p_idx, 0], aux_all[p_idx, 2],
        Y_grp_all[p_idx], G_grp_all[p_idx],
    ])
    K_vis_tr, K_vis_te = v34.apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_vis, 1.0), is_n5_tr, is_n5_te, 1.0)
    K_mm_tr, K_mm_te = v34.apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_mm, 1.0), is_n5_tr, is_n5_te, 1.0)
    K_p2_tr, K_p2_te = pv2.mkl_poly(Z_tr, Z_te, w_mm, 2)

    lo_vis, pr_vis = pv2.solve_kr_loocv(K_vis_tr, K_vis_te, T_all)
    lo_mm, pr_mm = pv2.solve_kr_loocv(K_mm_tr, K_mm_te, T_all)
    lo_p2, pr_p2 = pv2.solve_kr_loocv(K_p2_tr, K_p2_te, T_all[:, :11])

    P_grp_vis_tr, P_grp_vis_te = np.clip(lo_vis[:, 11:11 + n_grps], 0, 1), np.clip(pr_vis[:, 11:11 + n_grps], 0, 1)
    P_grp_mm_tr, P_grp_mm_te = np.clip(lo_mm[:, 11:11 + n_grps], 0, 1), np.clip(pr_mm[:, 11:11 + n_grps], 0, 1)
    G_grp_mm_tr, G_grp_mm_te = np.clip(lo_mm[:, 11 + n_grps:], 0, 1), np.clip(pr_mm[:, 11 + n_grps:], 0, 1)

    # Optional: 1 clean GPU Multi-Task Exact-Loss Neural Head (strictly inner-5-fold OOF on pool + full fit on test!)
    t_n5 = H.Targets(b, n5_pool, k=215)
    Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
    K5 = len(t_n5.vocab)

    gpu_tr, gpu_te = None, None
    if use_gpu_mt:
        Y5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
        G5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
        for li, gi in enumerate(n5_pi):
            Y5_full_tr[gi] = Y_5[li]; G5_full_tr[gi] = G_5[li]

        blk_list_tr = [blk_tr[k] for k in all_bks]
        blk_list_te = [blk_te[k] for k in all_bks]
        # Full fit for test
        gpu_te = fit_predict_gpu_multitask(
            blk_list_tr, blk_list_te, src_tr, src_te,
            ym_pool.astype(np.float32), yp_pool.astype(np.float32),
            gm_tr.astype(np.float32), gm_te.astype(np.float32),
            p_anc_tr.astype(np.float32), p_anc_te.astype(np.float32),
            Y_grp_all[p_idx].astype(np.float32), G_grp_all[p_idx].astype(np.float32),
            Y5_full_tr, G5_full_tr, is_n5_tr, aux_all[p_idx],
            seeds=(seed * 5, seed * 5 + 1, seed * 5 + 2), epochs=48, batch_size=128,
        )
        # Inner 5-fold OOF for pool (fast: 2 seeds inside inner folds!)
        gpu_tr = {k: np.zeros((len(pool),) + v.shape[1:], dtype=np.float32) for k, v in gpu_te.items()}
        for fi_g, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=33 + seed).split(pool)):
            sub_g = fit_predict_gpu_multitask(
                [arr[itr] for arr in blk_list_tr], [arr[iva] for arr in blk_list_tr],
                src_tr[itr], src_tr[iva],
                ym_pool[itr].astype(np.float32), yp_pool[itr].astype(np.float32),
                gm_tr[itr].astype(np.float32), gm_tr[iva].astype(np.float32),
                p_anc_tr[itr].astype(np.float32), p_anc_tr[iva].astype(np.float32),
                Y_grp_all[p_idx][itr].astype(np.float32), G_grp_all[p_idx][itr].astype(np.float32),
                Y5_full_tr[itr], G5_full_tr[itr], is_n5_tr[itr], aux_all[p_idx][itr],
                seeds=(seed * 10 + fi_g * 2, seed * 10 + fi_g * 2 + 1), epochs=42, batch_size=128,
            )
            for k in gpu_tr:
                gpu_tr[k][iva] = sub_g[k]

    ing_pool, ing_test = {}, {}
    mass_pool, mass_test = np.zeros(len(pool)), np.zeros(len(test))
    sp_pool, sp_test = np.zeros(len(pool)), np.zeros(len(test))
    shp_pool, shp_test = np.zeros(len(pool)), np.zeros(len(test))

    # =====================================================================
    # BOX 2A: TASK 1 — N5K (CLEAN)
    # =====================================================================
    grps_5 = [mapper(v) for v in t_n5.vocab]
    ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab])
    is_hp_5 = np.array([1.0 if g in pv2.HIGH_PROT_GROUPS else 0.0 for g in grps_5])
    grp_idx_5 = np.array([g2i.get(g, -1) for g in grps_5])

    D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = pv2.precompute_block_kernels(
        {bk: blk_tr[bk][n5_pi] for bk in all_bks},
        {bk: blk_te[bk][n5_ti] for bk in all_bks},
    )
    log_mr5 = np.log(np.maximum(M_5, 5.0) / np.maximum(gm_tr[n5_pi], 10.0))
    T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None], log_mr5[:, None]])

    K5_v10_tr, K5_v10_te = pv2.mkl_rbf(D2_5_tr, D2_5_te, w_vis, 1.0)
    lo_v10, pr_v10 = pv2.solve_kr_loocv(K5_v10_tr, K5_v10_te, T_5)
    lo_v06, pr_v06 = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_5_tr, D2_5_te, w_vis, 0.6), T_5)
    lo_mm5, pr_mm5 = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_5_tr, D2_5_te, w_mm, 1.0), T_5)
    lo_p25, pr_p25 = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_5_tr, Z_5_te, w_vis, 2), T_5)

    lin_bks = [bk for bn in bns for bk in LIN_TOP[bn]]
    ml5 = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(
        np.hstack([blk_tr[bk][n5_pi] for bk in lin_bks]), T_5)
    lo_l5, pr_l5 = ml5.loo_pred_, ml5.predict(np.hstack([blk_te[bk][n5_ti] for bk in lin_bks]))

    s1_P_tr = {"v10": lo_v10[:, :K5], "v06": lo_v06[:, :K5], "mm": lo_mm5[:, :K5], "p2": lo_p25[:, :K5], "lin": lo_l5[:, :K5]}
    s1_P_te = {"v10": pr_v10[:, :K5], "v06": pr_v06[:, :K5], "mm": pr_mm5[:, :K5], "p2": pr_p25[:, :K5], "lin": pr_l5[:, :K5]}
    s1_M_tr = {
        "v10_l": np.expm1(lo_v10[:, K5]), "v10_s": np.maximum(lo_v10[:, K5 + 1], 0) ** 2,
        "v10_r": gm_tr[n5_pi] * np.exp(np.clip(lo_v10[:, K5 + 2], -2.0, 2.0)),
        "v06_l": np.expm1(lo_v06[:, K5]), "mm_l": np.expm1(lo_mm5[:, K5]),
        "mm_r": gm_tr[n5_pi] * np.exp(np.clip(lo_mm5[:, K5 + 2], -2.0, 2.0)),
        "p2_l": np.expm1(lo_p25[:, K5]), "lin_l": np.expm1(lo_l5[:, K5]),
        "all_mm_l": np.expm1(lo_mm[n5_pi, 0]),
    }
    s1_M_te = {
        "v10_l": np.expm1(pr_v10[:, K5]), "v10_s": np.maximum(pr_v10[:, K5 + 1], 0) ** 2,
        "v10_r": gm_te[n5_ti] * np.exp(np.clip(pr_v10[:, K5 + 2], -2.0, 2.0)),
        "v06_l": np.expm1(pr_v06[:, K5]), "mm_l": np.expm1(pr_mm5[:, K5]),
        "mm_r": gm_te[n5_ti] * np.exp(np.clip(pr_mm5[:, K5 + 2], -2.0, 2.0)),
        "p2_l": np.expm1(pr_p25[:, K5]), "lin_l": np.expm1(pr_l5[:, K5]),
        "all_mm_l": np.expm1(pr_mm[n5_ti, 0]),
    }
    if use_gpu_mt:
        s1_P_tr["gpu"] = gpu_tr["P_n5"][n5_pi]
        s1_P_te["gpu"] = gpu_te["P_n5"][n5_ti]
        s1_M_tr["gpu_d"] = gpu_tr["mass_dir"][n5_pi]
        s1_M_te["gpu_d"] = gpu_te["mass_dir"][n5_ti]
        s1_M_tr["gpu_r"] = gpu_tr["mass_rat"][n5_pi]
        s1_M_te["gpu_r"] = gpu_te["mass_rat"][n5_ti]

    P1_tr = np.clip(np.mean(list(s1_P_tr.values()), axis=0), 0, 1)
    P1_te = np.clip(np.mean(list(s1_P_te.values()), axis=0), 0, 1)

    cond_G_tr, cond_G_te = pv2.fit_cond_grams_exact_loo(K5_v10_tr, K5_v10_te, Y_5, G_5)
    def knn_G(sim, excl=False, k=15, temp=12.0):
        if excl:
            sim = sim.copy(); np.fill_diagonal(sim, -1e9)
        nn_i = np.argsort(-sim, axis=1)[:, :k]
        s = np.take_along_axis(sim, nn_i, 1)
        w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
        w = w / w.sum(axis=1, keepdims=True)
        pm = (G_5.sum(0) / np.maximum(Y_5.sum(0), 1.0))[None, :]
        gd = (Y_5[nn_i] * w[..., None]).sum(1)
        return np.where(gd > 1e-5, (G_5[nn_i] * w[..., None]).sum(1) / np.maximum(gd, 1e-6), pm).astype(np.float32)
    knn_G_tr, knn_G_te = knn_G(K5_v10_tr, True), knn_G(K5_v10_te, False)

    Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, pv2.PROMPTS)
    Mp_te, Gp_te, C_te = fast_mention_features(gem, n5_test, t_n5.vocab, pv2.PROMPTS)

    # Dual Co-occurrence stackers (proven +0.007 F1!)
    Xco_tr, Xco_te = np.hstack([P1_tr, C_tr / 3.0]), np.hstack([P1_te, C_te / 3.0])
    m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
    P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
    m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
    P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)

    # Clean 2-model n5k mass (QR_raw + QR_log)
    def mk_m5(s1_M, P_bl, C_m, cG, ids):
        rows = []
        for i, m in enumerate(ids):
            ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in pv2.PROMPTS]
            ecm = float((P_bl[i] * cG[i]).sum())
            row = [
                ms[0], ms[1], ms[2], float(np.median(ms)),
                np.log1p(ms[0]), np.log1p(ms[1]), np.log1p(ms[2]), np.log1p(np.median(ms)),
                ecm, np.log1p(ecm), float(P_bl[i].sum()), float((C_m[i] >= 1).sum()),
            ]
            for arr in s1_M.values():
                v = max(float(arr[i]), 1.0)
                row.extend([v, np.log(v)])
            rows.append(row)
        return np.array(rows, dtype=np.float64)

    Xm5_tr = mk_m5(s1_M_tr, P1_tr, C_tr, cond_G_tr, n5_pool)
    Xm5_te = mk_m5(s1_M_te, P1_te, C_te, cond_G_te, n5_test)

    def fit_m5_clean(Xtr, ytr, Xva):
        ly = np.log(np.maximum(ytr, 1.0))
        s = StandardScaler().fit(Xtr)
        Zt, Zv = s.transform(Xtr), s.transform(Xva)
        p1 = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Zt, ytr).predict(Zv), 5, 2000)
        mq = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Zt, ly)
        p2 = weighted_median_scale(ytr, np.exp(mq.predict(Zt))) * np.exp(mq.predict(Zv))
        return 0.52 * p1 + 0.48 * p2

    M5_oof = np.zeros(len(n5_pool))
    for itr, iva in KFold(5, shuffle=True, random_state=21 + seed).split(n5_pool):
        M5_oof[iva] = fit_m5_clean(Xm5_tr[itr], M_5[itr], Xm5_tr[iva])
    M5_te_hat = fit_m5_clean(Xm5_tr, M_5, Xm5_te)

    # Clean SINGLE-MODEL Stage-2 n5k fuser (bagged HGB only!)
    def item_stats(Y_s, C_s):
        freq = (Y_s.sum(0) + 1.0) / (len(Y_s) + 2.0)
        ma = (C_s >= 1).astype(np.float64)
        tp = (ma * Y_s).sum(0)
        return np.log(freq), (tp + 1.8) / (ma.sum(0) + 3.0), (tp + 0.9) / (Y_s.sum(0) + 3.0)

    def mk_fuser(P_d, Pbl, Pcl, Pcr, Mp, Gp, C, lf, gp, gr, Mh, Pgrp):
        N = len(Pbl)
        lp = np.log(np.clip(Pbl, 1e-3, 1 - 1e-3) / (1 - np.clip(Pbl, 1e-3, 1 - 1e-3)))
        g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
        sh_g = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
        ranks = np.argsort(np.argsort(-Pbl, axis=1), axis=1).astype(np.float32)
        pg_mat = np.where(grp_idx_5[None, :] >= 0, Pgrp[:, np.maximum(grp_idx_5, 0)], 0.5)
        cols = [v.ravel() for v in P_d.values()] + [
            Pbl.ravel(), lp.ravel(), Pcl.ravel(), Pcr.ravel(), pg_mat.ravel(),
            Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
            C.ravel(), (C == 0).ravel().astype(np.float32), np.log1p(g_max).ravel(), sh_g.ravel(),
            (lp * C).ravel(), (Pbl * (C == 0)).ravel(),
            np.broadcast_to(lf[None, :], (N, K5)).ravel(),
            np.broadcast_to(gp[None, :], (N, K5)).ravel(),
            np.broadcast_to(gr[None, :], (N, K5)).ravel(),
            np.broadcast_to(Pbl.sum(1, keepdims=True), (N, K5)).ravel(),
            np.broadcast_to(np.log1p(np.maximum(Mh, 1.0))[:, None], (N, K5)).ravel(),
            ranks.ravel(),
        ]
        return np.column_stack(cols).astype(np.float32)

    chunks = []
    for itr, iva in KFold(5, shuffle=True, random_state=50 + seed).split(n5_pool):
        lf, gp, gr = item_stats(Y_5[itr], C_tr[itr])
        chunks.append((iva, mk_fuser(
            {k: v[iva] for k, v in s1_P_tr.items()}, P1_tr[iva], P_cl_tr[iva], P_cr_tr[iva],
            {p: Mp_tr[p][iva] for p in pv2.PROMPTS}, {p: Gp_tr[p][iva] for p in pv2.PROMPTS},
            C_tr[iva], lf, gp, gr, M5_oof[iva], P_grp_mm_tr[n5_pi][iva],
        )))
    Xf_tr = np.vstack([c[1] for c in chunks])
    yf_tr = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
    lf, gp, gr = item_stats(Y_5, C_tr)
    Xf_te = mk_fuser(s1_P_te, P1_te, P_cl_te, P_cr_te, Mp_te, Gp_te, C_te, lf, gp, gr, M5_te_hat, P_grp_mm_te[n5_ti])

    P5_te = np.mean([
        HistGradientBoostingClassifier(
            max_iter=320, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
            l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 50 + lv
        ).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1].reshape(len(n5_test), K5)
        for lv in (25, 39)
    ], axis=0)

    P5_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
    for ci, (iva, Xsub) in enumerate(chunks):
        Xo = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
        yo = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
        P5_oof[iva] = HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
            l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 20 + ci
        ).fit(Xo, yo).predict_proba(Xsub)[:, 1].reshape(len(iva), K5)

    def bl_g(cG, kG, Gp, C, gG=None):
        gs = Gp["gepa"] + Gp["workshop_base"] + Gp["v1"]
        gm = np.where(C > 0, gs / np.maximum(C, 1.0), 0.0)
        if gG is not None:
            base_g = np.exp(0.50 * np.log(np.maximum(cG, 0.5)) + 0.25 * np.log(np.maximum(kG, 0.5)) + 0.25 * np.log(np.maximum(gG, 0.5)))
        else:
            base_g = np.exp(0.65 * np.log(np.maximum(cG, 0.5)) + 0.35 * np.log(np.maximum(kG, 0.5)))
        return np.where(C > 0, np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(gm, 0.5))), base_g)

    G5_tr = bl_g(cond_G_tr, knn_G_tr, Gp_tr, C_tr, gpu_tr["G_n5"][n5_pi] if use_gpu_mt else None)
    G5_te = bl_g(cond_G_te, knn_G_te, Gp_te, C_te, gpu_te["G_n5"][n5_ti] if use_gpu_mt else None)

    for ids, gidxs, Pm, Gm, Ma, oi, om, osp, oshp in [
        (n5_pool, n5_pi, P5_oof, G5_tr, M5_oof, ing_pool, mass_pool, sp_pool, shp_pool),
        (n5_test, n5_ti, P5_te, G5_te, M5_te_hat, ing_test, mass_test, sp_test, shp_test),
    ]:
        for i, (m, gi) in enumerate(zip(ids, gidxs)):
            tot = max(float(Ma[i]), 1.0)
            keep = optimal_joint_f1_subset(Pm[i], grps_5, group_weight=0.4, min_items=1, temp_bias=0.05)
            g = np.maximum(Gm[i, keep], 0.5)
            g = g * (tot / g.sum())
            oi[m] = {t_n5.vocab[k]: round(float(x), 1) for k, x in zip(keep, g)}
            om[gi] = tot
            eg = Pm[i] * np.maximum(Gm[i], 0.5)
            eg = eg * (tot / max(float(eg.sum()), 1e-6))
            osp[gi] = float((eg * ppg_5).sum())
            oshp[gi] = float((eg * ppg_5 * is_hp_5).sum())

    # =====================================================================
    # BOX 2B: TASK 1 — JANUARY (SURGICAL WINNERS: J2 + J3, v2 naming, LR+HGB!)
    # =====================================================================
    t_vis = H.Targets(b, pool, k=250)
    Y_vis_all, _, _ = t_vis.matrices(pool)
    vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}
    lo_jv, pr_jv = pv2.solve_kr_loocv(K_mm_tr, K_mm_te[ja_ti], Y_vis_all)
    visP_tr, visP_te = np.clip(lo_jv[ja_pi], 0, 1), np.clip(pr_jv, 0, 1)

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

    def featurize_jan_clean(ids, m_tp, visP, Pgv, Pgm, Ggm, st, Pgg=None):
        df, y_arr, meta = pv2.featurize_jan_cands(ids, meal_clusters, m_tp, visP, visP, vis_vocab_norm, st, gem)
        id_to_l = {m: i for i, m in enumerate(ids)}
        extra = []
        for (m, ci, c) in meta:
            li = id_to_l[m]
            cls = meal_clusters[m]
            grp = c["group"]
            gi_g = g2i.get(grp, -1)
            my_w = set(c["norm"].split())
            sgc = 0; sgmv = 0.0; sgsg = 0.0; is_sub = 0.0; is_sup = 0.0; mjac = 0.0
            for oj, oc in enumerate(cls):
                if oj == ci: continue
                if oc["group"] == grp and grp != UNMAPPED:
                    sgc += 1; sgmv = max(sgmv, float(len(oc["g"]))); sgsg += float(np.mean(list(oc["g"].values())))
                ow = set(oc["norm"].split())
                if my_w and ow and (my_w & ow):
                    mjac = max(mjac, len(my_w & ow) / len(my_w | ow))
                    if my_w < ow: is_sub = 1.0
                    elif ow < my_w: is_sup = 1.0
            r = {
                "pg_vis": float(Pgv[li, gi_g]) if gi_g >= 0 else 0.0,
                "pg_mm":  float(Pgm[li, gi_g]) if gi_g >= 0 else 0.0,
                "gg_mm":  float(Ggm[li, gi_g]) if gi_g >= 0 else 0.0,
                "sgc": float(sgc), "sgmv": sgmv,
                "sgrg": float(np.mean(list(c["g"].values()))) / max(sgsg + float(np.mean(list(c["g"].values()))), 1.0),
                "is_sub": is_sub, "is_sup": is_sup, "mjac": mjac,
            }
            if Pgg is not None:
                r["pg_gpu"] = float(Pgg[li, gi_g]) if gi_g >= 0 else 0.0
            extra.append(r)
        return pd.concat([df, pd.DataFrame(extra)], axis=1), y_arr, meta

    X_c_parts, y_c_parts, meta_tr_all, f_row = [], [], [], []
    kf_j = KFold(5, shuffle=True, random_state=100 + seed)
    for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
        in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
        st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
        iva_g = [ja_pi[j] for j in iva]
        Xf, yf, mf = featurize_jan_clean(in_va, meal_tp, visP_tr[iva], P_grp_vis_tr[iva_g], P_grp_mm_tr[iva_g],
                                         G_grp_mm_tr[iva_g], st, gpu_tr["P_grp"][iva_g] if use_gpu_mt else None)
        X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf); f_row.extend([fi_j] * len(Xf))
    X_c_tr = pd.concat(X_c_parts, ignore_index=True)
    y_c_tr = np.concatenate(y_c_parts)
    f_row = np.array(f_row)
    st_f = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
    X_c_te, _, meta_te = featurize_jan_clean(ja_test, None, visP_te, P_grp_vis_te[ja_ti], P_grp_mm_te[ja_ti],
                                             G_grp_mm_te[ja_ti], st_f, gpu_te["P_grp"][ja_ti] if use_gpu_mt else None)

    def fit_jan_clf(Xtr, ytr, Xva, s=0):
        sc_c = StandardScaler().fit(Xtr)
        pl = LogisticRegression(C=0.2, max_iter=400).fit(sc_c.transform(Xtr), ytr).predict_proba(sc_c.transform(Xva))[:, 1]
        ph = np.mean([
            HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=10,
                                           min_samples_leaf=25, l2_regularization=5.0, max_features=0.7,
                                           random_state=s * 10 + k).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
            for k in (0, 1, 2)
        ], axis=0)
        return 0.45 * pl + 0.55 * ph

    p_ja_oof = np.zeros(len(X_c_tr))
    for fi_j in range(5):
        mv = f_row == fi_j
        p_ja_oof[mv] = fit_jan_clf(X_c_tr.iloc[~mv], y_c_tr[~mv], X_c_tr.iloc[mv], s=fi_j)
    p_ja_te = fit_jan_clf(X_c_tr, y_c_tr, X_c_te, s=99)

    # Clean january mass
    def mk_mj(ids, gidxs, lo_v, lo_m, lo_p, gm_a, gpu_d=None):
        rows = []
        for m, gi in zip(ids, gidxs):
            ms = [max(float(sum(gem[p].get(m, ({}, None))[0].values())), 1.0) for p in pv2.PROMPTS]
            lms = [np.log(x) for x in ms]
            vm_v = max(float(np.expm1(lo_v[gi, 0])), 1.0)
            vm_m = max(float(np.expm1(lo_m[gi, 0])), 1.0)
            vm_s = max(float(max(lo_m[gi, 1], 0) ** 2), 1.0)
            vm_p = max(float(np.expm1(lo_p[gi, 0])), 1.0)
            mv_r = max(float(gm_a[gi] * np.exp(np.clip(lo_v[gi, 2], -2.0, 2.0))), 1.0)
            mm_r = max(float(gm_a[gi] * np.exp(np.clip(lo_m[gi, 2], -2.0, 2.0))), 1.0)
            r = [
                lms[0], lms[1], lms[2], float(np.median(lms)),
                ms[0], ms[1], ms[2], float(np.median(ms)),
                vm_v, np.log(vm_v), vm_m, np.log(vm_m), vm_s, np.log(vm_s), vm_p, np.log(vm_p),
                mv_r, np.log(mv_r), mm_r, np.log(mm_r),
            ]
            if gpu_d is not None:
                gd1, gd2 = max(float(gpu_d["mass_dir"][gi]), 1.0), max(float(gpu_d["mass_rat"][gi]), 1.0)
                r.extend([gd1, np.log(gd1), gd2, np.log(gd2)])
            rows.append(r)
        return np.array(rows, dtype=np.float64)

    Xmj_tr = mk_mj(ja_pool, ja_pi, lo_vis, lo_mm, lo_p2, gm_tr, gpu_tr)
    Xmj_te = mk_mj(ja_test, ja_ti, pr_vis, pr_mm, pr_p2, gm_te, gpu_te)
    ymj = b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64)

    def fit_mj_clean(Xtr, ytr, Xva):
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
        Mj_oof[iva] = fit_mj_clean(Xmj_tr[itr], ymj[itr], Xmj_tr[iva])
    Mj_te_hat = fit_mj_clean(Xmj_tr, ymj, Xmj_te)

    for ids, gidxs, mlist, parr, Ma, oi, om, osp, oshp in [
        (ja_pool, ja_pi, meta_tr_all, p_ja_oof, Mj_oof, ing_pool, mass_pool, sp_pool, shp_pool),
        (ja_test, ja_ti, meta_te, p_ja_te, Mj_te_hat, ing_test, mass_test, sp_test, shp_test),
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
            keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=0.95, min_items=1, temp_bias=0.42)
            shs = np.array([float(np.exp(np.mean([np.log(max(v, 1e-4)) for v in c["share"].values()]))) for c in items])
            sel = shs[keep]
            oi[m] = {items[k]["name"]: round(float(sh * tot / max(float(sel.sum()), 1e-6)), 1) for k, sh in zip(keep, sel)}
            eg = probs * shs
            eg = eg * (tot / max(float(eg.sum()), 1e-6))
            ppg_c = np.array([table.per_gram(c["name"], src="january") for c in items])
            hp_c = np.array([1.0 if c["group"] in pv2.HIGH_PROT_GROUPS else 0.0 for c in items])
            osp[gi] = float((eg * ppg_c).sum())
            oshp[gi] = float((eg * ppg_c * hp_c).sum())

    # =====================================================================
    # BOX 3: TASK 2 — CLEAN 3-MODEL PROTEIN STACKER (KR + QR50 + HGB)
    # =====================================================================
    grp_ppg = np.zeros(n_grps, dtype=np.float64)
    c_p = b.components[b.components.meal_id.isin(set(pool)) & (b.components.grams > 0)]
    gg_sum = c_p.groupby("food_group")[["protein_g", "grams"]].sum()
    for gname, jg in g2i.items():
        if gname in gg_sum.index and gg_sum.loc[gname, "grams"] > 0:
            grp_ppg[jg] = gg_sum.loc[gname, "protein_g"] / gg_sum.loc[gname, "grams"]

    t1_lk_pool = np.array([float(table.total(ing_pool.get(m, {}), src=source_of(m))) for m in pool])
    t1_lk_test = np.array([float(table.total(ing_test.get(m, {}), src=source_of(m))) for m in test])
    anc_tr = 0.5 * sp_pool + 0.5 * t1_lk_pool
    anc_te = 0.5 * sp_test + 0.5 * t1_lk_test
    lo_pres, pr_pres = pv2.solve_kr_loocv(K_mm_tr, K_mm_te, np.column_stack([
        yp_pool - anc_tr,
        np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(anc_tr, 0.0) + 5.0)),
    ]))
    p_res_add_tr = np.clip(anc_tr + lo_pres[:, 0], 0, 300)
    p_res_add_te = np.clip(anc_te + pr_pres[:, 0], 0, 300)
    p_res_mul_tr = np.clip((anc_tr + 5.0) * np.exp(np.clip(lo_pres[:, 1], -1.5, 1.5)) - 5.0, 0, 300)
    p_res_mul_te = np.clip((anc_te + 5.0) * np.exp(np.clip(pr_pres[:, 1], -1.5, 1.5)) - 5.0, 0, 300)

    def build_prot_X(ids, lo_v, lo_m, lo_p, ing_d, m_arr, sp_arr, shp_arr, Ggrp, p_anc, pr_add, pr_mul, gpu_d=None):
        rows = []
        for i, m in enumerate(ids):
            src = source_of(m)
            is_j = float(src == "january")
            mh = max(float(m_arr[i]), 5.0)
            t1_ing = ing_d.get(m, {})
            t1_lk = float(table.total(t1_ing, src=src))
            t1_usda = float(sum(g * usda_protein_per_gram(n) for n, g in t1_ing.items()))
            t1_hp = float(sum(g * table.per_gram(n, src=src) for n, g in t1_ing.items() if mapper(n) in pv2.HIGH_PROT_GROUPS))
            grp_prot_est = float((Ggrp[i] * grp_ppg).sum() * mh)

            dirs, lks, lrs, usdas, masses = [], [], [], [], []
            for p in pv2.PROMPTS:
                gd, d = gem[p].get(m, ({}, None))
                mp = max(float(sum(gd.values())), 10.0)
                lk = float(table.total(gd, src=src))
                ul = float(sum(g * usda_protein_per_gram(n) for n, g in gd.items()))
                sc_v = np.clip(mh / mp, 0.25, 4.0)
                dirs.append(float(d) if d is not None else lk)
                lks.append(lk); lrs.append(lk * sc_v); usdas.append(ul * sc_v); masses.append(mp)

            sc_med = np.clip(mh / max(float(np.median(masses)), 10.0), 0.25, 4.0)
            p_mm_add = np.clip(p_anc[i] + lo_m[i, 7], 0, 300)
            p_mm_mul = np.clip((p_anc[i] + 5.0) * np.exp(np.clip(lo_m[i, 8], -1.5, 1.5)) - 5.0, 0, 300)
            r = [
                is_j, mh, np.log(mh), t1_lk, float(sp_arr[i]), float(shp_arr[i]), t1_hp, t1_lk / mh,
                t1_usda, float(np.median(usdas)), grp_prot_est,
                np.clip(np.expm1(lo_v[i, 3]), 0, 300), np.clip(max(lo_v[i, 4], 0) ** 2, 0, 300),
                np.clip(lo_v[i, 5], 0, 300), np.clip(lo_v[i, 6], 0, 0.6) * mh,
                np.clip(np.expm1(lo_m[i, 3]), 0, 300), np.clip(max(lo_m[i, 4], 0) ** 2, 0, 300),
                np.clip(lo_m[i, 5], 0, 300), np.clip(lo_m[i, 6], 0, 0.6) * mh,
                np.clip(max(lo_p[i, 4], 0) ** 2, 0, 300), np.clip(lo_p[i, 6], 0, 0.6) * mh,
                p_mm_add, p_mm_mul, pr_add[i], pr_mul[i],
                float(np.expm1(lo_m[i, 9])), float(np.expm1(lo_m[i, 10])),
                dirs[0], dirs[1], dirs[2], float(np.median(dirs)), float(np.mean(dirs)) * sc_med,
                lks[0], lks[1], lks[2], float(np.median(lks)),
                lrs[0], lrs[1], lrs[2], float(np.median(lrs)),
                is_j * float(np.median(dirs)), is_j * t1_lk, is_j * float(sp_arr[i]),
                is_j * pr_add[i], is_j * p_mm_add,
            ]
            if gpu_d is not None:
                gp1 = float(gpu_d["prot_dir"][i])
                gp2 = float(gpu_d["prot_dens"][i]) * mh
                gp3 = float(gpu_d["prot_res"][i])
                r.extend([gp1, gp2, gp3, is_j * gp1, is_j * gp3])
            rows.append(r)
        return np.array(rows, dtype=np.float64)

    Xpt = build_prot_X(pool, lo_vis, lo_mm, lo_p2, ing_pool, mass_pool, sp_pool, shp_pool, G_grp_mm_tr, p_anc_tr, p_res_add_tr, p_res_mul_tr, gpu_tr)
    Xpv = build_prot_X(test, pr_vis, pr_mm, pr_p2, ing_test, mass_test, sp_test, shp_test, G_grp_mm_te, p_anc_te, p_res_add_te, p_res_mul_te, gpu_te)

    def fit_prot_3(Xtr, ytr, n5t, Xva, n5v, s=0):
        p_hgb = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=380, learning_rate=0.03,
                max_leaf_nodes=lv, min_samples_leaf=22, l2_regularization=3.0,
                max_features=0.75, random_state=s * 50 + lv
            ).fit(Xtr, ytr).predict(Xva), 0, None)
            for lv in (10, 18)
        ], axis=0)
        p_q50 = np.zeros(len(Xva))
        for mtr, mva, qa in [(n5t, n5v, 0.02), (~n5t, ~n5v, 0.04)]:
            sc_s = StandardScaler().fit(Xtr[mtr])
            p_q50[mva] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(
                np.clip(sc_s.transform(Xtr[mtr]), -8, 8), ytr[mtr]).predict(
                np.clip(sc_s.transform(Xva[mva]), -8, 8)), 0, None)
        mk_j = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
            Xtr, np.column_stack([np.sqrt(np.maximum(ytr, 0)), ytr]))
        pkj = mk_j.predict(Xva)
        p_kr = np.clip(0.5 * (np.maximum(pkj[:, 0], 0) ** 2) + 0.5 * pkj[:, 1], 0, None)
        return np.column_stack([p_hgb, p_q50, p_kr])

    oof3 = np.zeros((len(pool), 3))
    for fi_p, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=77 + seed).split(pool)):
        oof3[iva] = fit_prot_3(Xpt[itr], yp_pool[itr], is_n5_tr[itr], Xpt[iva], is_n5_tr[iva], s=fi_p)

    def opt_w3(M, y):
        r = minimize(lambda w: np.abs(M @ w - y).mean() + 0.01 * np.sum((w - 1 / 3) ** 2),
                     np.ones(3) / 3, bounds=[(0, 1)] * 3, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
        return r.x

    w5 = opt_w3(oof3[is_n5_tr], yp_pool[is_n5_tr])
    wj = opt_w3(oof3[~is_n5_tr], yp_pool[~is_n5_tr])
    te3 = fit_prot_3(Xpt, yp_pool, is_n5_tr, Xpv, is_n5_te, s=99)
    p_hat = np.where(is_n5_te, te3 @ w5, te3 @ wj)
    return ing_test, dict(zip(test, np.round(np.clip(p_hat, 0, None), 1)))


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()

    blk_all = {k: load_features_matrix(sp, fit_ids) for k, sp in V3_BLOCKS.items()}
    blk_all.update(v34.load_minilm(fit_ids))

    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    n_grps = len(all_groups)
    Y_grp_all = np.zeros((len(fit_ids), n_grps), dtype=np.float64)
    G_grp_all = np.zeros((len(fit_ids), n_grps), dtype=np.float64)
    for i, m in enumerate(fit_ids):
        tot = max(float(b.meals.loc[m, "total_mass_g"]), 1.0)
        for nm, gr in sc.truth[m]:
            if nm and mapper(nm) in g2i:
                Y_grp_all[i, g2i[mapper(nm)]] = 1.0
                G_grp_all[i, g2i[mapper(nm)]] += gr / tot
    aux_all = np.column_stack([
        np.log1p(np.maximum(b.meals.loc[fit_ids, "energy_kcal"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[fit_ids, "carb_g"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[fit_ids, "fat_g"].values, 0.0)),
    ]).astype(np.float32)

    print("=" * 126)
    print("PHASE 3 END-TO-END SHOWDOWN (5-FOLD CV | TARGET v2: InF1=0.8365 GrF1=0.8872 wM=15.19% P=4.127g)")
    print("=" * 126)

    for label, bns, use_gpu in [
        ("V3-A: 2B(S384+D518)+TXT",         ("S384", "D518"),      False),
        ("V3-B: 2B(Q+D518)+TXT",            ("Q", "D518"),         False),
        ("V3-C: 2B(S384+D518)+TXT+GPU_MT",  ("S384", "D518"),      True),
        ("V3-D: 2B(Q+D518)+TXT+GPU_MT",     ("Q", "D518"),         True),
        ("V3-E: 3B(Q+S384+D518)+TXT",       ("Q", "S384", "D518"), False),
        ("V3-F: 1B(S384)+TXT+GPU_MT",       ("S384",),             True),
    ]:
        t0 = time.time()
        oof_ing, oof_prot = {}, {}
        for fi, (tr, va) in enumerate(folds):
            ing, prot = build_v3(tr, va, blk_all, id_to_i, gem, all_groups, g2i, Y_grp_all, G_grp_all, aux_all,
                                 bns=bns, use_gpu_mt=use_gpu, seed=fi)
            oof_ing.update(ing); oof_prot.update(prot)
        res = score_predictions(fit_ids, oof_ing, oof_prot)
        a, n5, ja = res["all"], res["n5k"], res["january"]
        print(f"  {label:32s} | InF1={a['ingr_f1']:.4f} GrF1={a['group_f1']:.4f} wM={a['wMAPE']:5.2f}% mM={a['matched_wMAPE']:5.2f}% P={a['prot_mae']:.3f}g | "
              f"n5:{n5['ingr_f1']:.4f}/{n5['wMAPE']:5.2f}%/{n5['prot_mae']:.3f}g | "
              f"ja:{ja['ingr_f1']:.4f}/{ja['group_f1']:.4f}/{ja['wMAPE']:5.2f}%/{ja['prot_mae']:.3f}g ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

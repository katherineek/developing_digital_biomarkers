"""Phase 3B: January Task 1 v2 (5-fold CV on fit, n=522).

Fixes & upgrades over Phase 3A (0.7490 if1 / 0.8030 gf1 / 25.94% wMAPE):
  1. Proper inner 5-fold OOF target encoding (eliminates LOO negative-correlation bug that hurt HGB & LR!)
  2. Joint `ingr_f1 + group_f1` exact Poisson-Binomial DP decoding (`optimal_joint_f1_subset`)
  3. Exact `weighted_median_scale` for wMAPE (fixes -15g negative bias on heavy meals!)
  4. Richer candidate features: RBF vision probe + Linear vision probe, per-prompt precision priors,
     food-group OOF precision, relative share ranks, consensus gram variance
  5. Test adding high-prob vision candidates & multi-model (LR + HGB + MLP) probability blend
  6. Test per-prompt share weighting for matched_wMAPE
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge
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
    EigenKernelRidge,
    EigenRidge,
    load_features_matrix,
    normalise,
    optimal_f1_subset,
    optimal_joint_f1_subset,
    weighted_median_scale,
)
from foodlab import heads as H  # noqa: E402
from group_mapper import UNMAPPED  # noqa: E402
from matching import matched_pairs  # noqa: E402
from importlib import import_module  # noqa: E402

mod3 = import_module("03_january_task1")
cluster_meal_prompts = mod3.cluster_meal_prompts
PROMPTS = mod3.PROMPTS
Q_VIS = mod3.Q_VIS
D_912 = mod3.D_912
QD_912 = mod3.QD_912
OIL_BUTTER_WORDS = mod3.OIL_BUTTER_WORDS
CONDIMENT_WORDS = mod3.CONDIMENT_WORDS
DRINK_GROUPS = mod3.DRINK_GROUPS


def compute_stats_from_meals(meal_ids, meal_clusters, meal_tp, b_components, all_train_ids):
    """Build strictly leak-free frequency & precision statistics from `meal_ids`."""
    sub_set = set(meal_ids)
    comps = b_components[b_components.component != "deprecated"]
    jan_freq = collections.Counter(normalise(x) for x in comps[comps.meal_id.isin(sub_set)].component)
    all_freq = collections.Counter(normalise(x) for x in comps[comps.meal_id.isin(set(all_train_ids))].component)

    item_tot, item_pos = collections.Counter(), collections.Counter()
    grp_tot, grp_pos = collections.Counter(), collections.Counter()
    grp_pat_tot, grp_pat_pos = collections.Counter(), collections.Counter()
    item_pat_tot, item_pat_pos = collections.Counter(), collections.Counter()
    g_pos = g_tot = 0
    for m in meal_ids:
        for c, tp in zip(meal_clusters[m], meal_tp[m]):
            nn, grp = c["norm"], c["group"]
            nv = len(c["g"])
            item_tot[nn] += 1
            item_pos[nn] += tp
            grp_tot[grp] += 1
            grp_pos[grp] += tp
            grp_pat_tot[(grp, nv)] += 1
            grp_pat_pos[(grp, nv)] += tp
            item_pat_tot[(nn, nv)] += 1
            item_pat_pos[(nn, nv)] += tp
            g_tot += 1
            g_pos += tp
    return dict(
        n_jan=max(len(meal_ids), 1), n_all=max(len(all_train_ids), 1),
        jan_freq=jan_freq, all_freq=all_freq,
        item_tot=item_tot, item_pos=item_pos,
        grp_tot=grp_tot, grp_pos=grp_pos,
        grp_pat_tot=grp_pat_tot, grp_pat_pos=grp_pat_pos,
        item_pat_tot=item_pat_tot, item_pat_pos=item_pat_pos,
        global_rate=g_pos / max(g_tot, 1),
    )


def featurize_candidates(ids, meal_clusters, meal_tp, vis_P_lin, vis_P_rbf, vis_vocab_norm,
                         stats, gem, mapper):
    rows, y_list, meta = [], [], []
    gr = stats["global_rate"]
    for idx_m, m in enumerate(ids):
        cls = meal_clusters[m]
        tps = meal_tp[m] if meal_tp is not None else [0] * len(cls)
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
            nv = int(in_gepa + in_wb + in_v1)
            pat = int(in_gepa * 4 + in_wb * 2 + in_v1)

            sh_gepa = c["share"].get("gepa", 0.0)
            sh_wb = c["share"].get("workshop_base", 0.0)
            sh_v1 = c["share"].get("v1", 0.0)
            gs_pos = list(c["g"].values())
            shs_pos = list(c["share"].values())

            # Hierarchical empirical Bayes smoothing from strictly separate fold stats!
            g_rate = (stats["grp_pos"][grp] + 10.0 * gr) / (stats["grp_tot"][grp] + 10.0)
            gp_rate = (stats["grp_pat_pos"][(grp, nv)] + 8.0 * g_rate) / (stats["grp_pat_tot"][(grp, nv)] + 8.0)
            i_rate = (stats["item_pos"][nn] + 6.0 * gp_rate) / (stats["item_tot"][nn] + 6.0)
            ip_rate = (stats["item_pat_pos"][(nn, nv)] + 6.0 * i_rate) / (stats["item_pat_tot"][(nn, nv)] + 6.0)

            vi = vis_vocab_norm.get(nn)
            if vi is None:
                for alt in c["norms"]:
                    if alt in vis_vocab_norm:
                        vi = vis_vocab_norm[alt]
                        break
            vis_in = 1.0 if vi is not None else 0.0
            vp_lin = float(vis_P_lin[idx_m, vi]) if vi is not None else 0.0
            vp_rbf = float(vis_P_rbf[idx_m, vi]) if vi is not None else 0.0

            jf = stats["jan_freq"].get(nn, 0) / stats["n_jan"]
            af = stats["all_freq"].get(nn, 0) / stats["n_all"]

            # Prompt gram agreement (CV of predicted grams when >=2 prompts)
            g_std = float(np.std(gs_pos) / (np.mean(gs_pos) + 1.0)) if len(gs_pos) >= 2 else 0.5

            rows.append({
                "in_gepa": in_gepa, "in_wb": in_wb, "in_v1": in_v1,
                "n_votes": float(nv),
                "only_v1": float(pat == 1), "only_wb": float(pat == 2), "only_gepa": float(pat == 4),
                "gepa_wb": float(in_gepa and in_wb), "gepa_v1": float(in_gepa and in_v1), "wb_v1": float(in_wb and in_v1),
                "all3": float(nv == 3),
                "log_g_gepa": np.log1p(g_gepa), "log_g_wb": np.log1p(g_wb), "log_g_v1": np.log1p(g_v1),
                "log_g_mean": np.log1p(np.mean(gs_pos)), "log_g_max": np.log1p(np.max(gs_pos)),
                "log_g_min": np.log1p(np.min(gs_pos)), "g_cv": g_std,
                "sh_gepa": sh_gepa, "sh_wb": sh_wb, "sh_v1": sh_v1,
                "sh_mean": float(np.mean(shs_pos)), "sh_max": float(np.max(shs_pos)),
                "rank_g": float(ranks[ci]) / max(n_cl, 1),
                "is_top1": float(ranks[ci] == 0),
                "n_cl": float(n_cl),
                "n_gepa": float(n_items_p["gepa"]), "n_wb": float(n_items_p["workshop_base"]), "n_v1": float(n_items_p["v1"]),
                "is_mapped": float(grp != UNMAPPED),
                "is_oil_butter": float(bool(words & OIL_BUTTER_WORDS) or grp == "fats_oils"),
                "is_condiment": float(bool(words & CONDIMENT_WORDS) or grp == "herbs_spices_condiments"),
                "is_sauce": float(grp == "sauces_dressings"),
                "is_drink": float(grp in DRINK_GROUPS),
                "is_water": float(nn == "water"),
                "grp_prec": g_rate, "grp_pat_prec": gp_rate,
                "item_prec": i_rate, "item_pat_prec": ip_rate,
                "log_jf": np.log1p(jf * 500.0), "log_af": np.log1p(af * 2000.0),
                "vis_in": vis_in, "vp_lin": vp_lin, "vp_rbf": vp_rbf,
                "n_words": float(len(words)),
            })
            y_list.append(tp)
            meta.append((m, ci, c))
    return pd.DataFrame(rows), np.array(y_list, dtype=np.int32), meta


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]
    gem = load_all_gemini()

    print("=== Phase 3B: January Task 1 v2 (5-fold CV on fit, n=522) ===", flush=True)
    t0 = time.time()

    X_qd_all = load_features_matrix(QD_912, fit_ids)
    X_q_all = load_features_matrix(Q_VIS, fit_ids)
    X_d_all = load_features_matrix(D_912, fit_ids)
    id2i = {m: i for i, m in enumerate(fit_ids)}
    get_X = lambda arr, ids: arr[[id2i[m] for m in ids]]

    alphas_lin = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    alphas_k = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

    # Store OOF per-meal candidate lists + probabilities from each classifier + mass predictions
    oof_meal_cands = {}
    oof_probs = {k: {} for k in ("lr", "hgb", "mlp", "ens_lr_hgb", "ens_all")}
    oof_mass = collections.defaultdict(dict)

    for fi, (tr, va) in enumerate(folds):
        tr_jan = [m for m in tr if source_of(m) == "january"]
        va_jan = [m for m in va if source_of(m) == "january"]
        tr_jan_set = set(tr_jan)
        jan_in_tr = [i for i, m in enumerate(tr) if m in tr_jan_set]

        # 1) Vision models with exact LOOCV on `tr`
        y_m_all = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
        y_m_jan = np.log1p(b.meals.loc[tr_jan, "total_mass_g"].values.astype(np.float64))
        t_vis = H.Targets(b, tr, k=250)
        Y_vis_all, _, _ = t_vis.matrices(tr)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        X_tr_all_qd = get_X(X_qd_all, tr)
        X_va_jan_qd = get_X(X_qd_all, va_jan)
        X_tr_jan_qd = get_X(X_qd_all, tr_jan)

        vis_mass_tr, vis_mass_va = {}, {}
        m_ar = EigenRidge(alphas=alphas_lin, per_target=True, norm="zscore").fit(
            X_tr_all_qd, np.column_stack([y_m_all, Y_vis_all]))
        vis_mass_tr["all_ridge"] = np.expm1(m_ar.loo_pred_[jan_in_tr, 0])
        vis_P_lin_tr = np.clip(m_ar.loo_pred_[jan_in_tr, 1:], 0, 1)
        out_va = m_ar.predict(X_va_jan_qd)
        vis_mass_va["all_ridge"] = np.expm1(out_va[:, 0])
        vis_P_lin_va = np.clip(out_va[:, 1:], 0, 1)

        m_kr = EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2").fit(
            X_tr_all_qd, np.column_stack([y_m_all, Y_vis_all]))
        vis_mass_tr["all_rbf"] = np.expm1(m_kr.loo_pred_[jan_in_tr, 0])
        vis_P_rbf_tr = np.clip(m_kr.loo_pred_[jan_in_tr, 1:], 0, 1)
        out_kr_va = m_kr.predict(X_va_jan_qd)
        vis_mass_va["all_rbf"] = np.expm1(out_kr_va[:, 0])
        vis_P_rbf_va = np.clip(out_kr_va[:, 1:], 0, 1)

        m_lap = EigenKernelRidge("laplace", 1.0, alphas=alphas_k, per_target=False, norm="zscore_l2").fit(X_tr_all_qd, y_m_all)
        vis_mass_tr["all_lap"] = np.expm1(m_lap.loo_pred_[jan_in_tr])
        vis_mass_va["all_lap"] = np.expm1(m_lap.predict(X_va_jan_qd))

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

        # 2) Build clusters & labels for tr_jan, and clusters for va_jan
        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(tr_jan_set)].component)
        meal_clusters = {}
        meal_tp = {}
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

        # Proper INNER 5-FOLD OOF target encoding for tr_jan candidates (ZERO LOO negative correlation!)
        X_c_parts, y_c_parts = [], []
        kf = KFold(5, shuffle=True, random_state=100 + fi)
        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        for itr, iva in kf.split(tr_jan):
            in_tr_j = [tr_jan[j] for j in itr]
            in_va_j = [tr_jan[j] for j in iva]
            st_in = compute_stats_from_meals(in_tr_j, meal_clusters, meal_tp, b.components, tr_n5 + in_tr_j)
            Xf, yf, _ = featurize_candidates(
                in_va_j, meal_clusters, meal_tp, vis_P_lin_tr[iva], vis_P_rbf_tr[iva],
                vis_vocab_norm, st_in, gem, mapper)
            X_c_parts.append(Xf)
            y_c_parts.append(yf)
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)

        st_full = compute_stats_from_meals(tr_jan, meal_clusters, meal_tp, b.components, tr)
        X_c_va, _, meta_va = featurize_candidates(
            va_jan, meal_clusters, None, vis_P_lin_va, vis_P_rbf_va,
            vis_vocab_norm, st_full, gem, mapper)

        # Train 3 diverse calibrated classifiers on leak-free inner-OOF features
        sc_c = StandardScaler().fit(X_c_tr)
        Z_c_tr, Z_c_va = sc_c.transform(X_c_tr), sc_c.transform(X_c_va)

        lr_c = LogisticRegression(C=0.2, max_iter=500).fit(Z_c_tr, y_c_tr)
        p_lr = lr_c.predict_proba(Z_c_va)[:, 1]

        hgb_preds = []
        for s in (0, 1, 2):
            hc = HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25,
                l2_regularization=5.0, max_features=0.7, random_state=fi * 10 + s
            ).fit(X_c_tr, y_c_tr)
            hgb_preds.append(hc.predict_proba(X_c_va)[:, 1])
        p_hgb = np.mean(hgb_preds, axis=0)

        mlp_c = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=300,
                              early_stopping=True, random_state=fi).fit(Z_c_tr, y_c_tr)
        p_mlp = mlp_c.predict_proba(Z_c_va)[:, 1]

        p_lh = 0.50 * p_lr + 0.50 * p_hgb
        p_all = 0.40 * p_lr + 0.40 * p_hgb + 0.20 * p_mlp

        # Store per-meal
        by_m = collections.defaultdict(list)
        for idx_r, (m, ci, c) in enumerate(meta_va):
            by_m[m].append((c, p_lr[idx_r], p_hgb[idx_r], p_mlp[idx_r], p_lh[idx_r], p_all[idx_r]))
        for m in va_jan:
            lst = by_m[m]
            oof_meal_cands[m] = [x[0] for x in lst]
            oof_probs["lr"][m] = np.array([x[1] for x in lst])
            oof_probs["hgb"][m] = np.array([x[2] for x in lst])
            oof_probs["mlp"][m] = np.array([x[3] for x in lst])
            oof_probs["ens_lr_hgb"][m] = np.array([x[4] for x in lst])
            oof_probs["ens_all"][m] = np.array([x[5] for x in lst])

        # 3) Total mass models with EXACT weighted_median_scale!
        def build_mass_X(ids, vis_m):
            rows = []
            for idx_m, m in enumerate(ids):
                ms, ns = {}, {}
                bev_g = 0.0
                for p in PROMPTS:
                    gd = gem[p].get(m, ({}, None))[0]
                    ms[p] = float(sum(gd.values()))
                    ns[p] = float(len(gd))
                    bev_g += sum(v for k, v in gd.items() if mapper(k) in DRINK_GROUPS) / 3.0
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
                    "bev_g": bev_g, "has_bev": float(bev_g > 20.0),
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

        # Log-Ridge with exact wMAPE-optimal weighted median scale (computed via inner OOF!)
        m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xm_tr.values, lym_tr)
        s_rl = weighted_median_scale(ym_tr, np.exp(m_rl.loo_pred_))
        p_rl = s_rl * np.exp(m_rl.predict(Xm_va.values))

        # Log-Quantile(0.5) with wMAPE-optimal weighted median scale
        m_ql = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Ztr_m, lym_tr)
        s_ql = weighted_median_scale(ym_tr, np.exp(m_ql.predict(Ztr_m)))
        p_ql = s_ql * np.exp(m_ql.predict(Zva_m))

        # Raw QuantileRegressor (EXACT L1 loss directly on raw grams = EXACT wMAPE!!)
        m_qraw = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr_m, ym_tr)
        p_qraw = np.clip(m_qraw.predict(Zva_m), 15.0, 2500.0)

        # HGB MAE on raw grams (bagged 3 seeds)
        p_hgb_m = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=200, learning_rate=0.03,
                max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=3.0, random_state=fi * 10 + s
            ).fit(Xm_tr, ym_tr).predict(Xm_va), 15.0, 2500.0)
            for s in (0, 1, 2)
        ], axis=0)

        # Weighted geometric blend of 3-prompt median + vision ensemble (with wMAPE weighted median scale)
        v_blend_tr = np.exp(0.35 * Xm_tr["lv_all_rbf"] + 0.35 * Xm_tr["lv_all_lap"] + 0.30 * Xm_tr["lv_all_ridge"])
        v_blend_va = np.exp(0.35 * Xm_va["lv_all_rbf"] + 0.35 * Xm_va["lv_all_lap"] + 0.30 * Xm_va["lv_all_ridge"])
        g_blend_tr = np.exp(0.25 * Xm_tr["l_gepa"] + 0.35 * Xm_tr["l_wb"] + 0.40 * Xm_tr["l_v1"])
        g_blend_va = np.exp(0.25 * Xm_va["l_gepa"] + 0.35 * Xm_va["l_wb"] + 0.40 * Xm_va["l_v1"])
        raw_g_tr = np.sqrt(g_blend_tr * v_blend_tr)
        s_g = weighted_median_scale(ym_tr, raw_g_tr)
        p_geom = s_g * np.sqrt(g_blend_va * v_blend_va)

        p_ens_m = 0.25 * p_rl + 0.20 * p_ql + 0.20 * p_qraw + 0.15 * p_hgb_m + 0.20 * p_geom
        for i, m in enumerate(va_jan):
            oof_mass["rlog_wmed"][m] = float(p_rl[i])
            oof_mass["qlog_wmed"][m] = float(p_ql[i])
            oof_mass["qraw_L1"][m] = float(p_qraw[i])
            oof_mass["hgb_mae"][m] = float(p_hgb_m[i])
            oof_mass["geom_wmed"][m] = float(p_geom[i])
            oof_mass["ens_mass"][m] = float(p_ens_m[i])

    print(f"Finished 5-fold fits in {time.time()-t0:.1f}s\n", flush=True)

    print("--- 3B-1. January Total Mass Models (wMAPE % & bias) ---", flush=True)
    ym_true = b.meals.loc[jan_ids, "total_mass_g"].values
    for k, mp in oof_mass.items():
        pm = np.array([mp[m] for m in jan_ids])
        wm = 100.0 * np.abs(ym_true - pm).sum() / ym_true.sum()
        print(f"  {k:16s}: wMAPE={wm:.2f}%  bias={(pm - ym_true).mean():+.1f}g", flush=True)

    def make_preds(prob_map, mass_map, mode="dp", gw=0.0, bias=0.0, pw=(1.0, 1.0, 1.0)):
        pw_d = {"gepa": pw[0], "workshop_base": pw[1], "v1": pw[2]}
        out = {}
        for m in jan_ids:
            items = oof_meal_cands[m]
            probs = prob_map[m]
            if mode == "dp":
                keep = optimal_f1_subset(probs, min_items=1)
            elif mode == "joint":
                groups = [c["group"] for c in items]
                keep = optimal_joint_f1_subset(probs, groups, group_weight=gw, min_items=1, temp_bias=bias)
            else:
                keep = [i for i, p in enumerate(probs) if p >= gw] or [int(np.argmax(probs))]
            raw_sh = []
            for i in keep:
                c = items[i]
                num = sum(pw_d[p] * c["share"][p] for p in c["share"])
                den = sum(pw_d[p] for p in c["share"])
                raw_sh.append(max(num / den, 1e-4))
            s = sum(raw_sh)
            tot = mass_map[m]
            out[m] = {items[i]["name"]: round(float(sh * tot / s), 1) for i, sh in zip(keep, raw_sh)}
        return out

    print("\n--- 3B-2. Classifier Comparison (DP-F1, ens_mass) ---", flush=True)
    for k in ("lr", "hgb", "mlp", "ens_lr_hgb", "ens_all"):
        preds = make_preds(oof_probs[k], oof_mass["ens_mass"], mode="dp")
        r = sc.score(preds)
        unm = sum(sc.meal(m, preds[m])["unmapped"] for m in jan_ids)
        print(f"  {k:14s}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
              f"wM={r['weight_wmape']:.2f}% mM={r['matched_wmape']:.1f}% unm={unm} "
              f"miss={r['missed']} hal={r['hallucinated']}", flush=True)

    print("\n--- 3B-3. Joint (ingr_f1 + w * group_f1) DP Decoding Sweep (ens_all) ---", flush=True)
    for gw in (0.0, 0.3, 0.6, 1.0, 1.5):
        for tb in (0.0, 0.25, 0.45):
            preds = make_preds(oof_probs["ens_all"], oof_mass["ens_mass"], mode="joint", gw=gw, bias=tb)
            r = sc.score(preds)
            print(f"  gw={gw:.1f} bias={tb:+.2f}: if1={r['ingredient_f1']:.4f} gf1={r['group_f1']:.4f} "
                  f"sum={r['ingredient_f1']+r['group_f1']:.4f} mM={r['matched_wmape']:.1f}% "
                  f"miss={r['missed']} hal={r['hallucinated']}", flush=True)


if __name__ == "__main__":
    main()

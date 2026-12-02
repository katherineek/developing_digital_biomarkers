"""Unified 4-Backbone Hybrid Pipeline v2 for Food Image Benchmark (Task 1 + Task 2 Protein).

Usage:
    python pipeline_v2.py cv        # 5-fold stratified CV on `fit` (2,340 meals)
    python pipeline_v2.py heldout   # Train on `fit` (2,340), test ONCE on untouched `heldout` (583)
    python pipeline_v2.py final     # Train on ALL 2,923 training meals -> runs/stack_final/submission.zip

Architecture (zero extra API calls; uses the 3 cached Gemini 3.5 Flash-Lite prompts + 4 frozen local backbones):
  - Frozen vision backbones (9 L2-normalized multi-scale blocks):
      1. Qwen3-VL-2B   : vision_L05+L11, vision_L17, vision_L23+llm_L00_img
      2. DINOv2-base   : L03+L06 (cls+mean), L09+L12 (cls+mean)
      3. SigLIP-b224   : pooler+L12_mean, L09_mean+L12_std
      4. ConvNeXt-b224 : S3_mean, pooler+S4_mean+S4_max
  - Task 1 (n5k):
      4-backbone Multi-Kernel Learning (MKL) + Linear + Cosine kNN -> Dual Co-occurrence (Linear + RBF)
      -> Calibrated Per-Item Meta-Fuser (LR + bagged HGB with per-prompt Gemini mentions/grams & item priors)
      -> Exact Poisson-Binomial Joint (ingr_f1 + group_f1) DP Decoding
      -> Clean Exact-LOO L1 Total Mass Ensemble + Conditional Per-Ingredient Grams (LOO KR + kNN + Gemini)
  - Task 1 (january):
      3-prompt same_food clustering + smart canonical naming (0 unmapped)
      -> Leak-free inner-5-fold target-encoded Presence Ensemble (LR + HGB + MLP) with 4-backbone MKL vision probs
      -> Exact Poisson-Binomial Joint (ingr_f1 + group_f1) DP Decoding
      -> 4-backbone L1 Total Mass Ensemble + geometric mean per-prompt shares
  - Task 2 (protein):
      EnhancedProteinTable (train exact -> same_food -> USDA + source shrinkage)
      + 4-backbone MKL/Linear/kNN vision-to-protein & protein-density models
      + Task 1 -> Task 2 feedback (hard final_lookup + soft probabilistic expected lookup + upgraded M_hat)
      + Multi-family L1 stackers (HGB joint/src, QuantileRegressor(0.5) joint/src, Huber, Tabular RBF KR joint/src,
        PyTorch L1 MLP) combined via inner-OOF per-source L1 simplex weights.
"""
import collections
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(min(8, os.cpu_count() or 4))

HERE = os.path.dirname(os.path.abspath(__file__))
AUTO = os.path.join(HERE, "autoresearch")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if AUTO not in sys.path:
    sys.path.insert(0, AUTO)

from common import RUNS, bench, read_answers, source_of, validation_ids  # noqa: E402
from cv_eval import eval_cv, get_fit_ids, get_heldout_ids, get_scorer, load_all_gemini, print_summary, score_predictions  # noqa: E402
from fast_utils import (  # noqa: E402
    EigenKernelRidge,
    EigenRidge,
    fast_mention_features,
    load_features_matrix,
    normalise,
    optimal_joint_f1_subset,
    usda_nutrients_per_gram,
    usda_protein_per_gram,
    weighted_median_scale,
)
from foodlab import heads as H  # noqa: E402
from group_mapper import UNMAPPED  # noqa: E402
from matching import matched_pairs, same_food  # noqa: E402

PROMPTS = ("gepa", "workshop_base", "v1")

ALL_BLOCKS = {
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d_mid":   [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean"])],
    "d_late":  [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
    "s_sem":   [("siglip-b224", ["pooler", "L12_mean"])],
    "s_mid":   [("siglip-b224", ["L09_mean", "L12_std"])],
    "c_s3":    [("convnext-b224", ["S3_mean"])],
    "c_s4":    [("convnext-b224", ["pooler", "S4_mean", "S4_max"])],
}

# Proven 4-backbone Multi-Kernel weight profiles (from Phase 7 CV audit)
W_INGR = {"q_early": 0.10, "q_mid": 0.18, "q_late": 0.26, "d_mid": 0.05, "d_late": 0.11, "s_sem": 0.14, "s_mid": 0.06, "c_s3": 0.03, "c_s4": 0.07}
W_BAL  = {"q_early": 0.10, "q_mid": 0.16, "q_late": 0.22, "d_mid": 0.07, "d_late": 0.15, "s_sem": 0.11, "s_mid": 0.05, "c_s3": 0.05, "c_s4": 0.09}
W_MASS = {"q_early": 0.10, "q_mid": 0.14, "q_late": 0.14, "d_mid": 0.10, "d_late": 0.20, "s_sem": 0.08, "s_mid": 0.04, "c_s3": 0.07, "c_s4": 0.13}
W_Q    = {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50}
W_D    = {"d_mid": 0.35, "d_late": 0.65}
W_S    = {"s_sem": 0.65, "s_mid": 0.35}
W_C    = {"c_s3": 0.35, "c_s4": 0.65}

OIL_BUTTER_WORDS = {"oil", "butter", "margarine", "ghee", "lard", "shortening", "grease"}
CONDIMENT_WORDS = {"salt", "pepper", "vinegar", "garlic", "herb", "spice", "paprika", "parsley", "cilantro",
                   "oregano", "basil", "thyme", "cumin", "cinnamon", "ginger", "mustard", "lemon", "lime"}
DRINK_GROUPS = {"water_unsweetened_drinks", "fruit_juice", "sweet_drinks_juices"}
HIGH_PROT_GROUPS = {"poultry", "red_meat", "processed_meat", "fish_seafood", "eggs", "cheese", "milk_yogurt", "legumes_soy", "nuts_seeds"}
MEAT_FISH_GROUPS = {"poultry", "red_meat", "processed_meat", "fish_seafood"}
DAIRY_EGG_GROUPS = {"eggs", "cheese", "milk_yogurt"}
CARB_GROUPS = {"grains_starches", "whole_grains", "potatoes_starchy_veg", "breakfast_cereals", "sweets_desserts", "pizza_sandwiches"}
VEG_FRUIT_GROUPS = {"leafy_greens", "cruciferous_vegetables", "alliums", "mushrooms", "other_vegetables", "mixed_salads", "fruit"}


# =========================================================================
# Kernel & math primitives
# =========================================================================
def norm_block(X_tr, X_va):
    mu = X_tr.mean(0)
    sd = X_tr.std(0) + 1e-6
    zt = (X_tr - mu) / sd
    zv = (X_va - mu) / sd
    zt = zt / (np.linalg.norm(zt, axis=1, keepdims=True) + 1e-8)
    zv = zv / (np.linalg.norm(zv, axis=1, keepdims=True) + 1e-8)
    return zt.astype(np.float64), zv.astype(np.float64)


def block_d2(A, B):
    aa = np.sum(A * A, axis=1, keepdims=True)
    bb = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)


def precompute_block_kernels(blk_tr, blk_va):
    """Return normalized squared distances D2_tr, D2_va and unit-norm arrays Z_tr, Z_va per block."""
    D2_tr, D2_va, Z_tr, Z_va = {}, {}, {}, {}
    for bk in blk_tr:
        zt, zv = norm_block(blk_tr[bk], blk_va[bk])
        Z_tr[bk], Z_va[bk] = zt, zv
        d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
        D2_tr[bk] = block_d2(zt, zt) / d_sc
        D2_va[bk] = block_d2(zv, zt) / d_sc
    return D2_tr, D2_va, Z_tr, Z_va


def mkl_rbf(D2_tr, D2_va, weights, gamma=1.0, sub_tr=None, sub_va=None):
    wsum = sum(weights.values())
    if sub_tr is None:
        dt = sum((w / wsum) * D2_tr[bk] for bk, w in weights.items())
        dv = sum((w / wsum) * D2_va[bk] for bk, w in weights.items())
        if sub_va is not None:
            dv = dv[sub_va]
    else:
        dt = sum((w / wsum) * D2_tr[bk][np.ix_(sub_tr, sub_tr)] for bk, w in weights.items())
        if sub_va is None:
            dv = sum((w / wsum) * D2_va[bk][:, sub_tr] for bk, w in weights.items())
        else:
            dv = sum((w / wsum) * D2_va[bk][np.ix_(sub_va, sub_tr)] for bk, w in weights.items())
    return np.exp(-gamma * dt), np.exp(-gamma * dv)


def mkl_poly(Z_tr, Z_va, weights, deg=2):
    wsum = sum(weights.values())
    dt = sum((w / wsum) * (Z_tr[bk] @ Z_tr[bk].T) for bk, w in weights.items())
    dv = sum((w / wsum) * (Z_va[bk] @ Z_tr[bk].T) for bk, w in weights.items())
    return (1.0 + dt) ** deg, (1.0 + dv) ** deg


def solve_kr_loocv(K_tr, K_va, Y, alphas=(0.005, 0.015, 0.05, 0.15, 0.5, 1.5, 5.0), per_target=True):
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
        return loo_pred[:, 0], va_pred[:, 0]
    return loo_pred, va_pred


def fit_cond_grams_exact_loo(K_tr, K_va, Y_tr, G_tr):
    """Conditional log(G | Y=1) per vocab item with EXACT LOO on train (zero in-sample leak)."""
    n_tr, K = Y_tr.shape
    n_va = K_va.shape[0]
    G_loo = np.zeros((n_tr, K), dtype=np.float32)
    G_va = np.zeros((n_va, K), dtype=np.float32)
    alphas = (0.15, 0.5, 1.5, 5.0)
    for j in range(K):
        pos = np.where(Y_tr[:, j] > 0.5)[0]
        if len(pos) == 0:
            G_loo[:, j] = 10.0; G_va[:, j] = 10.0
            continue
        y = np.log(np.maximum(G_tr[pos, j], 0.5))
        ym = float(y.mean())
        if len(pos) < 8:
            val = float(np.exp(ym))
            G_loo[:, j] = val; G_va[:, j] = val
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
        pred_tr = ym + K_tr[:, pos] @ c
        pred_tr[pos] = best_loo_pos
        G_loo[:, j] = np.clip(np.exp(pred_tr), 0.5, 1000.0)
    return G_loo, G_va


# =========================================================================
# Enhanced ProteinTable (exact train -> same_food train -> USDA + source shrinkage)
# =========================================================================
class EnhancedProteinTable:
    def __init__(self, pool_ids):
        b = bench()
        c = b.components[b.components.meal_id.isin(set(pool_ids))].copy()
        c["key"] = c.component.map(lambda s: normalise(str(s)))
        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        self.grams = g.grams.to_dict()
        self.by_head = collections.defaultdict(list)
        for k in self.train:
            if k:
                self.by_head[k.split()[-1]].append(k)
        self.keys = list(self.train.keys())
        self._sf_cache = {}
        self.by_src = {}
        for src in ("n5k", "january"):
            sub = {m for m in pool_ids if source_of(m) == src}
            cs = c[c.meal_id.isin(sub)]
            gs = cs.groupby("key")[["protein_g", "grams"]].sum()
            gs = gs[gs.grams > 0]
            self.by_src[src] = (gs.protein_g.to_dict(), gs.grams.to_dict())

    def per_gram(self, name, src=None):
        k = normalise(name)
        base = self.train.get(k)
        if base is None and k:
            base = self._sf_cache.get(k)
            if base is None:
                cands = self.by_head.get(k.split()[-1], [])
                hits = [ck for ck in cands if same_food(k, ck)]
                if not hits:
                    hits = [ck for ck in self.keys if ck and same_food(k, ck)]
                if hits:
                    num = sum(self.train[ck] * self.grams[ck] for ck in hits)
                    den = sum(self.grams[ck] for ck in hits)
                    base = num / max(den, 1e-6)
                else:
                    base = usda_protein_per_gram(name)
                self._sf_cache[k] = base
        if base is None:
            base = usda_protein_per_gram(name)
        if src is not None and k:
            sp, sg = self.by_src[src]
            if k in sg:
                return (sp[k] + 100.0 * base) / (sg[k] + 100.0)
        return base

    def total(self, ingredients, src=None):
        return sum(g * self.per_gram(n, src=src) for n, g in ingredients.items())


# =========================================================================
# January clustering & candidate featurization
# =========================================================================
def cluster_meal_prompts(gem, meal_id, mapper, train_jan_freq=None):
    train_jan_freq = train_jan_freq or {}
    prompt_items, prompt_totals = {}, {}
    for p in PROMPTS:
        gdict = gem[p].get(meal_id, ({}, None))[0]
        agg, raw_best = {}, {}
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
    for p in PROMPTS:
        used = set()
        for nn, gr, rn in prompt_items[p]:
            hit = None
            for ci, cl in enumerate(clusters):
                if ci not in used and nn in cl["norms"]:
                    hit = ci; break
            if hit is None:
                for ci, cl in enumerate(clusters):
                    if ci not in used and any(same_food(nn, ex) for ex in cl["norms"]):
                        hit = ci; break
            if hit is None:
                clusters.append({"norms": {nn}, "raws": [(p, rn, nn, gr)],
                                 "g": {p: gr}, "share": {p: gr / prompt_totals[p]}})
                used.add(len(clusters) - 1)
            else:
                cl = clusters[hit]
                cl["norms"].add(nn)
                cl["raws"].append((p, rn, nn, gr))
                cl["g"][p] = cl["g"].get(p, 0.0) + gr
                cl["share"][p] = cl["g"][p] / prompt_totals[p]
                used.add(hit)

    for cl in clusters:
        cands = []
        for p, rn, nn, gr in cl["raws"]:
            grp = mapper(rn); mapped = 1 if grp != UNMAPPED else 0
            grp_n = mapper(nn); mapped_n = 1 if grp_n != UNMAPPED else 0
            freq = train_jan_freq.get(nn, 0)
            p_prio = {"gepa": 2, "workshop_base": 1, "v1": 0}[p]
            if mapped:
                cands.append((2, freq, p_prio, -len(rn), rn, nn, grp))
            if mapped_n:
                cands.append((1, freq, p_prio, -len(nn), nn, nn, grp_n))
            cands.append((0, freq, p_prio, -len(rn), rn, nn, grp))
        cands.sort(reverse=True)
        best = cands[0]
        cl["name"], cl["norm"], cl["group"] = best[4], best[5], best[6]
    return clusters, prompt_totals


def compute_jan_stats(meal_ids, meal_clusters, meal_tp, b_components, all_train_ids):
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
            nn, grp, nv = c["norm"], c["group"], len(c["g"])
            item_tot[nn] += 1; item_pos[nn] += tp
            grp_tot[grp] += 1; grp_pos[grp] += tp
            grp_pat_tot[(grp, nv)] += 1; grp_pat_pos[(grp, nv)] += tp
            item_pat_tot[(nn, nv)] += 1; item_pat_pos[(nn, nv)] += tp
            g_tot += 1; g_pos += tp
    return dict(
        n_jan=max(len(meal_ids), 1), n_all=max(len(all_train_ids), 1),
        jan_freq=jan_freq, all_freq=all_freq,
        item_tot=item_tot, item_pos=item_pos, grp_tot=grp_tot, grp_pos=grp_pos,
        grp_pat_tot=grp_pat_tot, grp_pat_pos=grp_pat_pos,
        item_pat_tot=item_pat_tot, item_pat_pos=item_pat_pos,
        global_rate=g_pos / max(g_tot, 1),
    )


def featurize_jan_cands(ids, meal_clusters, meal_tp, vis_P_lin, vis_P_rbf, vis_vocab_norm, stats, gem):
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
            g_gepa, g_wb, g_v1 = c["g"].get("gepa", 0.0), c["g"].get("workshop_base", 0.0), c["g"].get("v1", 0.0)
            in_gepa, in_wb, in_v1 = float("gepa" in c["g"]), float("workshop_base" in c["g"]), float("v1" in c["g"])
            nv = int(in_gepa + in_wb + in_v1)
            pat = int(in_gepa * 4 + in_wb * 2 + in_v1)
            gs_pos, shs_pos = list(c["g"].values()), list(c["share"].values())

            g_rate = (stats["grp_pos"][grp] + 10.0 * gr) / (stats["grp_tot"][grp] + 10.0)
            gp_rate = (stats["grp_pat_pos"][(grp, nv)] + 8.0 * g_rate) / (stats["grp_pat_tot"][(grp, nv)] + 8.0)
            i_rate = (stats["item_pos"][nn] + 6.0 * gp_rate) / (stats["item_tot"][nn] + 6.0)
            ip_rate = (stats["item_pat_pos"][(nn, nv)] + 6.0 * i_rate) / (stats["item_pat_tot"][(nn, nv)] + 6.0)

            vi = vis_vocab_norm.get(nn)
            if vi is None:
                for alt in c["norms"]:
                    if alt in vis_vocab_norm:
                        vi = vis_vocab_norm[alt]; break
            vis_in = 1.0 if vi is not None else 0.0
            vp_lin = float(vis_P_lin[idx_m, vi]) if vi is not None else 0.0
            vp_rbf = float(vis_P_rbf[idx_m, vi]) if vi is not None else 0.0
            jf = stats["jan_freq"].get(nn, 0) / stats["n_jan"]
            af = stats["all_freq"].get(nn, 0) / stats["n_all"]
            g_std = float(np.std(gs_pos) / (np.mean(gs_pos) + 1.0)) if len(gs_pos) >= 2 else 0.5

            rows.append({
                "in_gepa": in_gepa, "in_wb": in_wb, "in_v1": in_v1, "n_votes": float(nv),
                "only_v1": float(pat == 1), "only_wb": float(pat == 2), "only_gepa": float(pat == 4),
                "gepa_wb": float(in_gepa and in_wb), "gepa_v1": float(in_gepa and in_v1), "wb_v1": float(in_wb and in_v1),
                "all3": float(nv == 3),
                "log_g_gepa": np.log1p(g_gepa), "log_g_wb": np.log1p(g_wb), "log_g_v1": np.log1p(g_v1),
                "log_g_mean": np.log1p(np.mean(gs_pos)), "log_g_max": np.log1p(np.max(gs_pos)),
                "log_g_min": np.log1p(np.min(gs_pos)), "g_cv": g_std,
                "sh_gepa": c["share"].get("gepa", 0.0), "sh_wb": c["share"].get("workshop_base", 0.0), "sh_v1": c["share"].get("v1", 0.0),
                "sh_mean": float(np.mean(shs_pos)), "sh_max": float(np.max(shs_pos)),
                "rank_g": float(ranks[ci]) / max(n_cl, 1), "is_top1": float(ranks[ci] == 0), "n_cl": float(n_cl),
                "n_gepa": float(n_items_p["gepa"]), "n_wb": float(n_items_p["workshop_base"]), "n_v1": float(n_items_p["v1"]),
                "is_mapped": float(grp != UNMAPPED),
                "is_oil_butter": float(bool(words & OIL_BUTTER_WORDS) or grp == "fats_oils"),
                "is_condiment": float(bool(words & CONDIMENT_WORDS) or grp == "herbs_spices_condiments"),
                "is_sauce": float(grp == "sauces_dressings"),
                "is_drink": float(grp in DRINK_GROUPS), "is_water": float(nn == "water"),
                "grp_prec": g_rate, "grp_pat_prec": gp_rate, "item_prec": i_rate, "item_pat_prec": ip_rate,
                "log_jf": np.log1p(jf * 500.0), "log_af": np.log1p(af * 2000.0),
                "vis_in": vis_in, "vp_lin": vp_lin, "vp_rbf": vp_rbf, "n_words": float(len(words)),
            })
            y_list.append(tp)
            meta.append((m, ci, c))
    return pd.DataFrame(rows), np.array(y_list, dtype=np.int32), meta


# =========================================================================
# PyTorch L1 Tabular MLP for Task 2 Protein
# =========================================================================
def fit_predict_l1_mlp(X_tr, y_tr, X_va, seeds=(0, 1, 2)):
    sc = StandardScaler().fit(X_tr)
    Ztr = torch.tensor(np.clip(sc.transform(X_tr), -8, 8), dtype=torch.float32)
    Zva = torch.tensor(np.clip(sc.transform(X_va), -8, 8), dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    preds = []
    for s in seeds:
        torch.manual_seed(s)
        net = nn.Sequential(
            nn.Linear(Ztr.shape[1], 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        epochs = 120
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.L1Loss()
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(Ztr))
            for i in range(0, len(Ztr), 64):
                idx = perm[i:i + 64]
                loss = loss_fn(net(Ztr[idx]).squeeze(-1), yt[idx])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds.append(np.clip(net(Zva).squeeze(-1).numpy(), 0.0, None))
    return np.mean(preds, axis=0)


# =========================================================================
# MAIN UNIFIED PIPELINE: build(pool, test)
# =========================================================================
def build(pool, test, seed=0):
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    gem = load_all_gemini()
    table = EnhancedProteinTable(pool)

    # Load all 9 feature blocks for pool + test
    blk_tr = {bk: load_features_matrix(spec, pool) for bk, spec in ALL_BLOCKS.items()}
    blk_te = {bk: load_features_matrix(spec, test) for bk, spec in ALL_BLOCKS.items()}

    # Precompute all-pool & test block distances once!
    D2_all_tr, D2_all_te, Z_all_tr, Z_all_te = precompute_block_kernels(blk_tr, blk_te)

    n5_pool_idx = [i for i, m in enumerate(pool) if source_of(m) == "n5k"]
    ja_pool_idx = [i for i, m in enumerate(pool) if source_of(m) == "january"]
    n5_test_idx = [i for i, m in enumerate(test) if source_of(m) == "n5k"]
    ja_test_idx = [i for i, m in enumerate(test) if source_of(m) == "january"]

    n5_pool = [pool[i] for i in n5_pool_idx]
    ja_pool = [pool[i] for i in ja_pool_idx]
    n5_test = [test[i] for i in n5_test_idx]
    ja_test = [test[i] for i in ja_test_idx]

    # Outputs for BOTH pool (strictly OOF for Task 2 stacking!) and test
    ing_pool, ing_test = {}, {}
    mass_pool = np.zeros(len(pool), dtype=np.float64)
    mass_test = np.zeros(len(test), dtype=np.float64)
    soft_prot_pool = np.zeros(len(pool), dtype=np.float64)
    soft_prot_test = np.zeros(len(test), dtype=np.float64)
    soft_hp_pool = np.zeros(len(pool), dtype=np.float64)
    soft_hp_test = np.zeros(len(test), dtype=np.float64)

    # =====================================================================
    # PART 1: TASK 1 — n5k (cafeteria)
    # =====================================================================
    if n5_pool and n5_test:
        blk_n5_tr = {bk: blk_tr[bk][n5_pool_idx] for bk in ALL_BLOCKS}
        blk_n5_te = {bk: blk_te[bk][n5_test_idx] for bk in ALL_BLOCKS}
        D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = precompute_block_kernels(blk_n5_tr, blk_n5_te)

        t_n5 = H.Targets(b, n5_pool, k=215)
        Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
        K5 = len(t_n5.vocab)
        grps_5 = [mapper(v) for v in t_n5.vocab]
        ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab], dtype=np.float64)
        is_hp_5 = np.array([1.0 if g in HIGH_PROT_GROUPS else 0.0 for g in grps_5], dtype=np.float64)

        T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None]])
        s1_P_tr, s1_P_te, s1_M_tr, s1_M_te = {}, {}, {}, {}

        K_bal_tr, K_bal_te = mkl_rbf(D2_5_tr, D2_5_te, W_BAL, 1.0)
        for mname, Ktr, Kte in [
            ("ingr_g06", *mkl_rbf(D2_5_tr, D2_5_te, W_INGR, 0.6)),
            ("ingr_g10", *mkl_rbf(D2_5_tr, D2_5_te, W_INGR, 1.0)),
            ("bal_g10",  K_bal_tr, K_bal_te),
            ("mass_g12", *mkl_rbf(D2_5_tr, D2_5_te, W_MASS, 1.2)),
            ("mass_g20", *mkl_rbf(D2_5_tr, D2_5_te, W_MASS, 2.0)),
            ("poly2",    *mkl_poly(Z_5_tr, Z_5_te, W_INGR, 2)),
            ("q_g07",    *mkl_rbf(D2_5_tr, D2_5_te, W_Q, 0.7)),
            ("d_g10",    *mkl_rbf(D2_5_tr, D2_5_te, W_D, 1.0)),
            ("s_g10",    *mkl_rbf(D2_5_tr, D2_5_te, W_S, 1.0)),
            ("c_g10",    *mkl_rbf(D2_5_tr, D2_5_te, W_C, 1.0)),
        ]:
            lo, pr = solve_kr_loocv(Ktr, Kte, T_5)
            s1_P_tr[mname], s1_P_te[mname] = lo[:, :K5], pr[:, :K5]
            s1_M_tr[mname + "_l"], s1_M_te[mname + "_l"] = np.expm1(lo[:, K5]), np.expm1(pr[:, K5])
            s1_M_tr[mname + "_s"], s1_M_te[mname + "_s"] = np.maximum(lo[:, K5 + 1], 0) ** 2, np.maximum(pr[:, K5 + 1], 0) ** 2

        # Linear Ridge across 4-backbone core blocks
        lin_bks = ("q_mid", "q_late", "d_late", "s_sem", "c_s4")
        X5_lin_tr = np.hstack([blk_n5_tr[bk] for bk in lin_bks])
        X5_lin_te = np.hstack([blk_n5_te[bk] for bk in lin_bks])
        m_lin5 = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(X5_lin_tr, T_5)
        lo_l5, pr_l5 = m_lin5.loo_pred_, m_lin5.predict(X5_lin_te)
        s1_P_tr["lin_4b"], s1_P_te["lin_4b"] = lo_l5[:, :K5], pr_l5[:, :K5]
        s1_M_tr["lin_4b_l"], s1_M_te["lin_4b_l"] = np.expm1(lo_l5[:, K5]), np.expm1(pr_l5[:, K5])
        s1_M_tr["lin_4b_s"], s1_M_te["lin_4b_s"] = np.maximum(lo_l5[:, K5 + 1], 0) ** 2, np.maximum(pr_l5[:, K5 + 1], 0) ** 2

        # Cosine kNN on balanced 4-backbone MKL
        def knn_5(sim, excl=False, k=15, temp=12.0):
            if excl:
                sim = sim.copy(); np.fill_diagonal(sim, -1e9)
            nn_i = np.argsort(-sim, axis=1)[:, :k]
            s = np.take_along_axis(sim, nn_i, 1)
            w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
            w = w / w.sum(axis=1, keepdims=True)
            P = (Y_5[nn_i] * w[..., None]).sum(1)
            pm = (G_5.sum(0) / np.maximum(Y_5.sum(0), 1.0))[None, :]
            gd = (Y_5[nn_i] * w[..., None]).sum(1)
            G = np.where(gd > 1e-5, (G_5[nn_i] * w[..., None]).sum(1) / np.maximum(gd, 1e-6), pm)
            M = np.expm1((np.log1p(M_5)[nn_i] * w).sum(1))
            return P.astype(np.float32), G.astype(np.float32), M.astype(np.float32)

        knn_P_tr, knn_G_tr, knn_M_tr = knn_5(K_bal_tr, excl=True)
        knn_P_te, knn_G_te, knn_M_te = knn_5(K_bal_te, excl=False)
        s1_P_tr["knn"], s1_P_te["knn"] = knn_P_tr, knn_P_te
        s1_M_tr["knn"], s1_M_te["knn"] = knn_M_tr, knn_M_te

        # Exact-LOO conditional grams
        cond_G_tr, cond_G_te = fit_cond_grams_exact_loo(K_bal_tr, K_bal_te, Y_5, G_5)

        Mp_5_tr, Gp_5_tr, C_5_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, PROMPTS)
        Mp_5_te, Gp_5_te, C_5_te = fast_mention_features(gem, n5_test, t_n5.vocab, PROMPTS)

        P1_tr_bl = (0.25 * s1_P_tr["ingr_g06"] + 0.20 * s1_P_tr["ingr_g10"] + 0.18 * s1_P_tr["poly2"]
                    + 0.14 * s1_P_tr["bal_g10"] + 0.08 * s1_P_tr["q_g07"] + 0.05 * s1_P_tr["s_g10"]
                    + 0.06 * s1_P_tr["lin_4b"] + 0.04 * s1_P_tr["knn"]).clip(0, 1)
        P1_te_bl = (0.25 * s1_P_te["ingr_g06"] + 0.20 * s1_P_te["ingr_g10"] + 0.18 * s1_P_te["poly2"]
                    + 0.14 * s1_P_te["bal_g10"] + 0.08 * s1_P_te["q_g07"] + 0.05 * s1_P_te["s_g10"]
                    + 0.06 * s1_P_te["lin_4b"] + 0.04 * s1_P_te["knn"]).clip(0, 1)

        # Dual Co-occurrence (Linear + RBF)
        Xco_tr, Xco_te = np.hstack([P1_tr_bl, C_5_tr / 3.0]), np.hstack([P1_te_bl, C_5_te / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
        P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
        m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
        P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)

        # --- Stage 4: Clean L1 Total Mass Ensemble (with inner 5-fold OOF for pool!) ---
        def build_m5_X(s1_M, P_bl, C_mat, cond_G, ids):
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

        Xm5_tr = build_m5_X(s1_M_tr, P1_tr_bl, C_5_tr, cond_G_tr, n5_pool)
        Xm5_te = build_m5_X(s1_M_te, P1_te_bl, C_5_te, cond_G_te, n5_test)
        ym5 = M_5.astype(np.float64)

        def fit_pred_n5_mass(Xtr_df, ytr, Xva_df, s_seed=0):
            ly = np.log(np.maximum(ytr, 1.0))
            sc_m = StandardScaler().fit(Xtr_df)
            Ztr, Zva = sc_m.transform(Xtr_df), sc_m.transform(Xva_df)
            m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xtr_df.values, ly)
            p_rl = weighted_median_scale(ytr, np.exp(m_rl.loo_pred_)) * np.exp(m_rl.predict(Xva_df.values))
            p_qr = np.clip(QuantileRegressor(quantile=0.5, alpha=0.015, solver="highs").fit(Ztr, ytr).predict(Zva), 5.0, 2000.0)
            m_ql = QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr, ly)
            p_ql = weighted_median_scale(ytr, np.exp(m_ql.predict(Ztr))) * np.exp(m_ql.predict(Zva))
            p_hub = np.clip(HuberRegressor(alpha=30.0, epsilon=1.15, max_iter=500).fit(Ztr, ytr).predict(Zva), 5.0, 2000.0)
            p_hgb = np.mean([
                np.clip(HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=300, learning_rate=0.03,
                    max_leaf_nodes=12, min_samples_leaf=20, l2_regularization=4.0, random_state=s_seed * 10 + s
                ).fit(Xtr_df, ytr).predict(Xva_df), 5.0, 2000.0)
                for s in (0, 1, 2)
            ], axis=0)
            return 0.35 * p_qr + 0.30 * p_ql + 0.15 * p_rl + 0.10 * p_hub + 0.10 * p_hgb

        # Inner 5-fold OOF mass for n5_pool + full fit for n5_test
        M5_oof = np.zeros(len(n5_pool), dtype=np.float64)
        for fi_m, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=21 + seed).split(n5_pool)):
            M5_oof[iva] = fit_pred_n5_mass(Xm5_tr.iloc[itr], ym5[itr], Xm5_tr.iloc[iva], s_seed=fi_m)
        M5_te_hat = fit_pred_n5_mass(Xm5_tr, ym5, Xm5_te, s_seed=99)

        # --- Stage 2: Calibrated Per-Item Meta-Fuser (inner 5-fold OOF for pool + full fit for test!) ---
        def item_stats(Y_sub, C_sub):
            n_s = len(Y_sub)
            freq = (Y_sub.sum(0) + 1.0) / (n_s + 2.0)
            m_any = (C_sub >= 1).astype(np.float64)
            tp = (m_any * Y_sub).sum(0)
            return np.log(freq), (tp + 3.0 * 0.6) / (m_any.sum(0) + 3.0), (tp + 3.0 * 0.3) / (Y_sub.sum(0) + 3.0)

        def build_fuser_X(P_d, P_bl, P_cl, P_cr, Mp, Gp, C, N, lf, gp, gr, M_hat):
            sum_p = np.broadcast_to(P_bl.sum(1, keepdims=True), (N, K5))
            max_p = np.broadcast_to(P_bl.max(1, keepdims=True), (N, K5))
            n_gem = np.broadcast_to((C >= 1).sum(1, keepdims=True).astype(np.float32), (N, K5))
            l_mass = np.broadcast_to(np.log1p(np.maximum(M_hat, 1.0))[:, None], (N, K5))
            ranks = np.argsort(np.argsort(-P_bl, axis=1), axis=1).astype(np.float32)
            g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
            sh_gem = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
            lf_b, gp_b, gr_b = np.broadcast_to(lf[None, :], (N, K5)), np.broadcast_to(gp[None, :], (N, K5)), np.broadcast_to(gr[None, :], (N, K5))
            vis_stack = np.stack([P_d["ingr_g06"], P_d["ingr_g10"], P_d["bal_g10"],
                                  P_d["poly2"], P_d["q_g07"], P_d["d_g10"], P_d["s_g10"], P_d["c_g10"], P_d["lin_4b"]], axis=0)
            lp = np.log(np.clip(P_bl, 1e-3, 1 - 1e-3) / (1 - np.clip(P_bl, 1e-3, 1 - 1e-3)))
            return np.column_stack([
                P_d["ingr_g06"].ravel(), P_d["ingr_g10"].ravel(), P_d["bal_g10"].ravel(),
                P_d["mass_g12"].ravel(), P_d["poly2"].ravel(), P_d["q_g07"].ravel(),
                P_d["d_g10"].ravel(), P_d["s_g10"].ravel(), P_d["c_g10"].ravel(),
                P_d["lin_4b"].ravel(), P_d["knn"].ravel(),
                P_bl.ravel(), lp.ravel(), P_cl.ravel(), P_cr.ravel(), vis_stack.std(0).ravel(),
                Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                C.ravel(), (C == 0).ravel().astype(np.float32),
                np.log1p(g_max).ravel(), sh_gem.ravel(),
                (lp * C).ravel(), (P_bl * (C == 0)).ravel(), (P_bl * gr_b).ravel(), ((C >= 1) * gp_b).ravel(),
                lf_b.ravel(), gp_b.ravel(), gr_b.ravel(),
                sum_p.ravel(), max_p.ravel(), n_gem.ravel(), l_mass.ravel(), ranks.ravel(),
            ]).astype(np.float32)

        kf5 = KFold(5, shuffle=True, random_state=50 + seed)
        chunks = []
        for itr, iva in kf5.split(n5_pool):
            lf_i, gp_i, gr_i = item_stats(Y_5[itr], C_5_tr[itr])
            Xf_sub = build_fuser_X({k: v[iva] for k, v in s1_P_tr.items()}, P1_tr_bl[iva], P_cl_tr[iva], P_cr_tr[iva],
                                   {p: Mp_5_tr[p][iva] for p in PROMPTS}, {p: Gp_5_tr[p][iva] for p in PROMPTS},
                                   C_5_tr[iva], len(iva), lf_i, gp_i, gr_i, M5_oof[iva])
            chunks.append((iva, Xf_sub))

        Xf_tr_all = np.vstack([c[1] for c in chunks])
        yf_tr_all = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
        lf_f, gp_f, gr_f = item_stats(Y_5, C_5_tr)
        Xf_te_all = build_fuser_X(s1_P_te, P1_te_bl, P_cl_te, P_cr_te, Mp_5_te, Gp_5_te, C_5_te,
                                  len(n5_test), lf_f, gp_f, gr_f, M5_te_hat)

        # Full fit for test
        sc_f = StandardScaler().fit(Xf_tr_all)
        p_lr_te = LogisticRegression(C=0.4, max_iter=300).fit(sc_f.transform(Xf_tr_all), yf_tr_all).predict_proba(sc_f.transform(Xf_te_all))[:, 1].reshape(len(n5_test), K5)
        p_hgb_te = np.mean([
            HistGradientBoostingClassifier(
                max_iter=320, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 100 + lv
            ).fit(Xf_tr_all, yf_tr_all).predict_proba(Xf_te_all)[:, 1].reshape(len(n5_test), K5)
            for lv in (23, 35, 47)
        ], axis=0)
        P5_te_fused = 0.35 * p_lr_te + 0.65 * p_hgb_te

        # Inner OOF fused probs for n5_pool (for clean Task 1 -> Task 2 feedback!)
        P5_pool_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
        for ci, (iva, Xf_sub) in enumerate(chunks):
            X_ot = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
            y_ot = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
            sc_i = StandardScaler().fit(X_ot)
            pl_i = LogisticRegression(C=0.4, max_iter=250).fit(sc_i.transform(X_ot), y_ot).predict_proba(sc_i.transform(Xf_sub))[:, 1].reshape(len(iva), K5)
            ph_i = HistGradientBoostingClassifier(
                max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 20 + ci
            ).fit(X_ot, y_ot).predict_proba(Xf_sub)[:, 1].reshape(len(iva), K5)
            P5_pool_oof[iva] = 0.35 * pl_i + 0.65 * ph_i

        # Blend conditional grams + kNN + Gemini per-item grams
        def blend_n5_grams(cond_G, knn_G, Gp, C):
            g_sum = Gp["gepa"] + Gp["workshop_base"] + Gp["v1"]
            g_mean = np.where(C > 0, g_sum / np.maximum(C, 1.0), 0.0)
            base_g = np.exp(0.65 * np.log(np.maximum(cond_G, 0.5)) + 0.35 * np.log(np.maximum(knn_G, 0.5)))
            return np.where(C > 0, np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(g_mean, 0.5))), base_g)

        G5_pool_bl = blend_n5_grams(cond_G_tr, knn_G_tr, Gp_5_tr, C_5_tr)
        G5_te_bl = blend_n5_grams(cond_G_te, knn_G_te, Gp_5_te, C_5_te)

        # Decode n5k meals + compute soft probabilistic expected protein!
        def decode_n5_set(ids, global_idxs, P_mat, G_mat, M_arr, out_ing, out_mass, out_sp, out_shp):
            for i, (m, gi) in enumerate(zip(ids, global_idxs)):
                p_vec, g_vec, tot = P_mat[i], G_mat[i], max(float(M_arr[i]), 1.0)
                keep = optimal_joint_f1_subset(p_vec, grps_5, group_weight=0.4, min_items=1, temp_bias=0.05)
                g = np.maximum(g_vec[keep], 0.5)
                g = g * (tot / g.sum())
                out_ing[m] = {t_n5.vocab[k]: round(float(x), 1) for k, x in zip(keep, g)}
                out_mass[gi] = tot
                # Soft probabilistic expected protein (NO threshold discontinuity!)
                eg = p_vec * np.maximum(g_vec, 0.5)
                eg_sum = max(float(eg.sum()), 1e-6)
                eg_scaled = eg * (tot / eg_sum)
                out_sp[gi] = float((eg_scaled * ppg_5).sum())
                out_shp[gi] = float((eg_scaled * ppg_5 * is_hp_5).sum())

        decode_n5_set(n5_pool, n5_pool_idx, P5_pool_oof, G5_pool_bl, M5_oof, ing_pool, mass_pool, soft_prot_pool, soft_hp_pool)
        decode_n5_set(n5_test, n5_test_idx, P5_te_fused, G5_te_bl, M5_te_hat, ing_test, mass_test, soft_prot_test, soft_hp_test)

    # =====================================================================
    # PART 2: TASK 1 — january (everyday meals)
    # =====================================================================
    if ja_pool and ja_test:
        y_m_all = np.log1p(b.meals.loc[pool, "total_mass_g"].values.astype(np.float64))
        y_m_raw_all = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
        y_m_jan = np.log1p(b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64))

        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        vm_j_tr, vm_j_te = {}, {}
        # 4-backbone MKL all-meals probes -> extract january slices
        lo_i, pr_i = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, W_INGR, 0.8, sub_va=ja_test_idx),
                                    np.column_stack([y_m_all, Y_vis_all]))
        vm_j_tr["mkl_ingr"], vm_j_te["mkl_ingr"] = np.expm1(lo_i[ja_pool_idx, 0]), np.expm1(pr_i[:, 0])
        vis_P_rbf_tr, vis_P_rbf_te = np.clip(lo_i[ja_pool_idx, 1:], 0, 1), np.clip(pr_i[:, 1:], 0, 1)

        lo_m, pr_m = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, W_MASS, 1.2, sub_va=ja_test_idx),
                                    np.column_stack([y_m_all, np.sqrt(y_m_raw_all)]))
        vm_j_tr["mkl_mass_l"], vm_j_te["mkl_mass_l"] = np.expm1(lo_m[ja_pool_idx, 0]), np.expm1(pr_m[:, 0])
        vm_j_tr["mkl_mass_s"], vm_j_te["mkl_mass_s"] = np.maximum(lo_m[ja_pool_idx, 1], 0) ** 2, np.maximum(pr_m[:, 1], 0) ** 2

        lo_b, pr_b = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 0.8, sub_va=ja_test_idx), y_m_all, per_target=False)
        vm_j_tr["mkl_bal"], vm_j_te["mkl_bal"] = np.expm1(lo_b[ja_pool_idx]), np.expm1(pr_b)

        for bn, Wb, gm in [("q", W_Q, 0.8), ("d", W_D, 1.0), ("s", W_S, 1.0), ("c", W_C, 1.0)]:
            lo_x, pr_x = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, Wb, gm, sub_va=ja_test_idx), y_m_all, per_target=False)
            vm_j_tr["mkl_" + bn], vm_j_te["mkl_" + bn] = np.expm1(lo_x[ja_pool_idx]), np.expm1(pr_x)

        # January-only 4-backbone MKL mass
        lo_j, pr_j = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 1.0, sub_tr=ja_pool_idx, sub_va=ja_test_idx),
                                    y_m_jan, per_target=False)
        vm_j_tr["jan_mkl"], vm_j_te["jan_mkl"] = np.expm1(lo_j), np.expm1(pr_j)

        # Linear presence probe
        lin_bks = ("q_mid", "q_late", "d_late", "s_sem", "c_s4")
        X_all_lin_tr = np.hstack([blk_tr[bk] for bk in lin_bks])
        X_ja_lin_te = np.hstack([blk_te[bk][ja_test_idx] for bk in lin_bks])
        m_lin_j = EigenRidge(alphas=(100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(
            X_all_lin_tr, np.column_stack([y_m_all, Y_vis_all]))
        vm_j_tr["lin_all"] = np.expm1(m_lin_j.loo_pred_[ja_pool_idx, 0])
        vis_P_lin_tr = np.clip(m_lin_j.loo_pred_[ja_pool_idx, 1:], 0, 1)
        out_lj = m_lin_j.predict(X_ja_lin_te)
        vm_j_te["lin_all"] = np.expm1(out_lj[:, 0])
        vis_P_lin_te = np.clip(out_lj[:, 1:], 0, 1)

        # Cluster prompts & compute ground truth TP for ja_pool
        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(set(ja_pool))].component)
        meal_clusters, meal_tp = {}, {}
        for m in ja_pool:
            cls, _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls
            true_names = [n for n, _ in sc.truth[m] if n]
            pairs = matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))
            mp = {pn for _, pn in pairs}
            meal_tp[m] = [1 if (c["norm"] in mp or any(nn in mp for nn in c["norms"])) else 0 for c in cls]
        for m in ja_test:
            cls, _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls

        # Inner 5-fold leak-free target encoding & OOF candidate probs for ja_pool
        X_c_parts, y_c_parts, meta_tr_all, fold_of_row = [], [], [], []
        kf_j = KFold(5, shuffle=True, random_state=100 + seed)
        for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
            in_tr_j = [ja_pool[j] for j in itr]
            in_va_j = [ja_pool[j] for j in iva]
            st_in = compute_jan_stats(in_tr_j, meal_clusters, meal_tp, b.components, n5_pool + in_tr_j)
            Xf, yf, mf = featurize_jan_cands(in_va_j, meal_clusters, meal_tp, vis_P_lin_tr[iva], vis_P_rbf_tr[iva],
                                             vis_vocab_norm, st_in, gem)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf)
            fold_of_row.extend([fi_j] * len(Xf))
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)
        fold_of_row = np.array(fold_of_row)

        st_full = compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
        X_c_te, _, meta_te = featurize_jan_cands(ja_test, meal_clusters, None, vis_P_lin_te, vis_P_rbf_te,
                                                 vis_vocab_norm, st_full, gem)

        def fit_pred_jan_clf(Xtr_df, ytr, Xva_df, s_seed=0):
            sc_c = StandardScaler().fit(Xtr_df)
            Ztr, Zva = sc_c.transform(Xtr_df), sc_c.transform(Xva_df)
            p_lr = LogisticRegression(C=0.2, max_iter=500).fit(Ztr, ytr).predict_proba(Zva)[:, 1]
            p_hgb = np.mean([
                HistGradientBoostingClassifier(
                    max_iter=220, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25,
                    l2_regularization=5.0, max_features=0.7, random_state=s_seed * 10 + s
                ).fit(Xtr_df, ytr).predict_proba(Xva_df)[:, 1]
                for s in (0, 1, 2, 3)
            ], axis=0)
            p_mlp = np.mean([
                MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1.5, max_iter=300,
                              early_stopping=True, random_state=s_seed * 10 + s).fit(Ztr, ytr).predict_proba(Zva)[:, 1]
                for s in (0, 1)
            ], axis=0)
            return 0.40 * p_lr + 0.45 * p_hgb + 0.15 * p_mlp

        p_ja_tr_oof = np.zeros(len(X_c_tr), dtype=np.float64)
        for fi_j in range(5):
            m_va = fold_of_row == fi_j
            m_tr = ~m_va
            p_ja_tr_oof[m_va] = fit_pred_jan_clf(X_c_tr.iloc[m_tr], y_c_tr[m_tr], X_c_tr.iloc[m_va], s_seed=fi_j)
        p_ja_te = fit_pred_jan_clf(X_c_tr, y_c_tr, X_c_te, s_seed=99)

        # Probability-weighted expected raw mass & item count per meal
        exp_raw_m, exp_n_it = {}, {}
        for mlist, parr in [(meta_tr_all, p_ja_tr_oof), (meta_te, p_ja_te)]:
            am, an = collections.defaultdict(float), collections.defaultdict(float)
            for (m, _, c), pr in zip(mlist, parr):
                am[m] += pr * float(np.mean(list(c["g"].values())))
                an[m] += pr
            exp_raw_m.update(am); exp_n_it.update(an)

        # Total mass ensemble for january (inner OOF for ja_pool + full fit for ja_test)
        def build_mj_X(ids, vis_m):
            rows = []
            for idx_m, m in enumerate(ids):
                ms, ns = {}, {}
                bev_g = kcal_m = 0.0
                for p in PROMPTS:
                    gd = gem[p].get(m, ({}, None))[0]
                    ms[p] = float(sum(gd.values())); ns[p] = float(len(gd))
                    for k, v in gd.items():
                        if mapper(k) in DRINK_GROUPS:
                            bev_g += v / 3.0
                        kcal_m += v * usda_nutrients_per_gram(k)[0] / 3.0
                vals = [max(ms[p], 1.0) for p in PROMPTS]
                lvals = [np.log(v) for v in vals]
                er = max(exp_raw_m.get(m, vals[0]), 1.0)
                r = {
                    "l_gepa": lvals[0], "l_wb": lvals[1], "l_v1": lvals[2],
                    "l_mean": float(np.mean(lvals)), "l_med": float(np.median(lvals)),
                    "l_min": float(np.min(lvals)), "l_max": float(np.max(lvals)), "l_std": float(np.std(lvals)),
                    "m_gepa": ms["gepa"], "m_wb": ms["workshop_base"], "m_v1": ms["v1"],
                    "m_med": float(np.median([ms[p] for p in PROMPTS])),
                    "exp_raw_m": er, "lexp_raw_m": np.log(er), "exp_n": float(exp_n_it.get(m, 3.0)),
                    "n_gepa": ns["gepa"], "n_wb": ns["workshop_base"], "n_v1": ns["v1"],
                    "bev_g": bev_g, "has_bev": float(bev_g > 20.0),
                    "kcal": kcal_m, "lkcal": np.log1p(kcal_m),
                    "kcal_dens": kcal_m / max(float(np.median(vals)), 10.0),
                }
                for k, arr in vis_m.items():
                    v = max(float(arr[idx_m]), 1.0)
                    r["v_" + k] = v; r["lv_" + k] = np.log(v)
                rows.append(r)
            return pd.DataFrame(rows)

        Xmj_tr = build_mj_X(ja_pool, vm_j_tr)
        Xmj_te = build_mj_X(ja_test, vm_j_te)
        ymj = b.meals.loc[ja_pool, "total_mass_g"].values.astype(np.float64)

        def fit_pred_jan_mass(Xtr_df, ytr, Xva_df, s_seed=0):
            ly = np.log(np.maximum(ytr, 1.0))
            sc_m = StandardScaler().fit(Xtr_df)
            Ztr, Zva = sc_m.transform(Xtr_df), sc_m.transform(Xva_df)
            m_rl = EigenRidge(alphas=(3.0, 10.0, 30.0, 100.0, 300.0), norm="zscore").fit(Xtr_df.values, ly)
            p_rl = weighted_median_scale(ytr, np.exp(m_rl.loo_pred_)) * np.exp(m_rl.predict(Xva_df.values))
            m_ql = QuantileRegressor(quantile=0.5, alpha=0.05, solver="highs").fit(Ztr, ly)
            p_ql = weighted_median_scale(ytr, np.exp(m_ql.predict(Ztr))) * np.exp(m_ql.predict(Zva))
            p_qr = np.clip(QuantileRegressor(quantile=0.5, alpha=0.03, solver="highs").fit(Ztr, ytr).predict(Zva), 15.0, 2500.0)
            p_hgb = np.mean([
                np.clip(HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=200, learning_rate=0.03,
                    max_leaf_nodes=8, min_samples_leaf=15, l2_regularization=4.0, random_state=s_seed * 10 + s
                ).fit(Xtr_df, ytr).predict(Xva_df), 15.0, 2500.0)
                for s in (0, 1, 2)
            ], axis=0)
            v_tr = np.exp(0.35 * Xtr_df["lv_mkl_mass_l"] + 0.35 * Xtr_df["lv_mkl_bal"] + 0.30 * Xtr_df["lv_mkl_ingr"])
            v_va = np.exp(0.35 * Xva_df["lv_mkl_mass_l"] + 0.35 * Xva_df["lv_mkl_bal"] + 0.30 * Xva_df["lv_mkl_ingr"])
            g_tr = np.exp(0.25 * Xtr_df["l_gepa"] + 0.35 * Xtr_df["l_wb"] + 0.40 * Xtr_df["l_v1"])
            g_va = np.exp(0.25 * Xva_df["l_gepa"] + 0.35 * Xva_df["l_wb"] + 0.40 * Xva_df["l_v1"])
            s_g = weighted_median_scale(ytr, np.sqrt(g_tr * v_tr))
            p_geom = s_g * np.sqrt(g_va * v_va)
            return 0.25 * p_rl + 0.20 * p_ql + 0.20 * p_qr + 0.10 * p_hgb + 0.25 * p_geom

        Mj_oof = np.zeros(len(ja_pool), dtype=np.float64)
        for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
            Mj_oof[iva] = fit_pred_jan_mass(Xmj_tr.iloc[itr], ymj[itr], Xmj_tr.iloc[iva], s_seed=fi_j)
        Mj_te_hat = fit_pred_jan_mass(Xmj_tr, ymj, Xmj_te, s_seed=99)

        # Decode january meals + compute soft probabilistic expected protein!
        def decode_jan_set(ids, global_idxs, mlist, parr, M_arr, out_ing, out_mass, out_sp, out_shp):
            by_m = collections.defaultdict(list)
            for (m, _, c), pr in zip(mlist, parr):
                by_m[m].append((c, float(pr)))
            for i, (m, gi) in enumerate(zip(ids, global_idxs)):
                tot = max(float(M_arr[i]), 1.0)
                out_mass[gi] = tot
                lst = by_m.get(m, [])
                if not lst:
                    out_ing[m] = {}
                    continue
                items = [x[0] for x in lst]
                probs = np.array([x[1] for x in lst])
                groups = [c["group"] for c in items]
                keep = optimal_joint_f1_subset(probs, groups, group_weight=1.2, min_items=1, temp_bias=0.55)
                # Geometric mean of per-prompt shares
                all_sh = []
                for c in items:
                    lsh = [np.log(max(v, 1e-4)) for v in c["share"].values()]
                    all_sh.append(float(np.exp(np.mean(lsh))))
                all_sh = np.array(all_sh)
                sel_sh = all_sh[keep]
                s = max(float(sel_sh.sum()), 1e-6)
                out_ing[m] = {items[k]["name"]: round(float(sh * tot / s), 1) for k, sh in zip(keep, sel_sh)}
                # Soft expected protein
                eg = probs * all_sh
                eg = eg * (tot / max(float(eg.sum()), 1e-6))
                ppg_c = np.array([table.per_gram(c["name"], src="january") for c in items])
                hp_c = np.array([1.0 if c["group"] in HIGH_PROT_GROUPS else 0.0 for c in items])
                out_sp[gi] = float((eg * ppg_c).sum())
                out_shp[gi] = float((eg * ppg_c * hp_c).sum())

        decode_jan_set(ja_pool, ja_pool_idx, meta_tr_all, p_ja_tr_oof, Mj_oof, ing_pool, mass_pool, soft_prot_pool, soft_hp_pool)
        decode_jan_set(ja_test, ja_test_idx, meta_te, p_ja_te, Mj_te_hat, ing_test, mass_test, soft_prot_test, soft_hp_test)

    # =====================================================================
    # PART 3: TASK 2 — PROTEIN (4-Backbone Vision + Task 1 Feedback + L1 Ensemble)
    # =====================================================================
    yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
    ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
    yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
    T_p = np.column_stack([
        np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0.0)), yp_pool,
        np.log1p(ym_pool), np.sqrt(np.maximum(ym_pool, 0.0)), yd_pool,
    ])

    vp_tr, vp_te = {}, {}

    def unpack_vp(name, lo, pr):
        vp_tr[name + "_plog"],  vp_te[name + "_plog"]  = np.clip(np.expm1(lo[:, 0]), 0, 300), np.clip(np.expm1(pr[:, 0]), 0, 300)
        vp_tr[name + "_psqrt"], vp_te[name + "_psqrt"] = np.clip(np.maximum(lo[:, 1], 0) ** 2, 0, 300), np.clip(np.maximum(pr[:, 1], 0) ** 2, 0, 300)
        vp_tr[name + "_praw"],  vp_te[name + "_praw"]  = np.clip(lo[:, 2], 0, 300), np.clip(pr[:, 2], 0, 300)
        vp_tr[name + "_mlog"],  vp_te[name + "_mlog"]  = np.clip(np.expm1(lo[:, 3]), 5, 3000), np.clip(np.expm1(pr[:, 3]), 5, 3000)
        vp_tr[name + "_dens"],  vp_te[name + "_dens"]  = np.clip(lo[:, 5], 0, 0.6), np.clip(pr[:, 5], 0, 0.6)
        vp_tr[name + "_dxm"] = vp_tr[name + "_dens"] * mass_pool
        vp_te[name + "_dxm"] = vp_te[name + "_dens"] * mass_test

    K_all_bal_tr, K_all_bal_te = mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 1.0)
    for mname, Ktr, Kte in [
        ("bal_g08",  *mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 0.8)),
        ("bal_g12",  *mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 1.2)),
        ("ingr_g08", *mkl_rbf(D2_all_tr, D2_all_te, W_INGR, 0.8)),
        ("mass_g12", *mkl_rbf(D2_all_tr, D2_all_te, W_MASS, 1.2)),
        ("poly2",    *mkl_poly(Z_all_tr, Z_all_te, W_BAL, 2)),
        ("q_g08",    *mkl_rbf(D2_all_tr, D2_all_te, W_Q, 0.8)),
        ("d_g10",    *mkl_rbf(D2_all_tr, D2_all_te, W_D, 1.0)),
        ("s_g10",    *mkl_rbf(D2_all_tr, D2_all_te, W_S, 1.0)),
        ("c_g10",    *mkl_rbf(D2_all_tr, D2_all_te, W_C, 1.0)),
    ]:
        lo, pr = solve_kr_loocv(Ktr, Kte, T_p)
        unpack_vp(mname, lo, pr)

    lin_bks = ("q_mid", "q_late", "d_late", "s_sem", "c_s4")
    Xp_lin_tr = np.hstack([blk_tr[bk] for bk in lin_bks])
    Xp_lin_te = np.hstack([blk_te[bk] for bk in lin_bks])
    m_pl = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(Xp_lin_tr, T_p)
    unpack_vp("lin_4b", m_pl.loo_pred_, m_pl.predict(Xp_lin_te))
    m_pl2 = EigenRidge(alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0), per_target=True, norm="zscore_l2").fit(Xp_lin_tr, T_p)
    unpack_vp("l2_4b", m_pl2.loo_pred_, m_pl2.predict(Xp_lin_te))

    # Source-specific 4-backbone MKL protein models
    for kname in ("src_mkl_plog", "src_mkl_psqrt", "src_mkl_dxm", "src_l2_plog"):
        vp_tr[kname] = np.zeros(len(pool))
        vp_te[kname] = np.zeros(len(test))
    for sub_tr, sub_te in [(n5_pool_idx, n5_test_idx), (ja_pool_idx, ja_test_idx)]:
        if not sub_tr or not sub_te:
            continue
        lo_s, pr_s = solve_kr_loocv(*mkl_rbf(D2_all_tr, D2_all_te, W_BAL, 1.0, sub_tr=sub_tr, sub_va=sub_te), T_p[sub_tr])
        vp_tr["src_mkl_plog"][sub_tr]  = np.clip(np.expm1(lo_s[:, 0]), 0, 300)
        vp_te["src_mkl_plog"][sub_te]  = np.clip(np.expm1(pr_s[:, 0]), 0, 300)
        vp_tr["src_mkl_psqrt"][sub_tr] = np.clip(np.maximum(lo_s[:, 1], 0) ** 2, 0, 300)
        vp_te["src_mkl_psqrt"][sub_te] = np.clip(np.maximum(pr_s[:, 1], 0) ** 2, 0, 300)
        vp_tr["src_mkl_dxm"][sub_tr]   = np.clip(lo_s[:, 5], 0, 0.6) * mass_pool[sub_tr]
        vp_te["src_mkl_dxm"][sub_te]   = np.clip(pr_s[:, 5], 0, 0.6) * mass_test[sub_te]
        m_sl2 = EigenRidge(alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0), norm="zscore_l2").fit(Xp_lin_tr[sub_tr], T_p[sub_tr, 0])
        vp_tr["src_l2_plog"][sub_tr] = np.clip(np.expm1(m_sl2.loo_pred_), 0, 300)
        vp_te["src_l2_plog"][sub_te] = np.clip(np.expm1(m_sl2.predict(Xp_lin_te[sub_te])), 0, 300)

    # Cosine kNN protein & density on 4-backbone balanced MKL
    def knn_p(sim, excl=False, k=15, temp=12.0):
        if excl:
            sim = sim.copy(); np.fill_diagonal(sim, -1e9)
        nn_i = np.argsort(-sim, axis=1)[:, :k]
        s = np.take_along_axis(sim, nn_i, 1)
        w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
        w = w / w.sum(axis=1, keepdims=True)
        return (yp_pool[nn_i] * w).sum(1), np.expm1((np.log1p(yp_pool)[nn_i] * w).sum(1)), (yd_pool[nn_i] * w).sum(1)

    kp1, kp2, kd1 = knn_p(K_all_bal_tr, excl=True)
    kp1t, kp2t, kd1t = knn_p(K_all_bal_te, excl=False)
    vp_tr["knn_plin"], vp_te["knn_plin"] = kp1, kp1t
    vp_tr["knn_plog"], vp_te["knn_plog"] = kp2, kp2t
    vp_tr["knn_dxm"],  vp_te["knn_dxm"]  = kd1 * mass_pool, kd1t * mass_test

    def build_prot_X(ids, vdict, ing_d, m_arr, sp_arr, shp_arr):
        rows = []
        for i, m in enumerate(ids):
            src = source_of(m)
            is_jan = float(src == "january")
            m_hat = max(float(m_arr[i]), 5.0)
            t1_ing = ing_d.get(m, {})
            t1_lk_src = float(table.total(t1_ing, src=src))
            t1_lk_gbl = float(table.total(t1_ing, src=None))
            t1_hp = sum(g * table.per_gram(n, src=src) for n, g in t1_ing.items() if mapper(n) in HIGH_PROT_GROUPS)

            r = {
                "january": is_jan,
                "t1_mass": m_hat,
                "t1_lmass": np.log(m_hat),
                "t1_lk_src": t1_lk_src,
                "t1_lk_gbl": t1_lk_gbl,
                "t1_hp_prot": float(t1_hp),
                "t1_soft_prot": float(sp_arr[i]),
                "t1_soft_hp": float(shp_arr[i]),
                "t1_n_items": float(len(t1_ing)),
                "t1_dens": t1_lk_src / m_hat,
                "t1_soft_dens": float(sp_arr[i]) / m_hat,
            }
            for vk, varr in vdict.items():
                r["v_" + vk] = float(varr[i])

            vp_list = [vdict[k][i] for k in ("bal_g08_psqrt", "bal_g12_psqrt", "ingr_g08_psqrt",
                                             "poly2_psqrt", "lin_4b_psqrt", "l2_4b_psqrt", "src_mkl_psqrt")]
            r["v_p_mean"] = float(np.mean(vp_list))
            r["v_p_med"]  = float(np.median(vp_list))
            r["v_p_std"]  = float(np.std(vp_list))

            dirs, lks_src, lks_resc, masses = [], [], [], []
            kcals, carbs, fibers = [], [], []
            meat_g = dairy_g = carb_g_sum = veg_g = hp_prot = 0.0
            for p in PROMPTS:
                gd, d = gem[p].get(m, ({}, None))
                mp = float(sum(gd.values()))
                lk_s = float(table.total(gd, src=src))
                dv = float(d) if d is not None else lk_s
                sc_v = np.clip(m_hat / max(mp, 10.0), 0.25, 4.0) if mp > 5 else 1.0
                lk_r = lk_s * sc_v
                r[p + "_dir"] = dv; r[p + "_lk_src"] = lk_s; r[p + "_lk_resc"] = lk_r
                r[p + "_mass"] = mp; r[p + "_n"] = float(len(gd))
                r[p + "_dir_dens"] = dv / max(mp, 10.0)
                r[p + "_lk_dens"] = lk_s / max(mp, 10.0)
                r[p + "_dir_over_lk"] = (dv + 1.0) / (lk_s + 1.0)
                dirs.append(dv); lks_src.append(lk_s); lks_resc.append(lk_r); masses.append(mp)
                kc = cb = fb = 0.0
                for nm, gr in gd.items():
                    ek, ec, _, ef = usda_nutrients_per_gram(nm)
                    kc += gr * ek; cb += gr * ec; fb += gr * ef
                    grp = mapper(nm)
                    if grp in MEAT_FISH_GROUPS: meat_g += gr / 3.0
                    elif grp in DAIRY_EGG_GROUPS: dairy_g += gr / 3.0
                    elif grp in CARB_GROUPS: carb_g_sum += gr / 3.0
                    elif grp in VEG_FRUIT_GROUPS: veg_g += gr / 3.0
                    if grp in HIGH_PROT_GROUPS:
                        hp_prot += (gr * table.per_gram(nm, src=src)) / 3.0
                kcals.append(kc); carbs.append(cb); fibers.append(fb)

            mg_med = max(float(np.median(masses)), 10.0)
            sc_med = np.clip(m_hat / mg_med, 0.25, 4.0)
            r["dir_mean"] = float(np.mean(dirs)); r["dir_med"] = float(np.median(dirs))
            r["dir_min"] = float(np.min(dirs));   r["dir_max"] = float(np.max(dirs)); r["dir_std"] = float(np.std(dirs))
            r["lk_src_mean"] = float(np.mean(lks_src)); r["lk_src_med"] = float(np.median(lks_src)); r["lk_src_std"] = float(np.std(lks_src))
            r["lk_resc_mean"] = float(np.mean(lks_resc)); r["lk_resc_med"] = float(np.median(lks_resc))
            r["dir_resc_mean"] = r["dir_mean"] * sc_med
            r["mass_gem_med"] = mg_med; r["mass_ratio"] = m_hat / mg_med
            r["kcal_mean"] = float(np.mean(kcals)); r["carb_mean"] = float(np.mean(carbs)); r["fiber_mean"] = float(np.mean(fibers))
            r["meat_g"] = meat_g; r["dairy_g"] = dairy_g; r["carb_g_sum"] = carb_g_sum; r["veg_g"] = veg_g
            r["hp_prot"] = hp_prot; r["hp_prot_resc"] = hp_prot * sc_med
            # Source interactions
            r["jan_x_dir"] = is_jan * r["dir_med"]
            r["jan_x_lk"]  = is_jan * r["lk_src_med"]
            r["jan_x_vp"]  = is_jan * r["v_p_med"]
            r["jan_x_t1"]  = is_jan * t1_lk_src
            r["jan_x_sp"]  = is_jan * float(sp_arr[i])
            rows.append(r)
        return pd.DataFrame(rows)

    Fp = build_prot_X(pool, vp_tr, ing_pool, mass_pool, soft_prot_pool, soft_hp_pool)
    Ft = build_prot_X(test, vp_te, ing_test, mass_test, soft_prot_test, soft_hp_test)
    Xtr_t, Xte_t = Fp.values.astype(np.float64), Ft.values.astype(np.float64)
    is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
    is_n5_te = np.array([source_of(m) == "n5k" for m in test])

    # Diverse L1/MAE protein base stackers with inner 5-fold OOF for optimal per-source L1 weights!
    MODEL_NAMES = ["hgb_j", "hgb_s", "q50_s", "kr_j", "kr_s", "mlp_l1", "hub_s"]

    def fit_pred_prot_models(Xtr, ytr, n5_tr_mask, Xva, n5_va_mask, s_seed=0, fast_oof=False):
        out = {}
        n_bag = 2 if fast_oof else 4
        # 1) HGB joint
        out["hgb_j"] = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=420, learning_rate=0.03,
                max_leaf_nodes=lv, min_samples_leaf=22, l2_regularization=3.0,
                max_features=0.75, random_state=s_seed * 100 + b_i * 20 + lv
            ).fit(Xtr, ytr).predict(Xva), 0, None)
            for b_i in range(n_bag) for lv in (10, 18)
        ], axis=0)

        # 2) HGB source-specific
        p_hs = np.zeros(len(Xva))
        p_qs = np.zeros(len(Xva))
        p_ks = np.zeros(len(Xva))
        p_ubs = np.zeros(len(Xva))
        for mask_tr, mask_va, lv, msl, qa in [
            (n5_tr_mask, n5_va_mask, 12, 20, 0.02),
            (~n5_tr_mask, ~n5_va_mask, 8, 15, 0.04),
        ]:
            if not mask_va.any() or not mask_tr.any():
                continue
            p_hs[mask_va] = np.mean([
                np.clip(HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=380, learning_rate=0.03,
                    max_leaf_nodes=lv, min_samples_leaf=msl, l2_regularization=4.0,
                    max_features=0.75, random_state=s_seed * 50 + s
                ).fit(Xtr[mask_tr], ytr[mask_tr]).predict(Xva[mask_va]), 0, None)
                for s in range(n_bag)
            ], axis=0)
            scs = StandardScaler().fit(Xtr[mask_tr])
            Zt_s = np.clip(scs.transform(Xtr[mask_tr]), -8, 8)
            Zv_s = np.clip(scs.transform(Xva[mask_va]), -8, 8)
            p_qs[mask_va] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(Zt_s, ytr[mask_tr]).predict(Zv_s), 0, None)
            p_ubs[mask_va] = np.clip(HuberRegressor(alpha=40.0, epsilon=1.15, max_iter=500).fit(Zt_s, ytr[mask_tr]).predict(Zv_s), 0, None)
            mk_s = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
                Xtr[mask_tr], np.column_stack([np.sqrt(np.maximum(ytr[mask_tr], 0)), ytr[mask_tr]]))
            pr_ks = mk_s.predict(Xva[mask_va])
            p_ks[mask_va] = np.clip(0.5 * (np.maximum(pr_ks[:, 0], 0) ** 2) + 0.5 * pr_ks[:, 1], 0, None)

        out["hgb_s"] = p_hs
        out["q50_s"] = p_qs
        out["kr_s"]  = p_ks
        out["hub_s"] = p_ubs

        # 3) Joint Tabular RBF Kernel Ridge
        mk_j = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
            Xtr, np.column_stack([np.sqrt(np.maximum(ytr, 0)), ytr]))
        pr_kj = mk_j.predict(Xva)
        out["kr_j"] = np.clip(0.5 * (np.maximum(pr_kj[:, 0], 0) ** 2) + 0.5 * pr_kj[:, 1], 0, None)

        # 4) PyTorch Exact L1 MLP
        seeds_m = (s_seed * 3, s_seed * 3 + 1) if fast_oof else (s_seed * 5, s_seed * 5 + 1, s_seed * 5 + 2, s_seed * 5 + 3)
        out["mlp_l1"] = fit_predict_l1_mlp(Xtr, ytr, Xva, seeds=seeds_m)
        return out

    # Inner 5-fold OOF to learn exact L1 simplex blend weights per source!
    oof_p_mat = np.zeros((len(pool), len(MODEL_NAMES)), dtype=np.float64)
    for fi_p, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=77 + seed).split(pool)):
        sub_out = fit_pred_prot_models(Xtr_t[itr], yp_pool[itr], is_n5_tr[itr], Xtr_t[iva], is_n5_tr[iva],
                                       s_seed=fi_p, fast_oof=True)
        for j, mn in enumerate(MODEL_NAMES):
            oof_p_mat[iva, j] = sub_out[mn]

    def opt_simplex_l1(M_sub, y_sub):
        res = minimize(
            lambda w: np.abs(M_sub @ w - y_sub).mean() + 0.02 * np.sum((w - 1.0 / len(w)) ** 2),
            np.ones(M_sub.shape[1]) / M_sub.shape[1],
            bounds=[(0.0, 1.0)] * M_sub.shape[1],
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
            method="SLSQP",
        )
        return res.x

    w_n5 = opt_simplex_l1(oof_p_mat[is_n5_tr], yp_pool[is_n5_tr]) if is_n5_tr.any() else np.ones(len(MODEL_NAMES)) / len(MODEL_NAMES)
    w_ja = opt_simplex_l1(oof_p_mat[~is_n5_tr], yp_pool[~is_n5_tr]) if (~is_n5_tr).any() else w_n5

    # Full fit for test
    te_out = fit_pred_prot_models(Xtr_t, yp_pool, is_n5_tr, Xte_t, is_n5_te, s_seed=99, fast_oof=False)
    te_p_mat = np.column_stack([te_out[mn] for mn in MODEL_NAMES])
    prot_hat = np.zeros(len(test), dtype=np.float64)
    for i in range(len(test)):
        prot_hat[i] = float(np.clip(te_p_mat[i] @ (w_n5 if is_n5_te[i] else w_ja), 0.0, None))

    build.last_weights = {"n5k": dict(zip(MODEL_NAMES, np.round(w_n5, 3))),
                          "january": dict(zip(MODEL_NAMES, np.round(w_ja, 3)))}
    return ing_test, dict(zip(test, np.round(prot_hat, 1)))


def run_cv():
    print("=== FULL UNIFIED 4-BACKBONE PIPELINE v2: 5-FOLD STRATIFIED CV ON `fit` (2,340 meals) ===", flush=True)
    res, oof_ing, oof_prot = eval_cv(build, "pipeline_v2_4backbone",
                                     "4-backbone MKL + dual cooc + joint DP + cond grams + T1->T2 protein L1 ens")
    return res


def run_heldout():
    print("=== CLEAN LOCAL TEST EVALUATION: train on `fit` (2,340) -> test ONCE on `heldout` (583) ===", flush=True)
    t0 = time.time()
    pool, test = get_fit_ids(), get_heldout_ids()
    ing, prot = build(pool, test, seed=0)
    elapsed = time.time() - t0
    res = score_predictions(test, ing, prot)
    print_summary("pipeline_v2 HELD-OUT TEST (n=583)", res, elapsed)
    print("  Protein L1 blend weights:", build.last_weights, flush=True)

    d = os.path.join(RUNS, "stack_dev_v2")
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({
        "meal_id": test, "source": [source_of(m) for m in test],
        "ingredients": [json.dumps(ing[m]) for m in test],
        "carb_g": "", "protein_g": [prot[m] for m in test], "hei_fg": "",
    }).to_csv(os.path.join(d, "heldout_predictions.csv"), index=False)
    print("  Saved heldout predictions ->", os.path.join(d, "heldout_predictions.csv"), flush=True)
    return res


def run_final():
    print("=== FINAL SUBMISSION: train on ALL 2,923 training meals -> predict 974 val meals ===", flush=True)
    t0 = time.time()
    b = bench()
    pool, test = list(b.meals.index), validation_ids()
    ing, prot = build(pool, test, seed=0)
    elapsed = time.time() - t0
    print(f"  Finished fit+predict in {elapsed:.1f}s", flush=True)
    print("  Protein L1 blend weights:", build.last_weights, flush=True)

    # Backup previous submission if not yet backed up
    d = os.path.join(RUNS, "stack_final")
    bak = os.path.join(RUNS, "stack_final_v0_backup")
    if os.path.exists(d) and not os.path.exists(bak):
        shutil.copytree(d, bak)
        print("  Backed up previous submission ->", bak, flush=True)

    os.makedirs(d, exist_ok=True)
    tpl = pd.read_csv(os.path.join(b.dir, "validation_template.csv"))
    tpl["ingredients"] = [json.dumps(ing[m]) for m in tpl.meal_id]
    tpl["protein_g"] = [prot[m] for m in tpl.meal_id]
    tpl["carb_g"] = tpl["hei_fg"] = ""
    csv_path = os.path.join(d, "predictions.csv")
    zip_path = os.path.join(d, "submission.zip")
    tpl.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "predictions.csv")
    meta = {
        "pipeline": "pipeline_v2_4backbone",
        "backbones": ["qwen(L05,L11,L17,L23,llm_L00_img)", "dinov2-base(L03,L06,L09,L12)",
                      "siglip-b224(pooler,L09,L12)", "convnext-b224(pooler,S3,S4)"],
        "prompts": list(PROMPTS),
        "protein_weights": build.last_weights,
        "elapsed_s": round(elapsed, 1),
    }
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Distribution sanity check vs training set
    for src in ("n5k", "january"):
        sub_tr = b.meals[b.meals.source == src]
        sub_va = tpl[tpl.source == src]
        va_m = [sum(json.loads(s).values()) for s in sub_va.ingredients]
        va_k = [len(json.loads(s)) for s in sub_va.ingredients]
        va_p = sub_va.protein_g.values
        print(f"  Sanity [{src:7s}]: mass tr={sub_tr.total_mass_g.mean():.1f}g vs val={np.mean(va_m):.1f}g | "
              f"prot tr={sub_tr.protein_g.mean():.1f}g vs val={va_p.mean():.1f}g | "
              f"items val_mean={np.mean(va_k):.2f}", flush=True)
    print("  Wrote", zip_path, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "cv"
    {"cv": run_cv, "heldout": run_heldout, "final": run_final}[mode]()

"""Phase 2 Breakthrough Suite: Systematic 5-Fold CV Testing of Diagnostic-Driven Architectural Upgrades.

Strict CV hygiene: ONLY touches `fit` (2,340 meals). Never touches `heldout` (583).
Builds cumulatively on a dramatically simplified 2-backbone foundation (Qwen + DINOv2, workshop-native!):
  Exp 0: clean_2B_base         - 2 backbones (Q+D), 2 kernels (RBF+Poly2), 1 co-oc, HGB n5k, LR+HGB jan, 2-model mass, 3-model prot
  Exp 1: +mm_dom_kernel        - Add MiniLM Gemini-Text + domain-aware cross-source kernel + shared 25 food-group probs/grams
  Exp 2: +ratio_residual_mass  - Add log-ratio residual mass regression log(M / M_gem_med) to eliminate Q5 heavy-meal shrinkage
  Exp 3: +jan_upgrade          - Add january food-group vis+txt priors, composite-vs-component conflict features, smart canonical naming
  Exp 4: +prot_residual_table  - Upgrade ProteinTable (raw/original_name + tighter src shrink) + protein residual KR + macro/group features
  Exp 5: +n5k_sharpen          - Test multi-scale gamma (0.6, 1.2) + linear ridge + dual co-oc on n5k (still ONLY 2 backbones!)
  Exp 6: backbone_pareto       - Compare final v3 recipe across 1B (Q+T), 2B (Q+D+T), 2B (Q+S+T), 3B (Q+D+S+T)
"""
import collections
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
from common import HERE as SOL_HERE, bench, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini, score_predictions
from fast_utils import (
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
from foodlab import heads as H
from group_mapper import UNMAPPED
from matching import DIFFERENT_FOOD, matched_pairs, same_food

BACKBONE_BLOCKS = {
    "Q": ["q_early", "q_mid", "q_late"],
    "D": ["d_mid", "d_late"],
    "S": ["s_sem", "s_mid"],
    "C": ["c_s3", "c_s4"],
}


def load_minilm(ids):
    z = np.load(os.path.join(SOL_HERE, "cache", "features", "gemini_minilm_all.npz"))
    idx = {str(m): i for i, m in enumerate(z["ids"])}
    sel = [idx[m] for m in ids]
    return {
        "txt_all": np.hstack([z["gepa_txt"][sel], z["wb_txt"][sel], z["v1_txt"][sel]]).astype(np.float32),
        "txt_items": z["items_only"][sel].astype(np.float32),
    }


def load_candidate_minilm(names_set):
    """Encode unique candidate food names once with MiniLM (fast, ~1s for ~1500 names)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    names = sorted(names_set)
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    mdl = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True).eval()
    embs = []
    for i in range(0, len(names), 128):
        enc = tok(names[i:i + 128], padding=True, truncation=True, max_length=32, return_tensors="pt")
        with torch.no_grad():
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            p = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-6), p=2, dim=1)
        embs.append(p.numpy().astype(np.float32))
    E = np.concatenate(embs, axis=0)
    return {n: E[i] for i, n in enumerate(names)}


class UpgradedProteinTable:
    """Preserves raw/original_name cut & prep distinctions (e.g. chicken breast vs fried chicken wing)
    and uses tighter source-specific shrinkage so n5k does not drown out january densities."""
    def __init__(self, pool_ids, src_shrink=30.0):
        b = bench()
        self.src_shrink = src_shrink
        c = b.components[b.components.meal_id.isin(set(pool_ids))].copy()
        c["key"] = c.component.map(lambda s: normalise(str(s)))
        c["raw_k"] = c.component.map(lambda s: str(s).lower().strip())
        c["orig_k"] = c.original_name.fillna("").map(lambda s: str(s).lower().strip())

        # Global normalized
        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        self.grams = g.grams.to_dict()

        # Global raw/original exact
        self.raw_by_src = {}
        self.by_src = {}
        for src in ("n5k", "january"):
            sub = {m for m in pool_ids if source_of(m) == src}
            cs = c[c.meal_id.isin(sub)]
            gs = cs.groupby("key")[["protein_g", "grams"]].sum()
            gs = gs[gs.grams > 0]
            self.by_src[src] = (gs.protein_g.to_dict(), gs.grams.to_dict())

            # Raw component + original_name exact lookup within source
            rp, rg = collections.defaultdict(float), collections.defaultdict(float)
            for row in cs.itertuples():
                if row.grams <= 0:
                    continue
                if row.raw_k:
                    rp[row.raw_k] += row.protein_g; rg[row.raw_k] += row.grams
                if row.orig_k and row.orig_k != row.raw_k:
                    rp[row.orig_k] += row.protein_g; rg[row.orig_k] += row.grams
            self.raw_by_src[src] = (dict(rp), dict(rg))

        self.by_head = collections.defaultdict(list)
        for k in self.train:
            if k:
                self.by_head[k.split()[-1]].append(k)
        self.keys = list(self.train.keys())
        self._sf_cache = {}
        self._sf_src_cache = {"n5k": {}, "january": {}}

    def per_gram(self, name, src=None):
        raw = str(name).lower().strip()
        k = normalise(name)
        usda_raw = usda_protein_per_gram(name)

        # Base global estimate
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
                    base = usda_raw
                self._sf_cache[k] = base
        if base is None:
            base = usda_raw

        if src is None:
            return base

        # Source-specific normalized lookup (with same_food fallback within source!)
        sp, sg = self.by_src[src]
        if k in sg:
            src_est = (sp[k] + self.src_shrink * base) / (sg[k] + self.src_shrink)
        else:
            # Check same_food matches inside this source
            sf_hit = self._sf_src_cache[src].get(k)
            if sf_hit is None and k:
                hits = [ck for ck in sg if ck and same_food(k, ck)]
                if hits:
                    p_s = sum(sp[ck] for ck in hits)
                    g_s = sum(sg[ck] for ck in hits)
                    sf_hit = (p_s + self.src_shrink * base) / (g_s + self.src_shrink)
                else:
                    sf_hit = base
                self._sf_src_cache[src][k] = sf_hit
            src_est = sf_hit if sf_hit is not None else base

        # If raw name has specific cut/prep info (e.g. "chicken breast", "fried chicken"), blend raw match or USDA distinction
        rp, rg = self.raw_by_src[src]
        if raw in rg and rg[raw] >= 20.0:
            return (rp[raw] + self.src_shrink * src_est) / (rg[raw] + self.src_shrink)
        # For january, if raw name differs from normalized key (cut/prep stripped), blend 25% raw USDA!
        if src == "january" and raw != k and usda_raw > 0:
            return 0.75 * src_est + 0.25 * usda_raw
        return src_est

    def total(self, ingredients, src=None):
        return sum(g * self.per_gram(n, src=src) for n, g in ingredients.items())


def cluster_meal_prompts_v3(gem, meal_id, mapper, train_jan_freq=None, prefer_short_head=True):
    """Same 3-prompt clustering as v2, plus optional shorter-mapped-head tie-break when prompts disagree on modifiers."""
    clusters, prompt_totals = pv2.cluster_meal_prompts(gem, meal_id, mapper, train_jan_freq)
    if not prefer_short_head:
        return clusters, prompt_totals

    for cl in clusters:
        # Check if multiple distinct normalised names exist in this cluster (prompts disagreed on modifier, e.g. "cheddar cheese" vs "cheese")
        norms = list(cl["norms"])
        if len(norms) >= 2:
            # Prefer shortest mapped candidate whose head matches and doesn't violate DIFFERENT_FOOD
            cands = []
            for p, rn, nn, gr in cl["raws"]:
                grp = mapper(rn); m1 = 1 if grp != UNMAPPED else 0
                grp_n = mapper(nn); m2 = 1 if grp_n != UNMAPPED else 0
                nw = len(nn.split())
                freq = (train_jan_freq or {}).get(nn, 0)
                if m2:
                    cands.append((2, -nw, freq > 0, freq, -len(nn), nn, nn, grp_n))
                if m1:
                    cands.append((1, -len(rn.split()), freq > 0, freq, -len(rn), rn, nn, grp))
            if cands:
                cands.sort(reverse=True)
                best = cands[0]
                cl["name"], cl["norm"], cl["group"] = best[5], best[6], best[7]
    return clusters, prompt_totals


def apply_dom_boost(K_tr, K_va, is_n5_tr, is_n5_va, dom_boost):
    if dom_boost <= 0:
        return K_tr, K_va
    same_tr = (is_n5_tr[:, None] == is_n5_tr[None, :]).astype(np.float64)
    same_va = (is_n5_va[:, None] == is_n5_tr[None, :]).astype(np.float64)
    return (
        K_tr * (1.0 + dom_boost * same_tr) / (1.0 + dom_boost),
        K_va * (1.0 + dom_boost * same_va) / (1.0 + dom_boost),
    )


def run_v3_experiment(
    name,
    bns=("Q", "D"),
    use_mm_dom=False,
    use_ratio_mass=False,
    use_jan_upgrade=False,
    use_prot_upgrade=False,
    use_n5k_sharpen=False,
    folds=None,
    fit_ids=None,
    blk_all=None,
    gem=None,
    cand_emb=None,
):
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    id_to_i = {m: i for i, m in enumerate(fit_ids)}

    # Build vision weights & multimodal weights
    vis_blocks = [bk for bn in bns for bk in BACKBONE_BLOCKS[bn]]
    w_vis = {}
    for bn in bns:
        wb = {"Q": pv2.W_Q, "D": pv2.W_D, "S": pv2.W_S, "C": pv2.W_C}[bn]
        for bk, val in wb.items():
            w_vis[bk] = val / len(bns)

    w_mm = {bk: val * 0.72 for bk, val in w_vis.items()}
    w_mm["txt_all"] = 0.65 * 0.28
    w_mm["txt_items"] = 0.35 * 0.28
    all_needed_blocks = list(w_mm.keys()) if use_mm_dom else list(w_vis.keys())

    # Precompute shared 25 food-group binary + gram-share matrices across fit_ids (leak-free: indexed by pool inside fold!)
    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    n_grps = len(all_groups)
    Y_grp_all = np.zeros((len(fit_ids), n_grps), dtype=np.float64)
    G_grp_all = np.zeros((len(fit_ids), n_grps), dtype=np.float64)
    for i, m in enumerate(fit_ids):
        tot_m = max(float(b.meals.loc[m, "total_mass_g"]), 1.0)
        for nm, gr in sc.truth[m]:
            if nm:
                g = mapper(nm)
                if g in g2i:
                    Y_grp_all[i, g2i[g]] = 1.0
                    G_grp_all[i, g2i[g]] += gr / tot_m

    oof_ing, oof_prot = {}, {}

    for fi, (pool, test) in enumerate(folds):
        p_idx = [id_to_i[m] for m in pool]
        t_idx = [id_to_i[m] for m in test]
        blk_tr = {bk: blk_all[bk][p_idx] for bk in all_needed_blocks}
        blk_te = {bk: blk_all[bk][t_idx] for bk in all_needed_blocks}
        D2_tr, D2_te, Z_tr, Z_te = pv2.precompute_block_kernels(blk_tr, blk_te)

        is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
        is_n5_te = np.array([source_of(m) == "n5k" for m in test])
        n5_pi = [i for i, f in enumerate(is_n5_tr) if f]
        ja_pi = [i for i, f in enumerate(is_n5_tr) if not f]
        n5_ti = [i for i, f in enumerate(is_n5_te) if f]
        ja_ti = [i for i, f in enumerate(is_n5_te) if not f]
        n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
        n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

        table = UpgradedProteinTable(pool, src_shrink=30.0) if use_prot_upgrade else pv2.EnhancedProteinTable(pool)

        # Precompute Gemini median mass & rescaled lookup anchors for pool + test (leak-free)
        def gem_anchors(ids):
            m_med = np.zeros(len(ids))
            p_lk_med = np.zeros(len(ids))
            p_dir_med = np.zeros(len(ids))
            for i, m in enumerate(ids):
                src = source_of(m)
                ms, lks, dirs = [], [], []
                for p in pv2.PROMPTS:
                    gd, d = gem[p].get(m, ({}, None))
                    ms.append(max(float(sum(gd.values())), 10.0))
                    lk = float(table.total(gd, src=src))
                    lks.append(lk)
                    dirs.append(float(d) if d is not None else lk)
                m_med[i] = np.median(ms)
                p_lk_med[i] = np.median(lks)
                p_dir_med[i] = np.median(dirs)
            return m_med, p_lk_med, p_dir_med

        gm_tr, gpl_tr, gpd_tr = gem_anchors(pool)
        gm_te, gpl_te, gpd_te = gem_anchors(test)

        # ==============================================================
        # BOX 1: UNIFIED MULTI-TASK KERNEL SOLVES (ALL 2,340 MEALS)
        # ==============================================================
        ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
        yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
        yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
        ykcal_pool = np.log1p(np.maximum(b.meals.loc[pool, "energy_kcal"].values.astype(np.float64), 0.0))
        yfat_pool = np.log1p(np.maximum(b.meals.loc[pool, "fat_g"].values.astype(np.float64), 0.0))
        log_m_ratio = np.log(np.maximum(ym_pool, 5.0) / np.maximum(gm_tr, 10.0))
        p_anchor_tr = 0.5 * gpl_tr + 0.5 * gpd_tr
        p_anchor_te = 0.5 * gpl_te + 0.5 * gpd_te
        p_resid_tr = yp_pool - p_anchor_tr
        p_lratio_tr = np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(p_anchor_tr, 0.0) + 5.0))

        # Pack ALL joint targets into ONE matrix solve!
        # [0:log1p(M), 1:sqrt(M), 2:log(M/Mgem), 3:log1p(P), 4:sqrt(P), 5:P, 6:P/M, 7:P-Panch, 8:log((P+5)/(Panch+5)), 9:kcal, 10:fat, 11..11+G:Y_grp, 11+G..:G_grp]
        T_all = np.column_stack([
            np.log1p(ym_pool), np.sqrt(ym_pool), log_m_ratio,
            np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0.0)), yp_pool, yd_pool,
            p_resid_tr, p_lratio_tr, ykcal_pool, yfat_pool,
            Y_grp_all[p_idx], G_grp_all[p_idx],
        ])

        dom_b = 1.0 if use_mm_dom else 0.0
        K_vis_tr, K_vis_te = apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_vis, 1.0), is_n5_tr, is_n5_te, dom_b)
        lo_vis, pr_vis = pv2.solve_kr_loocv(K_vis_tr, K_vis_te, T_all)

        if use_mm_dom:
            K_mm_tr, K_mm_te = apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_mm, 1.0), is_n5_tr, is_n5_te, dom_b)
            lo_mm, pr_mm = pv2.solve_kr_loocv(K_mm_tr, K_mm_te, T_all)
            K_p2_tr, K_p2_te = pv2.mkl_poly(Z_tr, Z_te, w_mm, 2)
            lo_p2, pr_p2 = pv2.solve_kr_loocv(K_p2_tr, K_p2_te, T_all[:, :11])
        else:
            K_mm_tr, K_mm_te = K_vis_tr, K_vis_te
            lo_mm, pr_mm = lo_vis, pr_vis
            K_p2_tr, K_p2_te = pv2.mkl_poly(Z_tr, Z_te, w_vis, 2)
            lo_p2, pr_p2 = pv2.solve_kr_loocv(K_p2_tr, K_p2_te, T_all[:, :11])

        # Shared food-group probs & gram shares for ALL meals (pool OOF + test!)
        P_grp_vis_tr, P_grp_vis_te = np.clip(lo_vis[:, 11:11 + n_grps], 0, 1), np.clip(pr_vis[:, 11:11 + n_grps], 0, 1)
        P_grp_mm_tr, P_grp_mm_te = np.clip(lo_mm[:, 11:11 + n_grps], 0, 1), np.clip(pr_mm[:, 11:11 + n_grps], 0, 1)
        G_grp_mm_tr, G_grp_mm_te = np.clip(lo_mm[:, 11 + n_grps:], 0, 1), np.clip(pr_mm[:, 11 + n_grps:], 0, 1)

        ing_pool, ing_test = {}, {}
        mass_pool, mass_test = np.zeros(len(pool)), np.zeros(len(test))
        sp_pool, sp_test = np.zeros(len(pool)), np.zeros(len(test))
        shp_pool, shp_test = np.zeros(len(pool)), np.zeros(len(test))

        # ==============================================================
        # BOX 2A: TASK 1 — N5K (CLEAN)
        # ==============================================================
        D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = pv2.precompute_block_kernels(
            {bk: blk_tr[bk][n5_pi] for bk in all_needed_blocks},
            {bk: blk_te[bk][n5_ti] for bk in all_needed_blocks},
        )
        t_n5 = H.Targets(b, n5_pool, k=215)
        Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
        K5 = len(t_n5.vocab)
        grps_5 = [mapper(v) for v in t_n5.vocab]
        ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab])
        is_hp_5 = np.array([1.0 if g in pv2.HIGH_PROT_GROUPS else 0.0 for g in grps_5])
        log_mr5 = np.log(np.maximum(M_5, 5.0) / np.maximum(gm_tr[n5_pi], 10.0))
        T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None], log_mr5[:, None]])

        K5_vis_tr, K5_vis_te = pv2.mkl_rbf(D2_5_tr, D2_5_te, w_vis, 1.0)
        lo_5v, pr_5v = pv2.solve_kr_loocv(K5_vis_tr, K5_vis_te, T_5)
        lo_5p, pr_5p = pv2.solve_kr_loocv(*pv2.mkl_poly(Z_5_tr, Z_5_te, w_vis, 2), T_5)

        s1_P_tr = {"vis_g10": lo_5v[:, :K5], "poly2": lo_5p[:, :K5]}
        s1_P_te = {"vis_g10": pr_5v[:, :K5], "poly2": pr_5p[:, :K5]}
        s1_M_tr = {
            "vis_l": np.expm1(lo_5v[:, K5]), "vis_s": np.maximum(lo_5v[:, K5 + 1], 0) ** 2,
            "poly_l": np.expm1(lo_5p[:, K5]),
        }
        s1_M_te = {
            "vis_l": np.expm1(pr_5v[:, K5]), "vis_s": np.maximum(pr_5v[:, K5 + 1], 0) ** 2,
            "poly_l": np.expm1(pr_5p[:, K5]),
        }
        if use_ratio_mass:
            s1_M_tr["vis_rat"] = gm_tr[n5_pi] * np.exp(np.clip(lo_5v[:, K5 + 2], -2.0, 2.0))
            s1_M_te["vis_rat"] = gm_te[n5_ti] * np.exp(np.clip(pr_5v[:, K5 + 2], -2.0, 2.0))

        if use_mm_dom:
            K5_mm_tr, K5_mm_te = pv2.mkl_rbf(D2_5_tr, D2_5_te, w_mm, 1.0)
            lo_5m, pr_5m = pv2.solve_kr_loocv(K5_mm_tr, K5_mm_te, T_5)
            s1_P_tr["mm_g10"], s1_P_te["mm_g10"] = lo_5m[:, :K5], pr_5m[:, :K5]
            s1_M_tr["mm_l"], s1_M_te["mm_l"] = np.expm1(lo_5m[:, K5]), np.expm1(pr_5m[:, K5])
            if use_ratio_mass:
                s1_M_tr["mm_rat"] = gm_tr[n5_pi] * np.exp(np.clip(lo_5m[:, K5 + 2], -2.0, 2.0))
                s1_M_te["mm_rat"] = gm_te[n5_ti] * np.exp(np.clip(pr_5m[:, K5 + 2], -2.0, 2.0))
            # Also include unified cross-source mass!
            s1_M_tr["all_mm_l"], s1_M_te["all_mm_l"] = np.expm1(lo_mm[n5_pi, 0]), np.expm1(pr_mm[n5_ti, 0])

        if use_n5k_sharpen:
            # Multi-scale gamma=0.6 on vision + linear ridge on top blocks
            lo_5g6, pr_5g6 = pv2.solve_kr_loocv(*pv2.mkl_rbf(D2_5_tr, D2_5_te, w_vis, 0.6), T_5)
            s1_P_tr["vis_g06"], s1_P_te["vis_g06"] = lo_5g6[:, :K5], pr_5g6[:, :K5]
            s1_M_tr["vis_g06_l"], s1_M_te["vis_g06_l"] = np.expm1(lo_5g6[:, K5]), np.expm1(pr_5g6[:, K5])
            lin_bks = [bk for bk in ("q_mid", "q_late", "d_late", "s_sem", "c_s4") if bk in blk_tr]
            X5l_tr = np.hstack([blk_tr[bk][n5_pi] for bk in lin_bks])
            X5l_te = np.hstack([blk_te[bk][n5_ti] for bk in lin_bks])
            ml5 = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(X5l_tr, T_5)
            s1_P_tr["lin"], s1_P_te["lin"] = ml5.loo_pred_[:, :K5], ml5.predict(X5l_te)[:, :K5]
            s1_M_tr["lin_l"], s1_M_te["lin_l"] = np.expm1(ml5.loo_pred_[:, K5]), np.expm1(ml5.predict(X5l_te)[:, K5])

        P1_tr = np.clip(np.mean(list(s1_P_tr.values()), axis=0), 0, 1)
        P1_te = np.clip(np.mean(list(s1_P_te.values()), axis=0), 0, 1)

        cond_G_tr, cond_G_te = pv2.fit_cond_grams_exact_loo(K5_vis_tr, K5_vis_te, Y_5, G_5)
        # Fast kNN grams on K5_vis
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
        knn_G_tr, knn_G_te = knn_G_only(K5_vis_tr, True), knn_G_only(K5_vis_te, False)

        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, pv2.PROMPTS)
        Mp_te, Gp_te, C_te = fast_mention_features(gem, n5_test, t_n5.vocab, pv2.PROMPTS)

        # Co-occurrence stacker (1 Linear, or Dual if sharpen)
        Xco_tr, Xco_te = np.hstack([P1_tr, C_tr / 3.0]), np.hstack([P1_te, C_te / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
        P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
        if use_n5k_sharpen:
            m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
            P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)
        else:
            P_cr_tr, P_cr_te = None, None

        # Clean 2-model n5k mass (QR_raw + QR_log) — NO Huber, NO HGB!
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
        for itr, iva in KFold(5, shuffle=True, random_state=21 + fi).split(n5_pool):
            M5_oof[iva] = fit_m5_clean(Xm5_tr[itr], M_5[itr], Xm5_tr[iva])
        M5_te_hat = fit_m5_clean(Xm5_tr, M_5, Xm5_te)

        # Clean Stage-2 n5k fuser (SINGLE MODEL: bagged HGB only! No LR needed!)
        def item_stats(Y_s, C_s):
            freq = (Y_s.sum(0) + 1.0) / (len(Y_s) + 2.0)
            ma = (C_s >= 1).astype(np.float64)
            tp = (ma * Y_s).sum(0)
            return np.log(freq), (tp + 1.8) / (ma.sum(0) + 3.0), (tp + 0.9) / (Y_s.sum(0) + 3.0)

        grp_idx_5 = np.array([g2i.get(g, -1) for g in grps_5])

        def mk_fuser(P_d, Pbl, Pcl, Pcr, Mp, Gp, C, lf, gp, gr, Mh, Pgrp):
            N = len(Pbl)
            lp = np.log(np.clip(Pbl, 1e-3, 1 - 1e-3) / (1 - np.clip(Pbl, 1e-3, 1 - 1e-3)))
            g_max = np.maximum(np.maximum(Gp["gepa"], Gp["workshop_base"]), Gp["v1"])
            sh_g = g_max / np.maximum(Gp["gepa"].sum(1, keepdims=True), 1.0)
            ranks = np.argsort(np.argsort(-Pbl, axis=1), axis=1).astype(np.float32)
            cols = [v.ravel() for v in P_d.values()] + [Pbl.ravel(), lp.ravel(), Pcl.ravel()]
            if Pcr is not None:
                cols.append(Pcr.ravel())
            if use_mm_dom:
                # Per-item food group probability from unified 25-group head!
                pg_mat = np.where(grp_idx_5[None, :] >= 0, Pgrp[:, np.maximum(grp_idx_5, 0)], 0.5)
                cols.append(pg_mat.ravel())
            cols.extend([
                Mp["gepa"].ravel(), Mp["workshop_base"].ravel(), Mp["v1"].ravel(),
                C.ravel(), (C == 0).ravel().astype(np.float32), np.log1p(g_max).ravel(), sh_g.ravel(),
                (lp * C).ravel(), (Pbl * (C == 0)).ravel(),
                np.broadcast_to(lf[None, :], (N, K5)).ravel(),
                np.broadcast_to(gp[None, :], (N, K5)).ravel(),
                np.broadcast_to(gr[None, :], (N, K5)).ravel(),
                np.broadcast_to(Pbl.sum(1, keepdims=True), (N, K5)).ravel(),
                np.broadcast_to(np.log1p(np.maximum(Mh, 1.0))[:, None], (N, K5)).ravel(),
                ranks.ravel(),
            ])
            return np.column_stack(cols).astype(np.float32)

        chunks = []
        for itr, iva in KFold(5, shuffle=True, random_state=50 + fi).split(n5_pool):
            lf, gp, gr = item_stats(Y_5[itr], C_tr[itr])
            chunks.append((iva, mk_fuser(
                {k: v[iva] for k, v in s1_P_tr.items()}, P1_tr[iva], P_cl_tr[iva],
                P_cr_tr[iva] if P_cr_tr is not None else None,
                {p: Mp_tr[p][iva] for p in pv2.PROMPTS}, {p: Gp_tr[p][iva] for p in pv2.PROMPTS},
                C_tr[iva], lf, gp, gr, M5_oof[iva], P_grp_mm_tr[n5_pi][iva],
            )))
        Xf_tr = np.vstack([c[1] for c in chunks])
        yf_tr = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
        lf, gp, gr = item_stats(Y_5, C_tr)
        Xf_te = mk_fuser(s1_P_te, P1_te, P_cl_te, P_cr_te, Mp_te, Gp_te, C_te, lf, gp, gr, M5_te_hat, P_grp_mm_te[n5_ti])

        P5_te = np.mean([
            HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=fi * 50 + lv
            ).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1].reshape(len(n5_test), K5)
            for lv in (25, 39)
        ], axis=0)

        P5_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
        for ci, (iva, Xsub) in enumerate(chunks):
            Xo = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
            yo = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
            P5_oof[iva] = HistGradientBoostingClassifier(
                max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=fi * 20 + ci
            ).fit(Xo, yo).predict_proba(Xsub)[:, 1].reshape(len(iva), K5)

        def bl_g(cG, kG, Gp, C):
            gs = Gp["gepa"] + Gp["workshop_base"] + Gp["v1"]
            gm = np.where(C > 0, gs / np.maximum(C, 1.0), 0.0)
            base_g = np.exp(0.65 * np.log(np.maximum(cG, 0.5)) + 0.35 * np.log(np.maximum(kG, 0.5)))
            return np.where(C > 0, np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(gm, 0.5))), base_g)

        G5_tr, G5_te = bl_g(cond_G_tr, knn_G_tr, Gp_tr, C_tr), bl_g(cond_G_te, knn_G_te, Gp_te, C_te)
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

        # ==============================================================
        # BOX 2B: TASK 1 — JANUARY (UPGRADED + CLEAN)
        # ==============================================================
        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}
        lo_jv, pr_jv = pv2.solve_kr_loocv(K_mm_tr, K_mm_te[ja_ti], Y_vis_all)
        visP_tr, visP_te = np.clip(lo_jv[ja_pi], 0, 1), np.clip(pr_jv, 0, 1)

        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(set(ja_pool))].component)
        meal_clusters, meal_tp = {}, {}
        for m in ja_pool:
            cls, _ = cluster_meal_prompts_v3(gem, m, mapper, jan_freq_full, prefer_short_head=use_jan_upgrade)
            meal_clusters[m] = cls
            true_names = [n for n, _ in sc.truth[m] if n]
            mp_m = {pn for _, pn in matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))}
            meal_tp[m] = [1 if (c["norm"] in mp_m or any(nn in mp_m for nn in c["norms"])) else 0 for c in cls]
        for m in ja_test:
            meal_clusters[m], _ = cluster_meal_prompts_v3(gem, m, mapper, jan_freq_full, prefer_short_head=use_jan_upgrade)

        def featurize_jan_v3(ids, global_idxs, m_tp, visP, Pgv, Pgm, Ggm, st, sem_ref=None):
            df, y_arr, meta = pv2.featurize_jan_cands(ids, meal_clusters, m_tp, visP, visP, vis_vocab_norm, st, gem)
            if not use_jan_upgrade:
                return df, y_arr, meta
            # Add high-leverage features:
            # 1) Shared 25-class food-group Vision & Multimodal probs + gram shares (100% coverage!)
            # 2) Composite-vs-component & same-group conflict features
            # 3) MiniLM semantic kNN precision prior over training candidates!
            extra = []
            id_to_local = {m: i for i, m in enumerate(ids)}
            for (m, ci, c) in meta:
                li = id_to_local[m]
                cls = meal_clusters[m]
                grp = c["group"]
                gi_g = g2i.get(grp, -1)
                pg_v = float(Pgv[li, gi_g]) if gi_g >= 0 else 0.0
                pg_m = float(Pgm[li, gi_g]) if gi_g >= 0 else 0.0
                gg_m = float(Ggm[li, gi_g]) if gi_g >= 0 else 0.0

                # Same-group & word-overlap conflict features within meal
                my_w = set(c["norm"].split())
                same_g_cnt = 0
                same_g_max_v = 0.0
                same_g_sum_g = 0.0
                is_sub = 0.0
                is_sup = 0.0
                max_jac = 0.0
                for oj, oc in enumerate(cls):
                    if oj == ci:
                        continue
                    if oc["group"] == grp and grp != UNMAPPED:
                        same_g_cnt += 1
                        same_g_max_v = max(same_g_max_v, float(len(oc["g"])))
                        same_g_sum_g += float(np.mean(list(oc["g"].values())))
                    ow = set(oc["norm"].split())
                    if my_w and ow:
                        inter = len(my_w & ow)
                        if inter > 0:
                            max_jac = max(max_jac, inter / len(my_w | ow))
                            if my_w < ow:
                                is_sub = 1.0
                            elif ow < my_w:
                                is_sup = 1.0

                # MiniLM semantic kNN precision prior from training candidates (sem_ref = (E_ref, y_ref))
                sem_prec = st["global_rate"]
                if sem_ref is not None and cand_emb is not None and c["norm"] in cand_emb:
                    ev = cand_emb[c["norm"]]
                    E_ref, y_ref = sem_ref
                    sims = E_ref @ ev
                    top_k = np.argpartition(-sims, min(25, len(sims) - 1))[:25]
                    ws = np.exp(10.0 * (sims[top_k] - 1.0))
                    sem_prec = float((ws @ y_ref[top_k] + 2.0 * st["global_rate"]) / (ws.sum() + 2.0))

                extra.append({
                    "pg_vis": pg_v, "pg_mm": pg_m, "gg_mm": gg_m,
                    "same_g_cnt": float(same_g_cnt), "same_g_max_v": same_g_max_v,
                    "same_g_rank_g": float(np.mean(list(c["g"].values()))) / max(same_g_sum_g + float(np.mean(list(c["g"].values()))), 1.0),
                    "is_sub_other": is_sub, "is_sup_other": is_sup, "max_w_jac": max_jac,
                    "sem_knn_prec": sem_prec,
                })
            return pd.concat([df, pd.DataFrame(extra)], axis=1), y_arr, meta

        def build_sem_ref(m_ids):
            if not use_jan_upgrade or cand_emb is None:
                return None
            es, ys = [], []
            for m in m_ids:
                for c, tp in zip(meal_clusters[m], meal_tp[m]):
                    if c["norm"] in cand_emb:
                        es.append(cand_emb[c["norm"]]); ys.append(tp)
            return (np.array(es, dtype=np.float32), np.array(ys, dtype=np.float32)) if es else None

        X_c_parts, y_c_parts, meta_tr_all, f_row = [], [], [], []
        kf_j = KFold(5, shuffle=True, random_state=100 + fi)
        for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
            in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
            st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
            sref = build_sem_ref(in_tr)
            iva_g = [ja_pi[j] for j in iva]
            Xf, yf, mf = featurize_jan_v3(in_va, iva_g, meal_tp, visP_tr[iva],
                                          P_grp_vis_tr[iva_g], P_grp_mm_tr[iva_g], G_grp_mm_tr[iva_g], st, sref)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf); f_row.extend([fi_j] * len(Xf))
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)
        f_row = np.array(f_row)
        st_full = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
        X_c_te, _, meta_te = featurize_jan_v3(ja_test, ja_ti, None, visP_te,
                                              P_grp_vis_te[ja_ti], P_grp_mm_te[ja_ti], G_grp_mm_te[ja_ti], st_full, build_sem_ref(ja_pool))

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

        # Clean january mass (with ratio-residual mass fixing Q5 shrinkage!)
        def mk_mj(ids, gidxs, lo_v_arr, lo_m_arr, lo_p_arr, gm_arr):
            rows = []
            for li, (m, gi) in enumerate(zip(ids, gidxs)):
                ms = [max(float(sum(gem[p].get(m, ({}, None))[0].values())), 1.0) for p in pv2.PROMPTS]
                lms = [np.log(x) for x in ms]
                vm_v = max(float(np.expm1(lo_v_arr[gi, 0])), 1.0)
                vm_m = max(float(np.expm1(lo_m_arr[gi, 0])), 1.0)
                vm_s = max(float(max(lo_m_arr[gi, 1], 0) ** 2), 1.0)
                vm_p = max(float(np.expm1(lo_p_arr[gi, 0])), 1.0)
                r = [
                    lms[0], lms[1], lms[2], float(np.median(lms)),
                    ms[0], ms[1], ms[2], float(np.median(ms)),
                    vm_v, np.log(vm_v), vm_m, np.log(vm_m), vm_s, np.log(vm_s), vm_p, np.log(vm_p),
                ]
                if use_ratio_mass:
                    mv_rat = max(float(gm_arr[gi] * np.exp(np.clip(lo_v_arr[gi, 2], -2.0, 2.0))), 1.0)
                    mm_rat = max(float(gm_arr[gi] * np.exp(np.clip(lo_m_arr[gi, 2], -2.0, 2.0))), 1.0)
                    r.extend([mv_rat, np.log(mv_rat), mm_rat, np.log(mm_rat)])
                rows.append(r)
            return np.array(rows, dtype=np.float64)

        Xmj_tr = mk_mj(ja_pool, ja_pi, lo_vis, lo_mm, lo_p2, gm_tr)
        Xmj_te = mk_mj(ja_test, ja_ti, pr_vis, pr_mm, pr_p2, gm_te)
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
                keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=1.2, min_items=1, temp_bias=0.55)
                shs = np.array([float(np.exp(np.mean([np.log(max(v, 1e-4)) for v in c["share"].values()]))) for c in items])
                sel = shs[keep]
                oi[m] = {items[k]["name"]: round(float(sh * tot / max(float(sel.sum()), 1e-6)), 1) for k, sh in zip(keep, sel)}
                eg = probs * shs
                eg = eg * (tot / max(float(eg.sum()), 1e-6))
                ppg_c = np.array([table.per_gram(c["name"], src="january") for c in items])
                hp_c = np.array([1.0 if c["group"] in pv2.HIGH_PROT_GROUPS else 0.0 for c in items])
                osp[gi] = float((eg * ppg_c).sum())
                oshp[gi] = float((eg * ppg_c * hp_c).sum())

        # ==============================================================
        # BOX 3: TASK 2 — CLEAN PROTEIN (3 FAMILIES: KR + QR50 + HGB, NO PYTORCH!)
        # ==============================================================
        # Also compute average protein/g per food group on pool (leak-free!) for G_grp protein lookup
        grp_ppg = np.zeros(n_grps, dtype=np.float64)
        c_p = b.components[b.components.meal_id.isin(set(pool)) & (b.components.grams > 0)]
        gg_sum = c_p.groupby("food_group")[["protein_g", "grams"]].sum()
        for gname, jg in g2i.items():
            if gname in gg_sum.index and gg_sum.loc[gname, "grams"] > 0:
                grp_ppg[jg] = gg_sum.loc[gname, "protein_g"] / gg_sum.loc[gname, "grams"]

        # Protein residual around Task-1/Gemini anchor (fixes high-protein underprediction!)
        t1_lk_pool = np.array([float(table.total(ing_pool.get(m, {}), src=source_of(m))) for m in pool])
        t1_lk_test = np.array([float(table.total(ing_test.get(m, {}), src=source_of(m))) for m in test])
        if use_prot_upgrade:
            # Train ONE clean residual kernel on (P_true - P_t1_soft_anchor) & log-ratio!
            anc_tr = 0.5 * sp_pool + 0.5 * t1_lk_pool
            anc_te = 0.5 * sp_test + 0.5 * t1_lk_test
            T_pres = np.column_stack([
                yp_pool - anc_tr,
                np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(anc_tr, 0.0) + 5.0)),
            ])
            lo_pres, pr_pres = pv2.solve_kr_loocv(K_mm_tr, K_mm_te, T_pres)
            p_res_add_tr = np.clip(anc_tr + lo_pres[:, 0], 0, 300)
            p_res_add_te = np.clip(anc_te + pr_pres[:, 0], 0, 300)
            p_res_mul_tr = np.clip((anc_tr + 5.0) * np.exp(np.clip(lo_pres[:, 1], -1.5, 1.5)) - 5.0, 0, 300)
            p_res_mul_te = np.clip((anc_te + 5.0) * np.exp(np.clip(pr_pres[:, 1], -1.5, 1.5)) - 5.0, 0, 300)
        else:
            p_res_add_tr = p_res_add_te = p_res_mul_tr = p_res_mul_te = None

        def build_prot_X_v3(ids, lo_v, lo_m, lo_p, ing_d, m_arr, sp_arr, shp_arr, Ggrp, p_anc, pr_add, pr_mul):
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
                r = [
                    is_j, mh, np.log(mh), t1_lk, float(sp_arr[i]), float(shp_arr[i]), t1_hp, t1_lk / mh,
                    np.clip(np.expm1(lo_v[i, 3]), 0, 300), np.clip(max(lo_v[i, 4], 0) ** 2, 0, 300),
                    np.clip(lo_v[i, 5], 0, 300), np.clip(lo_v[i, 6], 0, 0.6) * mh,
                    np.clip(np.expm1(lo_m[i, 3]), 0, 300), np.clip(max(lo_m[i, 4], 0) ** 2, 0, 300),
                    np.clip(lo_m[i, 5], 0, 300), np.clip(lo_m[i, 6], 0, 0.6) * mh,
                    np.clip(max(lo_p[i, 4], 0) ** 2, 0, 300), np.clip(lo_p[i, 6], 0, 0.6) * mh,
                    dirs[0], dirs[1], dirs[2], float(np.median(dirs)), float(np.mean(dirs)) * sc_med,
                    lks[0], lks[1], lks[2], float(np.median(lks)),
                    lrs[0], lrs[1], lrs[2], float(np.median(lrs)),
                    is_j * float(np.median(dirs)), is_j * t1_lk, is_j * float(sp_arr[i]),
                    is_j * np.clip(max(lo_m[i, 4], 0) ** 2, 0, 300),
                ]
                if use_prot_upgrade:
                    p_mm_add = np.clip(p_anc[i] + lo_m[i, 7], 0, 300)
                    p_mm_mul = np.clip((p_anc[i] + 5.0) * np.exp(np.clip(lo_m[i, 8], -1.5, 1.5)) - 5.0, 0, 300)
                    r.extend([
                        t1_usda, float(np.median(usdas)), grp_prot_est,
                        p_mm_add, p_mm_mul, pr_add[i], pr_mul[i],
                        float(np.expm1(lo_m[i, 9])), float(np.expm1(lo_m[i, 10])),
                        is_j * pr_add[i], is_j * p_mm_add,
                    ])
                rows.append(r)
            return np.array(rows, dtype=np.float64)

        Xpt = build_prot_X_v3(pool, lo_vis, lo_mm, lo_p2, ing_pool, mass_pool, sp_pool, shp_pool, G_grp_mm_tr, p_anchor_tr, p_res_add_tr, p_res_mul_tr)
        Xpv = build_prot_X_v3(test, pr_vis, pr_mm, pr_p2, ing_test, mass_test, sp_test, shp_test, G_grp_mm_te, p_anchor_te, p_res_add_te, p_res_mul_te)

        # Clean 3-family L1 protein ensemble: Tabular RBF KR + QR50 + HGB (ZERO PyTorch!)
        def fit_prot_3(Xtr, ytr, n5t, Xva, n5v, s=0):
            # 1) HGB joint (MAE)
            p_hgb = np.mean([
                np.clip(HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=380, learning_rate=0.03,
                    max_leaf_nodes=lv, min_samples_leaf=22, l2_regularization=3.0,
                    max_features=0.75, random_state=s * 50 + lv
                ).fit(Xtr, ytr).predict(Xva), 0, None)
                for lv in (10, 18)
            ], axis=0)
            # 2) QR50 per-source (exact L1 linear — dominates january!)
            p_q50 = np.zeros(len(Xva))
            for mtr, mva, qa in [(n5t, n5v, 0.02), (~n5t, ~n5v, 0.04)]:
                sc_s = StandardScaler().fit(Xtr[mtr])
                p_q50[mva] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(
                    np.clip(sc_s.transform(Xtr[mtr]), -8, 8), ytr[mtr]).predict(
                    np.clip(sc_s.transform(Xva[mva]), -8, 8)), 0, None)
            # 3) Tabular RBF KR (joint + per-source blend)
            mk_j = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
                Xtr, np.column_stack([np.sqrt(np.maximum(ytr, 0)), ytr]))
            pkj = mk_j.predict(Xva)
            p_kr = np.clip(0.5 * (np.maximum(pkj[:, 0], 0) ** 2) + 0.5 * pkj[:, 1], 0, None)
            return np.column_stack([p_hgb, p_q50, p_kr])

        # Inner 5-fold OOF simplex weights for the 3 models (takes <4s total!)
        oof3 = np.zeros((len(pool), 3))
        for fi_p, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=77 + fi).split(pool)):
            oof3[iva] = fit_prot_3(Xpt[itr], yp_pool[itr], is_n5_tr[itr], Xpt[iva], is_n5_tr[iva], s=fi_p)

        def opt_w3(M, y):
            r = minimize(lambda w: np.abs(M @ w - y).mean() + 0.01 * np.sum((w - 1 / 3) ** 2),
                         np.ones(3) / 3, bounds=[(0, 1)] * 3, constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
            return r.x

        w5 = opt_w3(oof3[is_n5_tr], yp_pool[is_n5_tr])
        wj = opt_w3(oof3[~is_n5_tr], yp_pool[~is_n5_tr])
        te3 = fit_prot_3(Xpt, yp_pool, is_n5_tr, Xpv, is_n5_te, s=99)
        p_hat = np.where(is_n5_te, te3 @ w5, te3 @ wj)

        oof_ing.update(ing_test)
        oof_prot.update(dict(zip(test, np.round(np.clip(p_hat, 0, None), 1))))

    res = score_predictions(fit_ids, oof_ing, oof_prot)
    el = time.time() - t0
    a, n5, ja = res["all"], res["n5k"], res["january"]
    print(f"  {name:26s} | InF1={a['ingr_f1']:.4f} GrF1={a['group_f1']:.4f} wM={a['wMAPE']:5.2f}% P={a['prot_mae']:.3f}g | "
          f"n5: {n5['ingr_f1']:.4f}/{n5['wMAPE']:5.2f}%/{n5['prot_mae']:.3f}g | "
          f"ja: {ja['ingr_f1']:.4f}/{ja['group_f1']:.4f}/{ja['wMAPE']:5.2f}%/{ja['prot_mae']:.3f}g  ({el:.0f}s)", flush=True)
    return res


def main():
    fit_ids = get_fit_ids()
    folds = get_cv_folds()
    gem = load_all_gemini()
    blk_all = {bk: load_features_matrix(spec, fit_ids) for bk, spec in pv2.ALL_BLOCKS.items()}
    blk_all.update(load_minilm(fit_ids))

    # Pre-encode all unique january candidate norms once (~1s)
    ja_ids = [m for m in fit_ids if source_of(m) == "january"]
    all_cands = set()
    for m in ja_ids:
        for p in pv2.PROMPTS:
            for k in gem[p].get(m, ({}, None))[0]:
                nk = normalise(k)
                if nk:
                    all_cands.add(nk)
    cand_emb = load_candidate_minilm(all_cands)

    print("=" * 124)
    print("PHASE 2 BREAKTHROUGH SUITE (5-FOLD CV, TARGET TO BEAT v2: 0.8365 / 0.8872 / 15.19% / 4.127g)")
    print("=" * 124)

    # Cumulative ablations on 2 workshop backbones (Q+D)!
    run_v3_experiment("E0: clean_2B(Q+D)_base", ("Q", "D"), False, False, False, False, False, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("E1: +mm_dom_kernel",     ("Q", "D"), True,  False, False, False, False, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("E2: +ratio_resid_mass",  ("Q", "D"), True,  True,  False, False, False, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("E3: +jan_upgrade",       ("Q", "D"), True,  True,  True,  False, False, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("E4: +prot_resid_table",  ("Q", "D"), True,  True,  True,  True,  False, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("E5: +n5k_sharpen",       ("Q", "D"), True,  True,  True,  True,  True,  folds, fit_ids, blk_all, gem, cand_emb)

    print("-" * 124)
    # Backbone Pareto with the full clean v3 recipe!
    run_v3_experiment("P1: 1B(Q) + v3",         ("Q",),               True, True, True, True, True, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("P2: 2B(Q+S) + v3",       ("Q", "S"),           True, True, True, True, True, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("P3: 3B(Q+D+S) + v3",     ("Q", "D", "S"),      True, True, True, True, True, folds, fit_ids, blk_all, gem, cand_emb)
    run_v3_experiment("P4: 4B(Q+D+S+C) + v3",   ("Q", "D", "S", "C"), True, True, True, True, True, folds, fit_ids, blk_all, gem, cand_emb)


if __name__ == "__main__":
    main()

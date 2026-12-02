"""Phase 4: Task 2 Protein MAE Autoresearch (5-fold CV on fit, n=2,340).

Baseline protein MAE on 5-fold CV (`fit`):
  ALL = 5.458 g (n5k = 5.040 g, january = 6.911 g), bal20 = 0.884, bal30 = 0.810

Explores:
  1. Enhanced ProteinTable (exact train match -> same_food train match -> USDA fuzzy/embed) + source-specific lookup
  2. Multi-backbone multi-kernel vision-to-protein models (RBF g=0.5/1.0/2.0, Poly2, Linear zscore,
     Linear zscore_l2, Qwen-only, Dino-only, kNN, source-specific n5k/jan, AND protein_density * mass!)
  3. Rich tabular features:
     - All 3 Gemini prompts' direct protein, lookup protein, mass-rescaled lookup protein!
     - Cross-prompt mean/median/min/max/std & direct/lookup/mass ratios
     - Food-group protein & mass breakdown (high-protein groups: poultry, red_meat, fish, eggs, cheese, legumes)
     - USDA kcal/carb/fiber estimates
     - Multi-model vision mass & protein predictions (log1p, sqrt, raw)
  4. Diverse L1/MAE stackers:
     - HGB(loss='absolute_error') bagged multi-config
     - QuantileRegressor(0.5) (exact L1 linear)
     - HuberRegressor
     - EigenKernelRidge(RBF) on tabular features (sqrt & log1p targets)
     - Fast PyTorch L1-loss Tabular MLP
     - Source-specific vs Joint blending via exact L1 optimization on inner OOF
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(6)

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini  # noqa: E402
from fast_utils import (  # noqa: E402
    EigenKernelRidge,
    EigenRidge,
    FastProteinTable,
    load_features_matrix,
    normalise,
    usda_nutrients_per_gram,
    usda_protein_per_gram,
)
from matching import same_food  # noqa: E402

PROMPTS = ("gepa", "workshop_base", "v1")
Q_VIS = [("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])]
D_912 = [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])]
QD_912 = Q_VIS + D_912

HIGH_PROT_GROUPS = {"poultry", "red_meat", "processed_meat", "fish_seafood", "eggs", "cheese", "milk_yogurt", "legumes_soy", "nuts_seeds"}
MEAT_FISH_GROUPS = {"poultry", "red_meat", "processed_meat", "fish_seafood"}
DAIRY_EGG_GROUPS = {"eggs", "cheese", "milk_yogurt"}
CARB_GROUPS = {"grains_starches", "whole_grains", "potatoes_starchy_veg", "breakfast_cereals", "sweets_desserts", "pizza_sandwiches"}
VEG_FRUIT_GROUPS = {"leafy_greens", "cruciferous_vegetables", "alliums", "mushrooms", "other_vegetables", "mixed_salads", "fruit"}


class EnhancedProteinTable:
    """Protein per gram: exact train match -> same_food train match -> USDA fallback.
    Also tracks source-specific (n5k / january) shrinkage estimates."""

    def __init__(self, pool_ids):
        b = bench()
        c = b.components[b.components.meal_id.isin(set(pool_ids))].copy()
        c["key"] = c.component.map(lambda s: normalise(str(s)))
        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        self.grams = g.grams.to_dict()
        # Pre-index by head word for fast same_food lookup
        self.by_head = collections.defaultdict(list)
        for k in self.train:
            if k:
                self.by_head[k.split()[-1]].append(k)
        self.keys = list(self.train.keys())
        self._sf_cache = {}

        # Source-specific shrinkage table
        self.by_src = {}
        for src in ("n5k", "january"):
            sub_ids = {m for m in pool_ids if source_of(m) == src}
            cs = c[c.meal_id.isin(sub_ids)]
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
                # Empirical Bayes shrinkage toward global base (prior weight = 100g)
                return (sp[k] + 100.0 * base) / (sg[k] + 100.0)
        return base

    def total(self, ingredients, src=None):
        return sum(g * self.per_gram(n, src=src) for n, g in ingredients.items())


def fit_predict_tab_l1_mlp(X_tr, y_tr, X_va, seeds=(0, 1, 2)):
    """Small fast PyTorch Tabular MLP trained with exact L1Loss (MAE)."""
    sc = StandardScaler().fit(X_tr)
    Ztr = torch.tensor(np.clip(sc.transform(X_tr), -8, 8), dtype=torch.float32)
    Zva = torch.tensor(np.clip(sc.transform(X_va), -8, 8), dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    preds = []
    for s in seeds:
        torch.manual_seed(s)
        net = nn.Sequential(
            nn.Linear(Ztr.shape[1], 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=2e-2)
        epochs = 120
        bs = 64
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.L1Loss()
        for _ in range(epochs):
            net.train()
            perm = torch.randperm(len(Ztr))
            for i in range(0, len(Ztr), bs):
                idx = perm[i:i + bs]
                out = net(Ztr[idx]).squeeze(-1)
                loss = loss_fn(out, yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            preds.append(np.clip(net(Zva).squeeze(-1).numpy(), 0.0, None))
    return np.mean(preds, axis=0)


def knn_prot_oof_pred(X_tr, y_p, y_m, X_va, k=15, temp=15.0):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_va = Z_va / (np.linalg.norm(Z_va, axis=1, keepdims=True) + 1e-8)
    dens = y_p / np.maximum(y_m, 10.0)

    def _agg(sim, excl=False):
        if excl:
            sim = sim.copy()
            np.fill_diagonal(sim, -1e9)
        nn_idx = np.argsort(-sim, axis=1)[:, :k]
        s = np.take_along_axis(sim, nn_idx, 1)
        w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
        w = w / w.sum(axis=1, keepdims=True)
        p_lin = (y_p[nn_idx] * w).sum(1)
        p_log = np.expm1((np.log1p(y_p)[nn_idx] * w).sum(1))
        d_est = (dens[nn_idx] * w).sum(1)
        return p_lin, p_log, d_est

    return _agg(Z_tr @ Z_tr.T, excl=True), _agg(Z_va @ Z_tr.T, excl=False)


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    gem = load_all_gemini()

    print("=== Phase 4: Task 2 Protein MAE Autoresearch (5-fold CV on fit, n=2,340) ===", flush=True)
    t0 = time.time()

    X_q_all = load_features_matrix(Q_VIS, fit_ids)
    X_d_all = load_features_matrix(D_912, fit_ids)
    X_qd_all = load_features_matrix(QD_912, fit_ids)
    id2i = {m: i for i, m in enumerate(fit_ids)}
    get_X = lambda arr, ids: arr[[id2i[m] for m in ids]]

    alphas_lin = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    alphas_l2 = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    alphas_k = (0.005, 0.015, 0.05, 0.15, 0.5, 1.5, 5.0)

    oof_preds = collections.defaultdict(dict)

    for fi, (tr, va) in enumerate(folds):
        ft0 = time.time()
        tab_old = FastProteinTable(tr)
        tab_enh = EnhancedProteinTable(tr)

        yp_tr = b.meals.loc[tr, "protein_g"].values.astype(np.float64)
        ym_tr = b.meals.loc[tr, "total_mass_g"].values.astype(np.float64)
        yd_tr = yp_tr / np.maximum(ym_tr, 10.0)  # protein density (g protein / g food)

        # Multi-target matrix: [log1p(prot), sqrt(prot), raw_prot, log1p(mass), sqrt(mass), prot_density]
        T_tr = np.column_stack([
            np.log1p(yp_tr), np.sqrt(np.maximum(yp_tr, 0.0)), yp_tr,
            np.log1p(ym_tr), np.sqrt(np.maximum(ym_tr, 0.0)), yd_tr,
        ])

        Xtr_qd, Xva_qd = get_X(X_qd_all, tr), get_X(X_qd_all, va)
        Xtr_q, Xva_q = get_X(X_q_all, tr), get_X(X_q_all, va)
        Xtr_d, Xva_d = get_X(X_d_all, tr), get_X(X_d_all, va)

        vis_tr, vis_va = {}, {}

        def add_vis(name, mod, Xtr_m, Xva_m, target):
            mod.fit(Xtr_m, target)
            lo, pr = mod.loo_pred_, mod.predict(Xva_m)
            vis_tr[name + "_plog"] = np.clip(np.expm1(lo[:, 0]), 0, 300)
            vis_va[name + "_plog"] = np.clip(np.expm1(pr[:, 0]), 0, 300)
            vis_tr[name + "_psqrt"] = np.clip(np.maximum(lo[:, 1], 0) ** 2, 0, 300)
            vis_va[name + "_psqrt"] = np.clip(np.maximum(pr[:, 1], 0) ** 2, 0, 300)
            vis_tr[name + "_praw"] = np.clip(lo[:, 2], 0, 300)
            vis_va[name + "_praw"] = np.clip(pr[:, 2], 0, 300)
            vis_tr[name + "_mlog"] = np.clip(np.expm1(lo[:, 3]), 5, 3000)
            vis_va[name + "_mlog"] = np.clip(np.expm1(pr[:, 3]), 5, 3000)
            vis_tr[name + "_msqrt"] = np.clip(np.maximum(lo[:, 4], 0) ** 2, 5, 3000)
            vis_va[name + "_msqrt"] = np.clip(np.maximum(pr[:, 4], 0) ** 2, 5, 3000)
            vis_tr[name + "_dens"] = np.clip(lo[:, 5], 0, 0.6)
            vis_va[name + "_dens"] = np.clip(pr[:, 5], 0, 0.6)
            vis_tr[name + "_dxm"] = vis_tr[name + "_dens"] * vis_tr[name + "_mlog"]
            vis_va[name + "_dxm"] = vis_va[name + "_dens"] * vis_va[name + "_mlog"]

        add_vis("rbf05_qd", EigenKernelRidge("rbf", 0.5, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd, T_tr)
        add_vis("rbf10_qd", EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd, T_tr)
        add_vis("rbf20_qd", EigenKernelRidge("rbf", 2.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd, T_tr)
        add_vis("poly2_qd", EigenKernelRidge("poly", 1.0, degree=2, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd, T_tr)
        add_vis("lin_qd",   EigenRidge(alphas=alphas_lin, per_target=True, norm="zscore"), Xtr_qd, Xva_qd, T_tr)
        add_vis("l2_qd",    EigenRidge(alphas=alphas_l2, per_target=True, norm="zscore_l2"), Xtr_qd, Xva_qd, T_tr)
        add_vis("rbf10_q",  EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_q, Xva_q, T_tr)
        add_vis("rbf10_d",  EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2"), Xtr_d, Xva_d, T_tr)

        # Source-specific RBF vision models (n5k-only and jan-only!)
        for kname in ("src_rbf_plog", "src_rbf_psqrt", "src_rbf_mlog", "src_rbf_dxm", "src_l2_plog"):
            vis_tr[kname] = np.zeros(len(tr))
            vis_va[kname] = np.zeros(len(va))
        for src in ("n5k", "january"):
            i_tr_s = [i for i, m in enumerate(tr) if source_of(m) == src]
            i_va_s = [i for i, m in enumerate(va) if source_of(m) == src]
            m_sr = EigenKernelRidge("rbf", 1.0, alphas=alphas_k, per_target=True, norm="zscore_l2").fit(Xtr_qd[i_tr_s], T_tr[i_tr_s])
            lo_s, pr_s = m_sr.loo_pred_, m_sr.predict(Xva_qd[i_va_s])
            vis_tr["src_rbf_plog"][i_tr_s] = np.clip(np.expm1(lo_s[:, 0]), 0, 300)
            vis_va["src_rbf_plog"][i_va_s] = np.clip(np.expm1(pr_s[:, 0]), 0, 300)
            vis_tr["src_rbf_psqrt"][i_tr_s] = np.clip(np.maximum(lo_s[:, 1], 0) ** 2, 0, 300)
            vis_va["src_rbf_psqrt"][i_va_s] = np.clip(np.maximum(pr_s[:, 1], 0) ** 2, 0, 300)
            vis_tr["src_rbf_mlog"][i_tr_s] = np.clip(np.expm1(lo_s[:, 3]), 5, 3000)
            vis_va["src_rbf_mlog"][i_va_s] = np.clip(np.expm1(pr_s[:, 3]), 5, 3000)
            vis_tr["src_rbf_dxm"][i_tr_s] = np.clip(lo_s[:, 5], 0, 0.6) * vis_tr["src_rbf_mlog"][i_tr_s]
            vis_va["src_rbf_dxm"][i_va_s] = np.clip(pr_s[:, 5], 0, 0.6) * vis_va["src_rbf_mlog"][i_va_s]

            m_sl2 = EigenRidge(alphas=alphas_l2, per_target=False, norm="zscore_l2").fit(Xtr_qd[i_tr_s], T_tr[i_tr_s, 0])
            vis_tr["src_l2_plog"][i_tr_s] = np.clip(np.expm1(m_sl2.loo_pred_), 0, 300)
            vis_va["src_l2_plog"][i_va_s] = np.clip(np.expm1(m_sl2.predict(Xva_qd[i_va_s])), 0, 300)

        # Cosine kNN protein & density
        (kp_l, kp_g, kd), (kp_lv, kp_gv, kdv) = knn_prot_oof_pred(Xtr_qd, yp_tr, ym_tr, Xva_qd, k=15, temp=15.0)
        vis_tr["knn_plin"], vis_va["knn_plin"] = kp_l, kp_lv
        vis_tr["knn_plog"], vis_va["knn_plog"] = kp_g, kp_gv
        vis_tr["knn_dxm"], vis_va["knn_dxm"] = kd * vis_tr["rbf10_qd_mlog"], kdv * vis_va["rbf10_qd_mlog"]

        # Build rich tabular feature dataframe
        def build_feats(ids, vdict):
            rows = []
            for i, m in enumerate(ids):
                src = source_of(m)
                is_jan = float(src == "january")
                vm_best = 0.5 * vdict["rbf10_qd_mlog"][i] + 0.5 * vdict["src_rbf_mlog"][i]
                r = {"january": is_jan}
                for vk, varr in vdict.items():
                    r["v_" + vk] = float(varr[i])

                # Summary of vision protein predictions
                vp_list = [vdict[k][i] for k in ("rbf05_qd_psqrt", "rbf10_qd_psqrt", "poly2_qd_psqrt",
                                                 "lin_qd_psqrt", "l2_qd_psqrt", "src_rbf_psqrt", "rbf10_qd_plog")]
                r["v_p_mean"] = float(np.mean(vp_list))
                r["v_p_med"] = float(np.median(vp_list))
                r["v_p_std"] = float(np.std(vp_list))

                dirs, lks_old, lks_enh, lks_src, lks_rescaled, masses = [], [], [], [], [], []
                kcals, carbs, fibers = [], [], []
                meat_g = dairy_g = carb_g_sum = veg_g = hp_prot = 0.0

                for p in PROMPTS:
                    gd, d = gem[p].get(m, ({}, None))
                    mass_p = float(sum(gd.values()))
                    lk_o = float(tab_old.total(gd))
                    lk_e = float(tab_enh.total(gd))
                    lk_s = float(tab_enh.total(gd, src=src))
                    dv = float(d) if d is not None else lk_e
                    # Mass-rescaled lookup protein using vision mass!
                    scale_v = vm_best / max(mass_p, 10.0) if mass_p > 5 else 1.0
                    lk_resc = lk_s * np.clip(scale_v, 0.25, 4.0)

                    r[p + "_dir"] = dv
                    r[p + "_lk_old"] = lk_o
                    r[p + "_lk_enh"] = lk_e
                    r[p + "_lk_src"] = lk_s
                    r[p + "_lk_resc"] = lk_resc
                    r[p + "_mass"] = mass_p
                    r[p + "_n"] = float(len(gd))
                    r[p + "_dir_dens"] = dv / max(mass_p, 10.0)
                    r[p + "_lk_dens"] = lk_s / max(mass_p, 10.0)
                    r[p + "_dir_over_lk"] = (dv + 1.0) / (lk_s + 1.0)

                    dirs.append(dv); lks_old.append(lk_o); lks_enh.append(lk_e)
                    lks_src.append(lk_s); lks_rescaled.append(lk_resc); masses.append(mass_p)

                    # USDA nutrients + food-group grams averaged across prompts
                    kc = cb = fb = 0.0
                    for nm, gr in gd.items():
                        ek, ec, ep, ef = usda_nutrients_per_gram(nm)
                        kc += gr * ek; cb += gr * ec; fb += gr * ef
                        grp = mapper(nm)
                        if grp in MEAT_FISH_GROUPS:
                            meat_g += gr / 3.0
                        elif grp in DAIRY_EGG_GROUPS:
                            dairy_g += gr / 3.0
                        elif grp in CARB_GROUPS:
                            carb_g_sum += gr / 3.0
                        elif grp in VEG_FRUIT_GROUPS:
                            veg_g += gr / 3.0
                        if grp in HIGH_PROT_GROUPS:
                            hp_prot += (gr * tab_enh.per_gram(nm, src=src)) / 3.0
                    kcals.append(kc); carbs.append(cb); fibers.append(fb)

                r["dir_mean"] = float(np.mean(dirs))
                r["dir_med"] = float(np.median(dirs))
                r["dir_min"] = float(np.min(dirs))
                r["dir_max"] = float(np.max(dirs))
                r["dir_std"] = float(np.std(dirs))
                r["lk_enh_mean"] = float(np.mean(lks_enh))
                r["lk_src_mean"] = float(np.mean(lks_src))
                r["lk_src_med"] = float(np.median(lks_src))
                r["lk_src_std"] = float(np.std(lks_src))
                r["lk_resc_mean"] = float(np.mean(lks_rescaled))
                r["lk_resc_med"] = float(np.median(lks_rescaled))
                r["dir_resc_mean"] = r["dir_mean"] * np.clip(vm_best / max(np.mean(masses), 10.0), 0.25, 4.0)
                r["mass_gem_med"] = float(np.median(masses))
                r["mass_ratio_v_g"] = vm_best / max(r["mass_gem_med"], 10.0)
                r["kcal_mean"] = float(np.mean(kcals))
                r["carb_mean"] = float(np.mean(carbs))
                r["fiber_mean"] = float(np.mean(fibers))
                r["meat_g"] = meat_g
                r["dairy_g"] = dairy_g
                r["carb_g_sum"] = carb_g_sum
                r["veg_g"] = veg_g
                r["hp_prot"] = hp_prot
                r["hp_prot_resc"] = hp_prot * np.clip(vm_best / max(r["mass_gem_med"], 10.0), 0.25, 4.0)
                # Key interactions with source
                r["jan_x_dir"] = is_jan * r["dir_med"]
                r["jan_x_lk"] = is_jan * r["lk_src_med"]
                r["jan_x_vp"] = is_jan * r["v_p_med"]
                r["jan_x_resc"] = is_jan * r["lk_resc_med"]
                rows.append(r)
            return pd.DataFrame(rows)

        Fp = build_feats(tr, vis_tr)
        Ft = build_feats(va, vis_va)
        cols = list(Fp.columns)
        Xtr_tab, Xva_tab = Fp.values.astype(np.float64), Ft.values.astype(np.float64)

        # --- Train diverse L1/MAE stackers on ALL tr -> predict va ---
        # 1) HGB MAE (bagged across 5 seeds & 2 leaf sizes)
        p_hgb_list = []
        for s in range(5):
            for leaves in (10, 18):
                m_h = HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=450, learning_rate=0.03,
                    max_leaf_nodes=leaves, min_samples_leaf=22, l2_regularization=3.0,
                    max_features=0.75, random_state=fi * 100 + s * 10 + leaves
                ).fit(Xtr_tab, yp_tr)
                p_hgb_list.append(np.clip(m_h.predict(Xva_tab), 0, None))
        p_hgb = np.mean(p_hgb_list, axis=0)

        # 2) Exact L1 QuantileRegressor(0.5)
        sct = StandardScaler().fit(Xtr_tab)
        Ztr_t, Zva_t = np.clip(sct.transform(Xtr_tab), -8, 8), np.clip(sct.transform(Xva_tab), -8, 8)
        p_q50 = np.clip(QuantileRegressor(quantile=0.5, alpha=0.02, solver="highs").fit(Ztr_t, yp_tr).predict(Zva_t), 0, None)

        # 3) HuberRegressor (smooth L1)
        p_hub = np.clip(HuberRegressor(alpha=30.0, epsilon=1.15, max_iter=500).fit(Ztr_t, yp_tr).predict(Zva_t), 0, None)

        # 4) RBF Kernel Ridge on tabular features (sqrt target + raw target)
        m_kr_tab = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
            Xtr_tab, np.column_stack([np.sqrt(np.maximum(yp_tr, 0)), yp_tr]))
        pr_kr = m_kr_tab.predict(Xva_tab)
        p_krt = np.clip(0.5 * (np.maximum(pr_kr[:, 0], 0) ** 2) + 0.5 * pr_kr[:, 1], 0, None)

        # 5) Fast PyTorch L1-loss Tabular MLP
        p_mlp = fit_predict_tab_l1_mlp(Xtr_tab, yp_tr, Xva_tab, seeds=(fi * 3, fi * 3 + 1, fi * 3 + 2))

        # 6) Source-specific HGB + QuantileRegressor models!
        p_src_hgb = np.zeros(len(va))
        p_src_q50 = np.zeros(len(va))
        for src in ("n5k", "january"):
            itr_s = [i for i, m in enumerate(tr) if source_of(m) == src]
            iva_s = [i for i, m in enumerate(va) if source_of(m) == src]
            leaves = 12 if src == "n5k" else 8
            msl = 20 if src == "n5k" else 15
            p_src_hgb[iva_s] = np.mean([
                np.clip(HistGradientBoostingRegressor(
                    loss="absolute_error", max_iter=400, learning_rate=0.03,
                    max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=4.0,
                    max_features=0.75, random_state=fi * 50 + s
                ).fit(Xtr_tab[itr_s], yp_tr[itr_s]).predict(Xva_tab[iva_s]), 0, None)
                for s in (0, 1, 2)
            ], axis=0)
            scs = StandardScaler().fit(Xtr_tab[itr_s])
            p_src_q50[iva_s] = np.clip(
                QuantileRegressor(quantile=0.5, alpha=0.03, solver="highs")
                .fit(np.clip(scs.transform(Xtr_tab[itr_s]), -8, 8), yp_tr[itr_s])
                .predict(np.clip(scs.transform(Xva_tab[iva_s]), -8, 8)), 0, None)

        for i, m in enumerate(va):
            oof_preds["old_lk_gepa"][m] = float(Ft.at[i, "gepa_lk_old"])
            oof_preds["enh_lk_gepa"][m] = float(Ft.at[i, "gepa_lk_enh"])
            oof_preds["src_lk_gepa"][m] = float(Ft.at[i, "gepa_lk_src"])
            oof_preds["resc_lk_med"][m] = float(Ft.at[i, "lk_resc_med"])
            oof_preds["vis_rbf10_psqrt"][m] = float(Ft.at[i, "v_rbf10_qd_psqrt"])
            oof_preds["hgb_joint"][m] = float(p_hgb[i])
            oof_preds["q50_joint"][m] = float(p_q50[i])
            oof_preds["huber_joint"][m] = float(p_hub[i])
            oof_preds["kr_tab"][m] = float(p_krt[i])
            oof_preds["mlp_l1"][m] = float(p_mlp[i])
            oof_preds["hgb_src"][m] = float(p_src_hgb[i])
            oof_preds["q50_src"][m] = float(p_src_q50[i])
            oof_preds["ens_equal"][m] = float(0.25 * p_hgb[i] + 0.15 * p_src_hgb[i] + 0.15 * p_q50[i]
                                              + 0.10 * p_src_q50[i] + 0.10 * p_hub[i] + 0.15 * p_mlp[i] + 0.10 * p_krt[i])

        print(f"  Fold {fi+1}/5 done in {time.time()-ft0:.1f}s", flush=True)

    print(f"\nFinished 5-fold fits in {time.time()-t0:.1f}s\n", flush=True)

    y_all = b.meals.loc[fit_ids, "protein_g"].values
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])
    is_jan = ~is_n5

    def report(name, arr):
        e = arr - y_all
        mae_a = np.abs(e).mean()
        mae_n = np.abs(e[is_n5]).mean()
        mae_j = np.abs(e[is_jan]).mean()
        b20 = ((arr >= 20)[y_all >= 20].mean() + (~(arr >= 20))[~(y_all >= 20)].mean()) / 2
        b30 = ((arr >= 30)[y_all >= 30].mean() + (~(arr >= 30))[~(y_all >= 30)].mean()) / 2
        print(f"  {name:22s}: ALL={mae_a:.3f}g (bias={e.mean():+.2f}) | n5k={mae_n:.3f}g | jan={mae_j:.3f}g | b20={b20:.3f} b30={b30:.3f}", flush=True)

    print("--- 4A. Single Models & Features (5-fold CV on fit) ---", flush=True)
    for k in ("old_lk_gepa", "enh_lk_gepa", "src_lk_gepa", "resc_lk_med", "vis_rbf10_psqrt",
              "hgb_joint", "hgb_src", "q50_joint", "q50_src", "huber_joint", "kr_tab", "mlp_l1", "ens_equal"):
        report(k, np.array([oof_preds[k][m] for m in fit_ids]))

    # Out-of-fold simplex L1 weight optimization (nested by outer fold so 100% leak-free!)
    base_keys = ["hgb_joint", "hgb_src", "q50_joint", "q50_src", "huber_joint", "kr_tab", "mlp_l1"]
    M_mat = np.column_stack([[oof_preds[k][m] for m in fit_ids] for k in base_keys])
    oof_opt_all = np.zeros(len(fit_ids))
    oof_opt_src = np.zeros(len(fit_ids))
    w_all_list, w_n5_list, w_ja_list = [], [], []
    id2idx = {m: i for i, m in enumerate(fit_ids)}
    for tr, va in folds:
        itr = [id2idx[m] for m in tr]
        iva = [id2idx[m] for m in va]

        def fit_w(idxs):
            Xsub, ysub = M_mat[idxs], y_all[idxs]
            res = minimize(
                lambda w: np.abs(Xsub @ w - ysub).mean(),
                np.ones(len(base_keys)) / len(base_keys),
                bounds=[(0.0, 1.0)] * len(base_keys),
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                method="SLSQP",
            )
            return res.x

        wa = fit_w(itr)
        w_all_list.append(wa)
        oof_opt_all[iva] = M_mat[iva] @ wa

        itr_n5 = [i for i in itr if is_n5[i]]
        itr_ja = [i for i in itr if is_jan[i]]
        wn = fit_w(itr_n5)
        wj = fit_w(itr_ja)
        w_n5_list.append(wn)
        w_ja_list.append(wj)
        for i in iva:
            oof_opt_src[i] = M_mat[i] @ (wn if is_n5[i] else wj)

    print("\n--- 4B. Nested-OOF Optimal L1 Ensembles ---", flush=True)
    report("opt_L1_global", oof_opt_all)
    report("opt_L1_per_src", oof_opt_src)
    print("  Mean weights (global):", dict(zip(base_keys, np.round(np.mean(w_all_list, 0), 3))), flush=True)
    print("  Mean weights (n5k)   :", dict(zip(base_keys, np.round(np.mean(w_n5_list, 0), 3))), flush=True)
    print("  Mean weights (jan)   :", dict(zip(base_keys, np.round(np.mean(w_ja_list, 0), 3))), flush=True)


if __name__ == "__main__":
    main()

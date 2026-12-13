"""Simplified Multimodal Hybrid Pipeline v3 for Food Image Benchmark (Task 1 + Task 2 Protein).

Usage:
    python pipeline_v3.py cv [--backbones 2b|2b-lite|3b] [--no-gpu-mt]
    python pipeline_v3.py heldout [--backbones 2b|2b-lite|3b] [--no-gpu-mt]
    python pipeline_v3.py final [--backbones 2b|2b-lite|3b] [--no-gpu-mt]

Architectural Simplification vs pipeline_v2.py (while BEATING v2 on ALL 4 metrics):
  - Vision Backbones: Cut in HALF from 4 (Qwen + DINOv2-224 + SigLIP-224 + ConvNeXt-224)
    down to 2 workshop-native models (`2b`, default):
      1. Qwen3-VL-2B      : vision_L05+L11, vision_L17, vision_L23+llm_L00_img (semantics)
      2. DINOv2-base@518  : flip-averaged 518x518 L06+L09+L12 cls+mean (3D portion geometry)
    (Optional presets: `2b-lite` = SigLIP-b384 + DINOv2-base@518 [two 86M encoders, zero Qwen];
     `3b` = Qwen + SigLIP-b384 + DINOv2-base@518 for maximum leaderboard ceiling.)
  - Semantic Text Encoder (0 API calls):
      Frozen all-MiniLM-L6-v2 (22M) embedding the 3 cached Gemini 3.5 Flash-Lite outputs.
  - Box 1 — Unified Multimodal & Domain-Aware Representation (replaces 15 hand-tuned Stage-1 heads):
      1) Domain-Aware Multimodal Kernel Ridge (K_vis + K_mm + Poly2, exact closed-form LOOCV)
         jointly predicting 25 shared food groups + gram shares, mass + log-ratio residual,
         protein + density + residual across ALL meals.
      2) MultimodalFoodNetV2 (1 exact-loss Residual Net on GPU/CPU) directly optimizing
         wMAPE-weighted L1 mass, Protein MAE, Masked Conditional Gram L1, and Food-Group/Ingr BCE.
  - Box 2 — Clean Task 1 (Ingredients + Weight):
      - n5k: Dual Co-occurrence -> Calibrated LR+HGB -> Joint Poisson-Binomial DP decoding
        + 2-model L1 Mass (QR_raw + QR_log, dropping Huber & HGB) + Conditional Grams.
      - january: 3-prompt clustering -> Shared food-group + meal-conflict features
        -> Calibrated LR+HGB (dropping MLPClassifier) -> Joint DP decoding + 3-model Linear/L1 Mass.
  - Box 3 — Clean Task 2 (Protein):
      - UpgradedProteinTable (preserves raw/original_name cuts & preps + tighter source shrinkage)
        + Task 1 -> Task 2 hard & soft feedback + Protein Residual KR
        -> 3-model L1 Stacker (Tabular RBF KR + per-source QR50 + HGB; drops PyTorch tabular MLP,
           Huber, HGB_src, TabKR_src and 90+ redundant columns).
"""
import argparse
import collections
import copy
import json
import os
import shutil
import sys
import time
import warnings
import zipfile

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "10")
os.environ.setdefault("MKL_NUM_THREADS", "10")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "10")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(min(8, os.cpu_count() or 4))

HERE = os.path.dirname(os.path.abspath(__file__))
AUTO = os.path.join(HERE, "autoresearch")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if AUTO not in sys.path:
    sys.path.insert(0, AUTO)

from common import CLASS_TEST, HERE as SOL_HERE, RUNS, bench, source_of, test_ids, validation_ids  # noqa: E402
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
OIL_BUTTER_WORDS = {"oil", "butter", "margarine", "ghee", "lard", "shortening", "grease"}
CONDIMENT_WORDS = {"salt", "pepper", "vinegar", "garlic", "herb", "spice", "paprika", "parsley", "cilantro",
                   "oregano", "basil", "thyme", "cumin", "cinnamon", "ginger", "mustard", "lemon", "lime"}
DRINK_GROUPS = {"water_unsweetened_drinks", "fruit_juice", "sweet_drinks_juices"}
HIGH_PROT_GROUPS = {"poultry", "red_meat", "processed_meat", "fish_seafood", "eggs", "cheese", "milk_yogurt", "legumes_soy", "nuts_seeds"}

VISION_BLOCKS = {
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d518_m":  [("dinov2-b518", ["L06_cls", "L06_mean", "L09_cls", "L09_mean"])],
    "d518_l":  [("dinov2-b518", ["L12_cls", "L12_mean"])],
    "s384_s":  [("siglip-b384", ["pooler", "L12_mean"])],
    "s384_m":  [("siglip-b384", ["L09_mean", "L12_std"])],
}

BN_WEIGHTS = {
    "Q":    {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50},
    "D518": {"d518_m": 0.40, "d518_l": 0.60},
    "S384": {"s384_s": 0.65, "s384_m": 0.35},
}

LIN_TOP = {"Q": ["q_mid", "q_late"], "D518": ["d518_l"], "S384": ["s384_s"]}

PRESETS = {
    "2b":      ("Q", "D518"),
    "2b-lite": ("S384", "D518"),
    "3b":      ("Q", "S384", "D518"),
}

_MINILM_CACHE = None


def load_minilm_blocks(ids):
    global _MINILM_CACHE
    if _MINILM_CACHE is None:
        z = np.load(os.path.join(SOL_HERE, "cache", "features", "gemini_minilm_all.npz"))
        idx = {str(m): i for i, m in enumerate(z["ids"])}
        _MINILM_CACHE = (
            idx,
            np.hstack([z["gepa_txt"], z["wb_txt"], z["v1_txt"]]).astype(np.float32),
            z["items_only"].astype(np.float32),
        )
    idx, txt_all, txt_items = _MINILM_CACHE
    sel = [idx[m] for m in ids]
    return {"txt_all": txt_all[sel], "txt_items": txt_items[sel]}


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
    D2_tr, D2_va, Z_tr, Z_va = {}, {}, {}, {}
    for bk in blk_tr:
        zt, zv = norm_block(blk_tr[bk], blk_va[bk])
        Z_tr[bk], Z_va[bk] = zt, zv
        d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
        D2_tr[bk] = block_d2(zt, zt) / d_sc
        D2_va[bk] = block_d2(zv, zt) / d_sc
    return D2_tr, D2_va, Z_tr, Z_va


def mkl_rbf(D2_tr, D2_va, weights, gamma=1.0):
    wsum = sum(weights.values())
    dt = sum((w / wsum) * D2_tr[bk] for bk, w in weights.items())
    dv = sum((w / wsum) * D2_va[bk] for bk, w in weights.items())
    return np.exp(-gamma * dt), np.exp(-gamma * dv)


def mkl_poly(Z_tr, Z_va, weights, deg=2):
    wsum = sum(weights.values())
    dt = sum((w / wsum) * (Z_tr[bk] @ Z_tr[bk].T) for bk, w in weights.items())
    dv = sum((w / wsum) * (Z_va[bk] @ Z_tr[bk].T) for bk, w in weights.items())
    return (1.0 + dt) ** deg, (1.0 + dv) ** deg


def apply_dom_boost(K_tr, K_va, is_n5_tr, is_n5_va, dom_boost=1.0):
    if dom_boost <= 0:
        return K_tr, K_va
    same_tr = (is_n5_tr[:, None] == is_n5_tr[None, :]).astype(np.float64)
    same_va = (is_n5_va[:, None] == is_n5_tr[None, :]).astype(np.float64)
    return (
        K_tr * (1.0 + dom_boost * same_tr) / (1.0 + dom_boost),
        K_va * (1.0 + dom_boost * same_va) / (1.0 + dom_boost),
    )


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
# Upgraded ProteinTable (preserves raw/original_name cuts & tighter source shrinkage)
# =========================================================================
class UpgradedProteinTable:
    def __init__(self, pool_ids, src_shrink=50.0):
        b = bench()
        self.src_shrink = src_shrink
        c = b.components[b.components.meal_id.isin(set(pool_ids))].copy()
        c["key"] = c.component.map(lambda s: normalise(str(s)))
        c["raw_k"] = c.component.map(lambda s: str(s).lower().strip())
        c["orig_k"] = c.original_name.fillna("").map(lambda s: str(s).lower().strip())

        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        self.grams = g.grams.to_dict()

        self.raw_by_src, self.by_src = {}, {}
        for src in ("n5k", "january"):
            sub = {m for m in pool_ids if source_of(m) == src}
            cs = c[c.meal_id.isin(sub)]
            gs = cs.groupby("key")[["protein_g", "grams"]].sum()
            gs = gs[gs.grams > 0]
            self.by_src[src] = (gs.protein_g.to_dict(), gs.grams.to_dict())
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

        sp, sg = self.by_src[src]
        if k in sg:
            src_est = (sp[k] + self.src_shrink * base) / (sg[k] + self.src_shrink)
        else:
            sf_hit = self._sf_src_cache[src].get(k)
            if sf_hit is None and k:
                hits = [ck for ck in sg if ck and same_food(k, ck)]
                if hits:
                    sf_hit = (sum(sp[ck] for ck in hits) + self.src_shrink * base) / (sum(sg[ck] for ck in hits) + self.src_shrink)
                else:
                    sf_hit = base
                self._sf_src_cache[src][k] = sf_hit
            src_est = sf_hit if sf_hit is not None else base

        rp, rg = self.raw_by_src[src]
        if raw in rg and rg[raw] >= 20.0:
            return (rp[raw] + self.src_shrink * src_est) / (rg[raw] + self.src_shrink)
        if src == "january" and raw != k and usda_raw > 0:
            return 0.75 * src_est + 0.25 * usda_raw
        return src_est

    def total(self, ingredients, src=None):
        return sum(g * self.per_gram(n, src=src) for n, g in ingredients.items())


# =========================================================================
# Box 1B: Multimodal Exact-Loss Multi-Task Residual Net (GPU / CPU)
# =========================================================================
class MultimodalFoodNetV2(nn.Module):
    def __init__(self, block_dims, num_dim, n_grps, n_n5k, proj_dim=192, hid_dim=512, drop=0.38):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d), nn.Dropout(drop * 0.75),
                nn.Linear(d, proj_dim), nn.SiLU(), nn.LayerNorm(proj_dim),
            )
            for d in block_dims
        ])
        self.num_proj = nn.Sequential(nn.Linear(num_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.src_emb = nn.Embedding(2, 32)
        in_dim = proj_dim * len(block_dims) + 64 + 32
        self.stem = nn.Sequential(nn.Dropout(drop), nn.Linear(in_dim, hid_dim), nn.LayerNorm(hid_dim), nn.SiLU())
        self.res1 = nn.Sequential(
            nn.Dropout(drop), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim), nn.SiLU(),
            nn.Dropout(drop * 0.5), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.res2 = nn.Sequential(
            nn.Dropout(drop), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim), nn.SiLU(),
            nn.Dropout(drop * 0.5), nn.Linear(hid_dim, hid_dim), nn.LayerNorm(hid_dim),
        )
        self.src_film = nn.Embedding(2, hid_dim * 2)
        self.head_drop = nn.Dropout(0.18)

        self.head_mass = nn.Linear(hid_dim, 2)
        self.head_prot = nn.Linear(hid_dim, 3)
        self.head_grp_y = nn.Linear(hid_dim, n_grps)
        self.head_grp_g = nn.Linear(hid_dim, n_grps)
        self.head_n5_y = nn.Linear(hid_dim, n_n5k)
        self.head_n5_g = nn.Linear(hid_dim, n_n5k)
        self.head_aux = nn.Linear(hid_dim, 3)

    def forward(self, blocks, num_x, src):
        zs = [proj(b) for proj, b in zip(self.projs, blocks)]
        zs.append(self.num_proj(num_x))
        zs.append(self.src_emb(src))
        h = self.stem(torch.cat(zs, dim=-1))
        h = F.silu(h + self.res1(h))
        h = F.silu(h + self.res2(h))
        g, b = self.src_film(src).chunk(2, dim=-1)
        h = h * (1.0 + 0.15 * g) + 0.15 * b
        hd = self.head_drop(h)
        mo, po = self.head_mass(hd), self.head_prot(hd)
        return {
            "log_m": mo[:, 0], "log_m_rat": mo[:, 1],
            "prot_dir": F.softplus(po[:, 0]) * 15.0,
            "prot_dens": torch.sigmoid(po[:, 1]) * 0.55,
            "prot_resid": po[:, 2] * 10.0,
            "grp_logits": self.head_grp_y(hd),
            "grp_shares": F.softmax(self.head_grp_g(hd), dim=-1),
            "n5_logits": self.head_n5_y(hd),
            "n5_log_g": self.head_n5_g(hd),
            "aux": self.head_aux(hd),
        }


def fit_predict_gpu_mt(
    blk_tr_list, blk_te_list, num_tr, num_te,
    src_tr, src_te, ym_tr, yp_tr, gm_tr, gm_te, p_anc_tr, p_anc_te,
    Y_grp_tr, G_grp_tr, Y_n5_tr, G_n5_tr, is_n5_tr, aux_tr,
    seeds=(0, 1, 2), epochs=48, batch_size=128, lr=1.5e-3, wd=4e-2, drop=0.38,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Ztr_list, Zte_list = [], []
    for bt, bv in zip(blk_tr_list, blk_te_list):
        mu = bt.mean(0, keepdims=True)
        sd = bt.std(0, keepdims=True) + 1e-6
        Ztr_list.append(torch.tensor(np.clip((bt - mu) / sd, -8.0, 8.0), dtype=torch.float32, device=device))
        Zte_list.append(torch.tensor(np.clip((bv - mu) / sd, -8.0, 8.0), dtype=torch.float32, device=device))

    sc_num = StandardScaler().fit(num_tr)
    t_num_tr = torch.tensor(np.clip(sc_num.transform(num_tr), -8.0, 8.0), dtype=torch.float32, device=device)
    t_num_te = torch.tensor(np.clip(sc_num.transform(num_te), -8.0, 8.0), dtype=torch.float32, device=device)

    block_dims = [b.shape[1] for b in blk_tr_list]
    n_tr, n_te = len(ym_tr), len(gm_te)
    n_grps, n_n5k = Y_grp_tr.shape[1], Y_n5_tr.shape[1]

    t_src_tr = torch.tensor(src_tr, dtype=torch.long, device=device)
    t_src_te = torch.tensor(src_te, dtype=torch.long, device=device)
    t_ym = torch.tensor(ym_tr, dtype=torch.float32, device=device)
    t_yp = torch.tensor(yp_tr, dtype=torch.float32, device=device)
    t_gm = torch.tensor(gm_tr, dtype=torch.float32, device=device)
    t_panc = torch.tensor(p_anc_tr, dtype=torch.float32, device=device)
    t_yg = torch.tensor(Y_grp_tr, dtype=torch.float32, device=device)
    t_gg = torch.tensor(G_grp_tr, dtype=torch.float32, device=device)
    t_yn5 = torch.tensor(Y_n5_tr, dtype=torch.float32, device=device)
    t_gn5 = torch.tensor(G_n5_tr, dtype=torch.float32, device=device)
    t_isn5 = torch.tensor(is_n5_tr, dtype=torch.bool, device=device)

    aux_mu, aux_sd = aux_tr.mean(0, keepdims=True), aux_tr.std(0, keepdims=True) + 1e-6
    t_aux = torch.tensor((aux_tr - aux_mu) / aux_sd, dtype=torch.float32, device=device)

    p_grp_prior = np.clip(Y_grp_tr.mean(0), 1e-3, 1 - 1e-3)
    b_grp_init = np.log(p_grp_prior / (1.0 - p_grp_prior))
    p_n5_prior = np.clip(Y_n5_tr[is_n5_tr].mean(0), 1e-4, 1 - 1e-4)
    b_n5_init = np.log(p_n5_prior / (1.0 - p_n5_prior))
    g_n5_init = np.zeros(n_n5k, dtype=np.float32)
    for j in range(n_n5k):
        pos = is_n5_tr & (Y_n5_tr[:, j] > 0.5)
        g_n5_init[j] = float(np.log(np.maximum(G_n5_tr[pos, j], 0.5)).mean()) if pos.any() else 3.0

    m_sc_n5 = float(ym_tr[is_n5_tr].mean())
    m_sc_ja = float(ym_tr[~is_n5_tr].mean()) if (~is_n5_tr).any() else m_sc_n5

    acc = {
        "mass_dir": np.zeros(n_te, dtype=np.float64), "mass_rat": np.zeros(n_te, dtype=np.float64),
        "prot_dir": np.zeros(n_te, dtype=np.float64), "prot_dens": np.zeros(n_te, dtype=np.float64),
        "prot_res": np.zeros(n_te, dtype=np.float64),
        "P_grp": np.zeros((n_te, n_grps), dtype=np.float64), "G_grp": np.zeros((n_te, n_grps), dtype=np.float64),
        "P_n5": np.zeros((n_te, n_n5k), dtype=np.float64), "G_n5": np.zeros((n_te, n_n5k), dtype=np.float64),
    }

    for s in seeds:
        torch.manual_seed(s)
        net = MultimodalFoodNetV2(block_dims, num_tr.shape[1], n_grps, n_n5k, proj_dim=192, hid_dim=512, drop=drop).to(device)
        with torch.no_grad():
            net.head_mass.bias[0].fill_(float(np.log(np.median(ym_tr))))
            net.head_mass.bias[1].fill_(0.0)
            net.head_prot.bias[2].fill_(0.0)
            net.head_grp_y.bias.copy_(torch.tensor(b_grp_init, dtype=torch.float32, device=device))
            net.head_n5_y.bias.copy_(torch.tensor(b_n5_init, dtype=torch.float32, device=device))
            net.head_n5_g.bias.copy_(torch.tensor(g_n5_init, dtype=torch.float32, device=device))

        ema = copy.deepcopy(net).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        step = 0
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, batch_size):
                idx = perm[i:i + batch_size]
                if len(idx) < 8:
                    continue
                step += 1
                blks_b = [z[idx] + 0.05 * torch.randn_like(z[idx]) for z in Ztr_list]
                num_b = t_num_tr[idx] + 0.03 * torch.randn_like(t_num_tr[idx])
                src_b = t_src_tr[idx]
                out = net(blks_b, num_b, src_b)

                ym_b, yp_b, gm_b, panc_b = t_ym[idx], t_yp[idx], t_gm[idx], t_panc[idx]
                isn5_b = t_isn5[idx]
                sw = torch.where(src_b == 1, torch.full_like(ym_b, 1.5), torch.ones_like(ym_b))
                m_norm = torch.where(src_b == 0, torch.full_like(ym_b, m_sc_n5), torch.full_like(ym_b, m_sc_ja))

                m_dir = torch.exp(out["log_m"].clamp(1.0, 8.0))
                m_rat = gm_b * torch.exp(out["log_m_rat"].clamp(-2.0, 2.0))
                l_mass = (
                    (sw * torch.abs(m_dir - ym_b) / m_norm).mean()
                    + 0.35 * (sw * F.smooth_l1_loss(out["log_m"], torch.log(ym_b.clamp(min=2.0)), reduction="none")).mean()
                    + 0.90 * (sw * torch.abs(m_rat - ym_b) / m_norm).mean()
                )
                p_dxm = out["prot_dens"] * m_dir.detach()
                p_res = (panc_b + out["prot_resid"]).clamp(min=0.0)
                l_prot = (
                    (sw * torch.abs(out["prot_dir"] - yp_b)).mean() / 14.0
                    + 0.5 * (sw * torch.abs(p_dxm - yp_b)).mean() / 14.0
                    + 1.1 * (sw * torch.abs(p_res - yp_b)).mean() / 14.0
                )
                l_grp = (sw[:, None] * F.binary_cross_entropy_with_logits(out["grp_logits"], t_yg[idx], reduction="none")).mean() * 3.0 \
                      + (sw[:, None] * torch.abs(out["grp_shares"] - t_gg[idx])).mean() * 6.0

                if isn5_b.any():
                    l_n5_y = F.binary_cross_entropy_with_logits(out["n5_logits"][isn5_b], t_yn5[idx][isn5_b]) * 30.0
                    pm = t_yn5[idx][isn5_b] > 0.5
                    l_n5_g = F.smooth_l1_loss(out["n5_log_g"][isn5_b][pm], torch.log(t_gn5[idx][isn5_b][pm].clamp(min=0.5))) * 0.6 if pm.any() else 0.0
                else:
                    l_n5_y = l_n5_g = 0.0

                loss = l_mass + l_prot + l_grp + l_n5_y + l_n5_g + F.smooth_l1_loss(out["aux"], t_aux[idx]) * 0.25
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()

                if step % 3 == 0:
                    decay = min(0.96, (1 + step // 3) / (8 + step // 3))
                    with torch.no_grad():
                        for pe, pm_ in zip(ema.parameters(), net.parameters()):
                            pe.data.mul_(decay).add_(pm_.data, alpha=1.0 - decay)
            sched.step()

        ema.eval()
        with torch.no_grad():
            o = ema(Zte_list, t_num_te, t_src_te)
            acc["mass_dir"] += np.exp(np.clip(o["log_m"].cpu().numpy(), 1.0, 8.0))
            acc["mass_rat"] += gm_te * np.exp(np.clip(o["log_m_rat"].cpu().numpy(), -2.0, 2.0))
            acc["prot_dir"] += o["prot_dir"].cpu().numpy()
            acc["prot_dens"] += o["prot_dens"].cpu().numpy()
            acc["prot_res"] += np.clip(p_anc_te + o["prot_resid"].cpu().numpy(), 0.0, 300.0)
            acc["P_grp"] += torch.sigmoid(o["grp_logits"]).cpu().numpy()
            acc["G_grp"] += o["grp_shares"].cpu().numpy()
            acc["P_n5"] += torch.sigmoid(o["n5_logits"]).cpu().numpy()
            acc["G_n5"] += np.exp(np.clip(o["n5_log_g"].cpu().numpy(), -0.7, 6.9))

    for k in acc:
        acc[k] = (acc[k] / len(seeds)).astype(np.float32)
    return acc


# =========================================================================
# January 3-prompt clustering & candidate featurization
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
                cl["norms"].add(nn); cl["raws"].append((p, rn, nn, gr))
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


def featurize_jan_cands(ids, meal_clusters, meal_tp, visP, vis_vocab_norm, Pgv, Pgm, Ggm, Pgg, g2i, stats, gem):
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
            gi_g = g2i.get(grp, -1)

            # Composite-vs-component & same-group conflict features within meal
            sgc = 0; sgmv = 0.0; sgsg = 0.0; is_sub = 0.0; is_sup = 0.0; mjac = 0.0
            for oj, oc in enumerate(cls):
                if oj == ci:
                    continue
                if oc["group"] == grp and grp != UNMAPPED:
                    sgc += 1; sgmv = max(sgmv, float(len(oc["g"]))); sgsg += mean_gs[oj]
                ow = set(oc["norm"].split())
                if words and ow and (words & ow):
                    mjac = max(mjac, len(words & ow) / len(words | ow))
                    if words < ow: is_sub = 1.0
                    elif ow < words: is_sup = 1.0

            jf = stats["jan_freq"].get(nn, 0) / stats["n_jan"]
            af = stats["all_freq"].get(nn, 0) / stats["n_all"]
            g_std = float(np.std(gs_pos) / (np.mean(gs_pos) + 1.0)) if len(gs_pos) >= 2 else 0.5
            r = {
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
                "vis_in": 1.0 if vi is not None else 0.0,
                "vp_mm": float(visP[idx_m, vi]) if vi is not None else 0.0,
                "pg_vis": float(Pgv[idx_m, gi_g]) if gi_g >= 0 else 0.0,
                "pg_mm": float(Pgm[idx_m, gi_g]) if gi_g >= 0 else 0.0,
                "gg_mm": float(Ggm[idx_m, gi_g]) if gi_g >= 0 else 0.0,
                "sgc": float(sgc), "sgmv": sgmv, "sgrg": mean_gs[ci] / max(sgsg + mean_gs[ci], 1.0),
                "is_sub": is_sub, "is_sup": is_sup, "mjac": mjac, "n_words": float(len(words)),
            }
            if Pgg is not None:
                r["pg_gpu"] = float(Pgg[idx_m, gi_g]) if gi_g >= 0 else 0.0
            rows.append(r)
            y_list.append(tp)
            meta.append((m, ci, c))
    return pd.DataFrame(rows), np.array(y_list, dtype=np.int32), meta


# =========================================================================
# MAIN UNIFIED PIPELINE v3: build(pool, test)
# =========================================================================
def build(pool, test, backbones="2b", use_gpu_mt=True, seed=0):
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    gem = load_all_gemini()
    bns = PRESETS[backbones] if isinstance(backbones, str) else tuple(backbones)

    # Equal weight across chosen vision backbones + 28% frozen MiniLM Gemini-Text
    w_vis = {}
    for bn in bns:
        for bk, val in BN_WEIGHTS[bn].items():
            w_vis[bk] = val / len(bns)
    w_mm = {bk: val * 0.72 for bk, val in w_vis.items()}
    w_mm["txt_all"] = 0.65 * 0.28
    w_mm["txt_items"] = 0.35 * 0.28
    all_bks = list(w_mm.keys())

    # Load vision blocks + MiniLM text blocks
    blk_tr = {bk: load_features_matrix(VISION_BLOCKS[bk], pool) for bk in w_vis}
    blk_te = {bk: load_features_matrix(VISION_BLOCKS[bk], test) for bk in w_vis}
    blk_tr.update(load_minilm_blocks(pool))
    blk_te.update(load_minilm_blocks(test))
    D2_tr, D2_te, Z_tr, Z_te = precompute_block_kernels(blk_tr, blk_te)

    is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
    is_n5_te = np.array([source_of(m) == "n5k" for m in test])
    src_tr, src_te = (~is_n5_tr).astype(np.int64), (~is_n5_te).astype(np.int64)
    n5_pi = [i for i, f in enumerate(is_n5_tr) if f]
    ja_pi = [i for i, f in enumerate(is_n5_tr) if not f]
    n5_ti = [i for i, f in enumerate(is_n5_te) if f]
    ja_ti = [i for i, f in enumerate(is_n5_te) if not f]
    n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
    n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

    table = UpgradedProteinTable(pool, src_shrink=50.0)

    # Shared 25 food groups (built strictly from pool!)
    all_groups = sorted({g for m in pool for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    n_grps = len(all_groups)
    Y_grp_tr = np.zeros((len(pool), n_grps), dtype=np.float64)
    G_grp_tr = np.zeros((len(pool), n_grps), dtype=np.float64)
    for i, m in enumerate(pool):
        tot = max(float(b.meals.loc[m, "total_mass_g"]), 1.0)
        for nm, gr in sc.truth[m]:
            if nm and mapper(nm) in g2i:
                Y_grp_tr[i, g2i[mapper(nm)]] = 1.0
                G_grp_tr[i, g2i[mapper(nm)]] += gr / tot

    def gem_summary(ids):
        m_med, p_lk, p_dir = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
        num_rows = []
        for i, m in enumerate(ids):
            src = source_of(m)
            ms, lks, dirs, ns, kcals = [], [], [], [], []
            bev_g = 0.0
            for p in PROMPTS:
                gd, d = gem[p].get(m, ({}, None))
                mp = max(float(sum(gd.values())), 10.0)
                lk = float(table.total(gd, src=src))
                ms.append(mp); lks.append(lk); dirs.append(float(d) if d is not None else lk); ns.append(float(len(gd)))
                kc = 0.0
                for k, v in gd.items():
                    if mapper(k) in DRINK_GROUPS:
                        bev_g += v / 3.0
                    kc += v * usda_nutrients_per_gram(k)[0]
                kcals.append(kc)
            m_med[i], p_lk[i], p_dir[i] = np.median(ms), np.median(lks), np.median(dirs)
            lm = [np.log(x) for x in ms]
            num_rows.append([
                lm[0], lm[1], lm[2], float(np.median(lm)), float(np.std(lm)),
                np.log1p(p_dir[i]), np.log1p(p_lk[i]), np.log1p(0.5 * p_dir[i] + 0.5 * p_lk[i]),
                (p_dir[i] + 1.0) / (p_lk[i] + 1.0), float(np.median(ns)), float(bev_g > 20.0), np.log1p(np.mean(kcals)),
            ])
        return m_med, p_lk, p_dir, np.array(num_rows, dtype=np.float32)

    gm_tr, gpl_tr, gpd_tr, num_tr = gem_summary(pool)
    gm_te, gpl_te, gpd_te, num_te = gem_summary(test)
    p_anc_tr, p_anc_te = 0.5 * gpl_tr + 0.5 * gpd_tr, 0.5 * gpl_te + 0.5 * gpd_te

    # =====================================================================
    # BOX 1: UNIFIED MULTIMODAL KERNEL + EXACT-LOSS MULTIMODAL RESIDUAL NET
    # =====================================================================
    ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
    yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
    yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
    aux_tr = np.column_stack([
        np.log1p(np.maximum(b.meals.loc[pool, "energy_kcal"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[pool, "carb_g"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[pool, "fat_g"].values, 0.0)),
    ]).astype(np.float32)
    log_m_rat = np.log(np.maximum(ym_pool, 5.0) / np.maximum(gm_tr, 10.0))

    T_all = np.column_stack([
        np.log1p(ym_pool), np.sqrt(ym_pool), log_m_rat,
        np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0.0)), yp_pool, yd_pool,
        yp_pool - p_anc_tr, np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(p_anc_tr, 0.0) + 5.0)),
        aux_tr[:, 0], aux_tr[:, 2],
        Y_grp_tr, G_grp_tr,
    ])
    K_vis_tr, K_vis_te = apply_dom_boost(*mkl_rbf(D2_tr, D2_te, w_vis, 1.0), is_n5_tr, is_n5_te, 1.0)
    K_mm_tr, K_mm_te = apply_dom_boost(*mkl_rbf(D2_tr, D2_te, w_mm, 1.0), is_n5_tr, is_n5_te, 1.0)
    K_p2_tr, K_p2_te = mkl_poly(Z_tr, Z_te, w_mm, 2)

    lo_vis, pr_vis = solve_kr_loocv(K_vis_tr, K_vis_te, T_all)
    lo_mm, pr_mm = solve_kr_loocv(K_mm_tr, K_mm_te, T_all)
    lo_p2, pr_p2 = solve_kr_loocv(K_p2_tr, K_p2_te, T_all[:, :11])

    P_grp_vis_tr, P_grp_vis_te = np.clip(lo_vis[:, 11:11 + n_grps], 0, 1), np.clip(pr_vis[:, 11:11 + n_grps], 0, 1)
    P_grp_mm_tr, P_grp_mm_te = np.clip(lo_mm[:, 11:11 + n_grps], 0, 1), np.clip(pr_mm[:, 11:11 + n_grps], 0, 1)
    G_grp_mm_tr, G_grp_mm_te = np.clip(lo_mm[:, 11 + n_grps:], 0, 1), np.clip(pr_mm[:, 11 + n_grps:], 0, 1)

    t_n5 = H.Targets(b, n5_pool, k=215)
    Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
    K5 = len(t_n5.vocab)

    gpu_tr = gpu_te = None
    if use_gpu_mt:
        Y5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
        G5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
        for li, gi in enumerate(n5_pi):
            Y5_full_tr[gi] = Y_5[li]; G5_full_tr[gi] = G_5[li]
        blk_list_tr = [blk_tr[k] for k in all_bks]
        blk_list_te = [blk_te[k] for k in all_bks]
        gpu_te = fit_predict_gpu_mt(
            blk_list_tr, blk_list_te, num_tr, num_te, src_tr, src_te,
            ym_pool.astype(np.float32), yp_pool.astype(np.float32),
            gm_tr.astype(np.float32), gm_te.astype(np.float32),
            p_anc_tr.astype(np.float32), p_anc_te.astype(np.float32),
            Y_grp_tr.astype(np.float32), G_grp_tr.astype(np.float32),
            Y5_full_tr, G5_full_tr, is_n5_tr, aux_tr,
            seeds=(seed * 5, seed * 5 + 1, seed * 5 + 2), epochs=48, batch_size=128,
        )
        gpu_tr = {k: np.zeros((len(pool),) + v.shape[1:], dtype=np.float32) for k, v in gpu_te.items()}
        for fi_g, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=33 + seed).split(pool)):
            sub_g = fit_predict_gpu_mt(
                [arr[itr] for arr in blk_list_tr], [arr[iva] for arr in blk_list_tr],
                num_tr[itr], num_tr[iva], src_tr[itr], src_tr[iva],
                ym_pool[itr].astype(np.float32), yp_pool[itr].astype(np.float32),
                gm_tr[itr].astype(np.float32), gm_tr[iva].astype(np.float32),
                p_anc_tr[itr].astype(np.float32), p_anc_tr[iva].astype(np.float32),
                Y_grp_tr[itr].astype(np.float32), G_grp_tr[itr].astype(np.float32),
                Y5_full_tr[itr], G5_full_tr[itr], is_n5_tr[itr], aux_tr[itr],
                seeds=(seed * 10 + fi_g * 2, seed * 10 + fi_g * 2 + 1), epochs=42, batch_size=128,
            )
            for k in gpu_tr:
                gpu_tr[k][iva] = sub_g[k]

    ing_pool, ing_test = {}, {}
    mass_pool, mass_test = np.zeros(len(pool)), np.zeros(len(test))
    sp_pool, sp_test = np.zeros(len(pool)), np.zeros(len(test))
    shp_pool, shp_test = np.zeros(len(pool)), np.zeros(len(test))

    # =====================================================================
    # BOX 2A: TASK 1 — n5k (cafeteria)
    # =====================================================================
    if n5_pool and n5_test:
        grps_5 = [mapper(v) for v in t_n5.vocab]
        ppg_5 = np.array([table.per_gram(v, src="n5k") for v in t_n5.vocab])
        is_hp_5 = np.array([1.0 if g in HIGH_PROT_GROUPS else 0.0 for g in grps_5])
        grp_idx_5 = np.array([g2i.get(g, -1) for g in grps_5])

        D2_5_tr, D2_5_te, Z_5_tr, Z_5_te = precompute_block_kernels(
            {bk: blk_tr[bk][n5_pi] for bk in all_bks},
            {bk: blk_te[bk][n5_ti] for bk in all_bks},
        )
        log_mr5 = np.log(np.maximum(M_5, 5.0) / np.maximum(gm_tr[n5_pi], 10.0))
        T_5 = np.hstack([Y_5, np.log1p(M_5)[:, None], np.sqrt(M_5)[:, None], log_mr5[:, None]])

        K5_v10_tr, K5_v10_te = mkl_rbf(D2_5_tr, D2_5_te, w_vis, 1.0)
        lo_v10, pr_v10 = solve_kr_loocv(K5_v10_tr, K5_v10_te, T_5)
        lo_v06, pr_v06 = solve_kr_loocv(*mkl_rbf(D2_5_tr, D2_5_te, w_vis, 0.6), T_5)
        lo_mm5, pr_mm5 = solve_kr_loocv(*mkl_rbf(D2_5_tr, D2_5_te, w_mm, 1.0), T_5)
        lo_p25, pr_p25 = solve_kr_loocv(*mkl_poly(Z_5_tr, Z_5_te, w_vis, 2), T_5)

        lin_bks = [bk for bn in bns for bk in LIN_TOP[bn]]
        ml5 = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(
            np.hstack([blk_tr[bk][n5_pi] for bk in lin_bks]), T_5)
        lo_l5, pr_l5 = ml5.loo_pred_, ml5.predict(np.hstack([blk_te[bk][n5_ti] for bk in lin_bks]))

        s1_P_kr_tr = {"v10": lo_v10[:, :K5], "v06": lo_v06[:, :K5], "mm": lo_mm5[:, :K5], "p2": lo_p25[:, :K5], "lin": lo_l5[:, :K5]}
        s1_P_kr_te = {"v10": pr_v10[:, :K5], "v06": pr_v06[:, :K5], "mm": pr_mm5[:, :K5], "p2": pr_p25[:, :K5], "lin": pr_l5[:, :K5]}
        P1_tr = np.clip(np.mean(list(s1_P_kr_tr.values()), axis=0), 0, 1)
        P1_te = np.clip(np.mean(list(s1_P_kr_te.values()), axis=0), 0, 1)
        s1_P_tr = {**s1_P_kr_tr, **({"gpu": gpu_tr["P_n5"][n5_pi]} if use_gpu_mt else {})}
        s1_P_te = {**s1_P_kr_te, **({"gpu": gpu_te["P_n5"][n5_ti]} if use_gpu_mt else {})}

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
            s1_M_tr["gpu_d"], s1_M_te["gpu_d"] = gpu_tr["mass_dir"][n5_pi], gpu_te["mass_dir"][n5_ti]
            s1_M_tr["gpu_r"], s1_M_te["gpu_r"] = gpu_tr["mass_rat"][n5_pi], gpu_te["mass_rat"][n5_ti]

        cond_G_tr, cond_G_te = fit_cond_grams_exact_loo(K5_v10_tr, K5_v10_te, Y_5, G_5)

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
        Mp_tr, Gp_tr, C_tr = fast_mention_features(gem, n5_pool, t_n5.vocab, PROMPTS)
        Mp_te, Gp_te, C_te = fast_mention_features(gem, n5_test, t_n5.vocab, PROMPTS)

        Xco_tr, Xco_te = np.hstack([P1_tr, C_tr / 3.0]), np.hstack([P1_te, C_te / 3.0])
        m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
        P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
        m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
        P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)

        # Clean 2-model L1 mass (QR_raw + QR_log)
        def mk_m5(s1_M, P_bl, C_m, cG, ids):
            rows = []
            for i, m in enumerate(ids):
                ms = [float(sum(gem[p].get(m, ({}, None))[0].values())) for p in PROMPTS]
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
                {p: Mp_tr[p][iva] for p in PROMPTS}, {p: Gp_tr[p][iva] for p in PROMPTS},
                C_tr[iva], lf, gp, gr, M5_oof[iva], P_grp_mm_tr[n5_pi][iva],
            )))
        Xf_tr = np.vstack([c[1] for c in chunks])
        yf_tr = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for c in chunks])
        lf, gp, gr = item_stats(Y_5, C_tr)
        Xf_te = mk_fuser(s1_P_te, P1_te, P_cl_te, P_cr_te, Mp_te, Gp_te, C_te, lf, gp, gr, M5_te_hat, P_grp_mm_te[n5_ti])

        sf = StandardScaler().fit(Xf_tr)
        p_lr_te = LogisticRegression(C=0.4, max_iter=250).fit(sf.transform(Xf_tr), yf_tr).predict_proba(sf.transform(Xf_te))[:, 1].reshape(len(n5_test), K5)
        p_hgb_te = np.mean([
            HistGradientBoostingClassifier(
                max_iter=320, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 50 + lv
            ).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1].reshape(len(n5_test), K5)
            for lv in (25, 39)
        ], axis=0)
        P5_te = 0.25 * p_lr_te + 0.75 * p_hgb_te

        P5_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
        for ci, (iva, Xsub) in enumerate(chunks):
            Xo = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
            yo = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
            si = StandardScaler().fit(Xo)
            pl_i = LogisticRegression(C=0.4, max_iter=200).fit(si.transform(Xo), yo).predict_proba(si.transform(Xsub))[:, 1].reshape(len(iva), K5)
            ph_i = HistGradientBoostingClassifier(
                max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
                l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 20 + ci
            ).fit(Xo, yo).predict_proba(Xsub)[:, 1].reshape(len(iva), K5)
            P5_oof[iva] = 0.25 * pl_i + 0.75 * ph_i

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
    # BOX 2B: TASK 1 — january (everyday meals)
    # =====================================================================
    if ja_pool and ja_test:
        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}
        lo_jv, pr_jv = solve_kr_loocv(K_mm_tr, K_mm_te[ja_ti], Y_vis_all)
        visP_tr, visP_te = np.clip(lo_jv[ja_pi], 0, 1), np.clip(pr_jv, 0, 1)

        comps_tr = b.components[b.components.component != "deprecated"]
        jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(set(ja_pool))].component)
        meal_clusters, meal_tp = {}, {}
        for m in ja_pool:
            cls, _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)
            meal_clusters[m] = cls
            true_names = [n for n, _ in sc.truth[m] if n]
            mp_m = {pn for _, pn in matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))}
            meal_tp[m] = [1 if (c["norm"] in mp_m or any(nn in mp_m for nn in c["norms"])) else 0 for c in cls]
        for m in ja_test:
            meal_clusters[m], _ = cluster_meal_prompts(gem, m, mapper, jan_freq_full)

        X_c_parts, y_c_parts, meta_tr_all, f_row = [], [], [], []
        kf_j = KFold(5, shuffle=True, random_state=100 + seed)
        for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
            in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
            st = compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
            iva_g = [ja_pi[j] for j in iva]
            Xf, yf, mf = featurize_jan_cands(in_va, meal_clusters, meal_tp, visP_tr[iva], vis_vocab_norm,
                                             P_grp_vis_tr[iva_g], P_grp_mm_tr[iva_g], G_grp_mm_tr[iva_g],
                                             gpu_tr["P_grp"][iva_g] if use_gpu_mt else None, g2i, st, gem)
            X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf); f_row.extend([fi_j] * len(Xf))
        X_c_tr = pd.concat(X_c_parts, ignore_index=True)
        y_c_tr = np.concatenate(y_c_parts)
        f_row = np.array(f_row)
        st_f = compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
        X_c_te, _, meta_te = featurize_jan_cands(ja_test, meal_clusters, None, visP_te, vis_vocab_norm,
                                                 P_grp_vis_te[ja_ti], P_grp_mm_te[ja_ti], G_grp_mm_te[ja_ti],
                                                 gpu_te["P_grp"][ja_ti] if use_gpu_mt else None, g2i, st_f, gem)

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

        def mk_mj(ids, gidxs, lo_v, lo_m, lo_p, gm_a, gpu_d=None):
            rows = []
            for m, gi in zip(ids, gidxs):
                ms = [max(float(sum(gem[p].get(m, ({}, None))[0].values())), 1.0) for p in PROMPTS]
                lms = [np.log(x) for x in ms]
                vm_v, vm_m = max(float(np.expm1(lo_v[gi, 0])), 1.0), max(float(np.expm1(lo_m[gi, 0])), 1.0)
                vm_s, vm_p = max(float(max(lo_m[gi, 1], 0) ** 2), 1.0), max(float(np.expm1(lo_p[gi, 0])), 1.0)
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
                keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=1.0, min_items=1, temp_bias=0.45)
                shs = np.array([float(np.exp(np.mean([np.log(max(v, 1e-4)) for v in c["share"].values()]))) for c in items])
                sel = shs[keep]
                oi[m] = {items[k]["name"]: round(float(sh * tot / max(float(sel.sum()), 1e-6)), 1) for k, sh in zip(keep, sel)}
                eg = probs * shs
                eg = eg * (tot / max(float(eg.sum()), 1e-6))
                ppg_c = np.array([table.per_gram(c["name"], src="january") for c in items])
                hp_c = np.array([1.0 if c["group"] in HIGH_PROT_GROUPS else 0.0 for c in items])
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
    anc_tr, anc_te = 0.5 * sp_pool + 0.5 * t1_lk_pool, 0.5 * sp_test + 0.5 * t1_lk_test
    lo_pres, pr_pres = solve_kr_loocv(K_mm_tr, K_mm_te, np.column_stack([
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
            src = source_of(m); is_j = float(src == "january"); mh = max(float(m_arr[i]), 5.0)
            t1_ing = ing_d.get(m, {})
            t1_lk = float(table.total(t1_ing, src=src))
            t1_usda = float(sum(g * usda_protein_per_gram(n) for n, g in t1_ing.items()))
            t1_hp = float(sum(g * table.per_gram(n, src=src) for n, g in t1_ing.items() if mapper(n) in HIGH_PROT_GROUPS))
            grp_prot_est = float((Ggrp[i] * grp_ppg).sum() * mh)
            dirs, lks, lrs, usdas, masses = [], [], [], [], []
            for p in PROMPTS:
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
            # Base features (0..n_base-1) have ZERO constant/duplicate interaction columns for per-source QR50!
            r = [
                mh, np.log(mh), t1_lk, float(sp_arr[i]), float(shp_arr[i]), t1_hp, t1_lk / mh,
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
            ]
            if gpu_d is not None:
                gp1, gp2, gp3 = float(gpu_d["prot_dir"][i]), float(gpu_d["prot_dens"][i]) * mh, float(gpu_d["prot_res"][i])
                r.extend([gp1, gp2, gp3])
            n_base = len(r)
            # Joint-model source indicator & interactions appended at the end (excluded from per-source QR50!)
            r.extend([is_j, is_j * float(np.median(dirs)), is_j * t1_lk, is_j * float(sp_arr[i]), is_j * pr_add[i], is_j * p_mm_add])
            if gpu_d is not None:
                r.extend([is_j * gp1, is_j * gp3])
            rows.append(r)
        return np.array(rows, dtype=np.float64), n_base

    Xpt, n_base = build_prot_X(pool, lo_vis, lo_mm, lo_p2, ing_pool, mass_pool, sp_pool, shp_pool, G_grp_mm_tr, p_anc_tr, p_res_add_tr, p_res_mul_tr, gpu_tr)
    Xpv, _ = build_prot_X(test, pr_vis, pr_mm, pr_p2, ing_test, mass_test, sp_test, shp_test, G_grp_mm_te, p_anc_te, p_res_add_te, p_res_mul_te, gpu_te)

    MODEL_NAMES = ["hgb_j", "q50_s", "kr_j"]

    def fit_prot_3(Xtr, ytr, n5t, Xva, n5v, s=0):
        p_hgb = np.mean([
            np.clip(HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=380, learning_rate=0.03,
                max_leaf_nodes=lv, min_samples_leaf=22, l2_regularization=3.0,
                max_features=0.75, random_state=s * 50 + lv
            ).fit(Xtr, ytr).predict(Xva), 0, None)
            for lv in (10, 18)
        ], axis=0)
        # Per-source QR50 uses ONLY non-collinear base columns (0..n_base)!
        p_q50 = np.zeros(len(Xva))
        for mtr, mva, qa in [(n5t, n5v, 0.02), (~n5t, ~n5v, 0.04)]:
            if not mva.any() or not mtr.any():
                continue
            sc_s = StandardScaler().fit(Xtr[mtr, :n_base])
            p_q50[mva] = np.clip(QuantileRegressor(quantile=0.5, alpha=qa, solver="highs").fit(
                np.clip(sc_s.transform(Xtr[mtr, :n_base]), -8, 8), ytr[mtr]).predict(
                np.clip(sc_s.transform(Xva[mva, :n_base]), -8, 8)), 0, None)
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

    w5 = opt_w3(oof3[is_n5_tr], yp_pool[is_n5_tr]) if is_n5_tr.any() else np.ones(3) / 3
    wj = opt_w3(oof3[~is_n5_tr], yp_pool[~is_n5_tr]) if (~is_n5_tr).any() else w5
    te3 = fit_prot_3(Xpt, yp_pool, is_n5_tr, Xpv, is_n5_te, s=99)
    p_hat = np.where(is_n5_te, te3 @ w5, te3 @ wj)

    build.last_weights = {"n5k": dict(zip(MODEL_NAMES, np.round(w5, 3))),
                          "january": dict(zip(MODEL_NAMES, np.round(wj, 3)))}
    return ing_test, dict(zip(test, np.round(np.clip(p_hat, 0, None), 1)))


def run_cv(backbones="2b", use_gpu_mt=True):
    tag = f"pipeline_v3_{backbones}" + ("" if use_gpu_mt else "_nogpu")
    print(f"=== PIPELINE v3 ({tag}): 5-FOLD STRATIFIED CV ON `fit` (2,340 meals) ===", flush=True)
    res, _, _ = eval_cv(lambda tr, va, seed=0: build(tr, va, backbones=backbones, use_gpu_mt=use_gpu_mt, seed=seed),
                        tag, f"v3 simplified backbones={backbones} gpu_mt={use_gpu_mt}")
    return res


def run_heldout(backbones="2b", use_gpu_mt=True):
    tag = f"pipeline_v3_{backbones}" + ("" if use_gpu_mt else "_nogpu")
    print(f"=== CLEAN UNTOUCHED LOCAL TEST ({tag}): train on `fit` (2,340) -> test ONCE on `heldout` (583) ===", flush=True)
    t0 = time.time()
    pool, test = get_fit_ids(), get_heldout_ids()
    ing, prot = build(pool, test, backbones=backbones, use_gpu_mt=use_gpu_mt, seed=0)
    elapsed = time.time() - t0
    res = score_predictions(test, ing, prot)
    print_summary(f"{tag} HELD-OUT TEST (n=583)", res, elapsed)
    print("  Protein L1 blend weights:", build.last_weights, flush=True)

    d = os.path.join(RUNS, f"stack_dev_v3_{backbones}")
    os.makedirs(d, exist_ok=True)
    csv_p = os.path.join(d, "heldout_predictions.csv")
    pd.DataFrame({
        "meal_id": test, "source": [source_of(m) for m in test],
        "ingredients": [json.dumps(ing[m]) for m in test],
        "carb_g": "", "protein_g": [prot[m] for m in test], "hei_fg": "",
    }).to_csv(csv_p, index=False)
    print("  Saved heldout predictions ->", csv_p, flush=True)
    return res


def run_final(backbones="2b", use_gpu_mt=True, out_dir="stack_final"):
    tag = f"pipeline_v3_{backbones}" + ("" if use_gpu_mt else "_nogpu")
    print(f"=== FINAL SUBMISSION ({tag}): train on ALL 2,923 training meals -> predict 974 val meals ===", flush=True)
    t0 = time.time()
    b = bench()
    pool, test = list(b.meals.index), validation_ids()
    ing, prot = build(pool, test, backbones=backbones, use_gpu_mt=use_gpu_mt, seed=0)
    elapsed = time.time() - t0
    print(f"  Finished fit+predict in {elapsed:.1f}s", flush=True)
    print("  Protein L1 blend weights:", build.last_weights, flush=True)

    d = os.path.join(RUNS, out_dir)
    if out_dir == "stack_final":
        bak = os.path.join(RUNS, "stack_final_v2_backup")
        if os.path.exists(d) and not os.path.exists(bak):
            shutil.copytree(d, bak)
            print("  Backed up v2 submission ->", bak, flush=True)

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
        "pipeline": tag,
        "backbones": list(PRESETS[backbones]),
        "text_encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "gpu_mt": use_gpu_mt,
        "prompts": list(PROMPTS),
        "protein_weights": build.last_weights,
        "elapsed_s": round(elapsed, 1),
    }
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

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


def run_final_test(backbones="2b", use_gpu_mt=True, out_dir="stack_final_test"):
    """Class test (09.12): train on ALL training meals, predict validation + 522 class-test photos
    in one go, and fill class_test/validation_and_test_template.csv (keeps validation scores on
    the leaderboard). Class-test photos go down the 'january' path (see common.source_of)."""
    tag = f"pipeline_v3_{backbones}" + ("" if use_gpu_mt else "_nogpu")
    val, tst = validation_ids(), test_ids()
    print(f"=== FINAL + CLASS TEST ({tag}): train on all training meals -> {len(val)} val + {len(tst)} test ===", flush=True)
    t0 = time.time()
    b = bench()
    pool = list(b.meals.index)
    ing, prot = build(pool, val + tst, backbones=backbones, use_gpu_mt=use_gpu_mt, seed=0)
    elapsed = time.time() - t0
    print(f"  Finished fit+predict in {elapsed:.1f}s", flush=True)

    d = os.path.join(RUNS, out_dir)
    os.makedirs(d, exist_ok=True)
    tpl = pd.read_csv(os.path.join(CLASS_TEST, "validation_and_test_template.csv"))
    assert set(tpl.meal_id) == set(val) | set(tst), "template ids differ from val + test ids"
    tpl["ingredients"] = [json.dumps(ing[m]) for m in tpl.meal_id]
    tpl["protein_g"] = [prot[m] for m in tpl.meal_id]
    tpl["carb_g"] = tpl["hei_fg"] = ""
    csv_path = os.path.join(d, "predictions.csv")
    zip_path = os.path.join(d, "submission.zip")
    tpl.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "predictions.csv")
    with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as f:
        json.dump({"pipeline": tag, "backbones": list(PRESETS[backbones]), "gpu_mt": use_gpu_mt,
                   "device": "cuda" if torch.cuda.is_available() else "cpu", "prompts": list(PROMPTS),
                   "test_path": "january", "protein_weights": build.last_weights,
                   "elapsed_s": round(elapsed, 1)}, f, indent=2)
    for src, sub in tpl.groupby("source"):
        ms = [sum(json.loads(s).values()) for s in sub.ingredients]
        ks = [len(json.loads(s)) for s in sub.ingredients]
        print(f"  [{src:20s}] n={len(sub):4d} mass={np.mean(ms):6.1f}g items={np.mean(ks):.2f} "
              f"protein={sub.protein_g.mean():5.1f}g", flush=True)
    print("  Wrote", zip_path, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="cv", choices=["cv", "heldout", "final", "final_test"])
    ap.add_argument("--backbones", default="2b", choices=list(PRESETS.keys()))
    ap.add_argument("--no-gpu-mt", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.mode == "final":
        run_final(backbones=a.backbones, use_gpu_mt=not a.no_gpu_mt, out_dir=a.out_dir or "stack_final")
    elif a.mode == "final_test":
        run_final_test(backbones=a.backbones, use_gpu_mt=not a.no_gpu_mt, out_dir=a.out_dir or "stack_final_test")
    else:
        {"cv": run_cv, "heldout": run_heldout}[a.mode](backbones=a.backbones, use_gpu_mt=not a.no_gpu_mt)

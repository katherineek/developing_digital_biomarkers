"""Phase 4 Polish: Multimodal GPU Multi-Task Net v2 (+12-d Gemini Numeric Summary) + Clean P1 Fix + Decoding Audit.

Strict CV hygiene: ONLY touches `fit` (2,340 meals). Never touches `heldout` (583).
Tests on 5-fold CV:
  - Cand 1: 2B (Q + D518) + TXT + GPU_MT_v2   [2 workshop-native backbones, ZERO SigLIP, ZERO ConvNeXt!]
  - Cand 2: 2B (S384 + D518) + TXT + GPU_MT_v2 [2 tiny 86M backbones, ZERO Qwen3-VL!]
  - Cand 3: 3B (Q + S384 + D518) + TXT + GPU_MT_v2 [3-backbone ceiling reference]
Also dumps OOF probabilities & predictions to v3_cache/phase4_oof.pkl for fast zero-leak decoding & error check!
"""
import collections
import copy
import os
import pickle
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "10"
os.environ["MKL_NUM_THREADS"] = "10"
os.environ["OPENBLAS_NUM_THREADS"] = "10"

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

torch.set_num_threads(8)

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
import v3_04_breakthrough_suite as v34
import v3_10_end_to_end_showdown as v310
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
    usda_protein_per_gram,
    weighted_median_scale,
)
from foodlab import heads as H
from group_mapper import UNMAPPED
from matching import matched_pairs

CACHE_DIR = os.path.join(HERE, "v3_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


class MultimodalFoodNetV2(nn.Module):
    """Unified Multimodal Residual Net: Frozen Vision Blocks + MiniLM Gemini-Text + 12-d Gemini Numeric + Source."""
    def __init__(self, block_dims, num_dim, n_grps, n_n5k, proj_dim=192, hid_dim=512, drop=0.38):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d),
                nn.Dropout(drop * 0.75),
                nn.Linear(d, proj_dim),
                nn.SiLU(),
                nn.LayerNorm(proj_dim),
            )
            for d in block_dims
        ])
        self.num_proj = nn.Sequential(
            nn.Linear(num_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.src_emb = nn.Embedding(2, 32)
        in_dim = proj_dim * len(block_dims) + 64 + 32
        self.stem = nn.Sequential(
            nn.Dropout(drop),
            nn.Linear(in_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.SiLU(),
        )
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

        self.head_mass = nn.Linear(hid_dim, 2)      # [log_M, log(M / M_gem)]
        self.head_prot = nn.Linear(hid_dim, 3)      # [raw_P, raw_dens, delta_P_resid]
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
        mo = self.head_mass(hd)
        po = self.head_prot(hd)
        return {
            "log_m": mo[:, 0],
            "log_m_rat": mo[:, 1],
            "prot_dir": F.softplus(po[:, 0]) * 15.0,
            "prot_dens": torch.sigmoid(po[:, 1]) * 0.55,
            "prot_resid": po[:, 2] * 10.0,
            "grp_logits": self.head_grp_y(hd),
            "grp_shares": F.softmax(self.head_grp_g(hd), dim=-1),
            "n5_logits": self.head_n5_y(hd),
            "n5_log_g": self.head_n5_g(hd),
            "aux": self.head_aux(hd),
        }


def fit_predict_gpu_mt_v2(
    blk_tr_list, blk_te_list, num_tr, num_te,
    src_tr, src_te,
    ym_tr, yp_tr, gm_tr, gm_te, p_anc_tr, p_anc_te,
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
        "mass_dir": np.zeros(n_te, dtype=np.float64),
        "mass_rat": np.zeros(n_te, dtype=np.float64),
        "prot_dir": np.zeros(n_te, dtype=np.float64),
        "prot_dens": np.zeros(n_te, dtype=np.float64),
        "prot_res": np.zeros(n_te, dtype=np.float64),
        "P_grp": np.zeros((n_te, n_grps), dtype=np.float64),
        "G_grp": np.zeros((n_te, n_grps), dtype=np.float64),
        "P_n5": np.zeros((n_te, n_n5k), dtype=np.float64),
        "G_n5": np.zeros((n_te, n_n5k), dtype=np.float64),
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

                l_aux = F.smooth_l1_loss(out["aux"], t_aux[idx]) * 0.25
                loss = l_mass + l_prot + l_grp + l_n5_y + l_n5_g + l_aux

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


def build_v3_polish(pool, test, blk_all, id_to_i, gem, all_groups, g2i, Y_grp_all, G_grp_all, aux_all,
                    bns=("Q", "D518"), use_lr_n5=True, seed=0):
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    n_grps = len(all_groups)

    w_vis = {}
    for bn in bns:
        for bk, val in v310.BN_W[bn].items():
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
    src_tr, src_te = (~is_n5_tr).astype(np.int64), (~is_n5_te).astype(np.int64)
    n5_pi = [i for i, f in enumerate(is_n5_tr) if f]
    ja_pi = [i for i, f in enumerate(is_n5_tr) if not f]
    n5_ti = [i for i, f in enumerate(is_n5_te) if f]
    ja_ti = [i for i, f in enumerate(is_n5_te) if not f]
    n5_pool, ja_pool = [pool[i] for i in n5_pi], [pool[i] for i in ja_pi]
    n5_test, ja_test = [test[i] for i in n5_ti], [test[i] for i in ja_ti]

    table = v34.UpgradedProteinTable(pool, src_shrink=50.0)

    def gem_summary(ids):
        m_med, p_lk, p_dir = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
        num_rows = []
        for i, m in enumerate(ids):
            src = source_of(m)
            ms, lks, dirs, ns, kcals = [], [], [], [], []
            bev_g = 0.0
            for p in pv2.PROMPTS:
                gd, d = gem[p].get(m, ({}, None))
                mp = max(float(sum(gd.values())), 10.0)
                lk = float(table.total(gd, src=src))
                ms.append(mp); lks.append(lk); dirs.append(float(d) if d is not None else lk); ns.append(float(len(gd)))
                kc = 0.0
                for k, v in gd.items():
                    if mapper(k) in pv2.DRINK_GROUPS:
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
    p_anc_tr = 0.5 * gpl_tr + 0.5 * gpd_tr
    p_anc_te = 0.5 * gpl_te + 0.5 * gpd_te

    # =====================================================================
    # BOX 1: UNIFIED MULTIMODAL KERNEL + GPU MULTIMODAL NET V2
    # =====================================================================
    ym_pool = b.meals.loc[pool, "total_mass_g"].values.astype(np.float64)
    yp_pool = b.meals.loc[pool, "protein_g"].values.astype(np.float64)
    yd_pool = yp_pool / np.maximum(ym_pool, 10.0)
    log_m_rat = np.log(np.maximum(ym_pool, 5.0) / np.maximum(gm_tr, 10.0))
    T_all = np.column_stack([
        np.log1p(ym_pool), np.sqrt(ym_pool), log_m_rat,
        np.log1p(yp_pool), np.sqrt(np.maximum(yp_pool, 0.0)), yp_pool, yd_pool,
        yp_pool - p_anc_tr, np.log((np.maximum(yp_pool, 0.0) + 5.0) / (np.maximum(p_anc_tr, 0.0) + 5.0)),
        aux_all[p_idx, 0], aux_all[p_idx, 2],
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

    t_n5 = H.Targets(b, n5_pool, k=215)
    Y_5, G_5, M_5 = t_n5.matrices(n5_pool)
    K5 = len(t_n5.vocab)

    Y5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
    G5_full_tr = np.zeros((len(pool), K5), dtype=np.float32)
    for li, gi in enumerate(n5_pi):
        Y5_full_tr[gi] = Y_5[li]; G5_full_tr[gi] = G_5[li]

    blk_list_tr = [blk_tr[k] for k in all_bks]
    blk_list_te = [blk_te[k] for k in all_bks]
    gpu_te = fit_predict_gpu_mt_v2(
        blk_list_tr, blk_list_te, num_tr, num_te, src_tr, src_te,
        ym_pool.astype(np.float32), yp_pool.astype(np.float32),
        gm_tr.astype(np.float32), gm_te.astype(np.float32),
        p_anc_tr.astype(np.float32), p_anc_te.astype(np.float32),
        Y_grp_all[p_idx].astype(np.float32), G_grp_all[p_idx].astype(np.float32),
        Y5_full_tr, G5_full_tr, is_n5_tr, aux_all[p_idx],
        seeds=(seed * 5, seed * 5 + 1, seed * 5 + 2), epochs=48, batch_size=128,
    )
    gpu_tr = {k: np.zeros((len(pool),) + v.shape[1:], dtype=np.float32) for k, v in gpu_te.items()}
    for fi_g, (itr, iva) in enumerate(KFold(5, shuffle=True, random_state=33 + seed).split(pool)):
        sub_g = fit_predict_gpu_mt_v2(
            [arr[itr] for arr in blk_list_tr], [arr[iva] for arr in blk_list_tr],
            num_tr[itr], num_tr[iva], src_tr[itr], src_tr[iva],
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
    # BOX 2A: TASK 1 — N5K (FIXED P1_tr: NO GPU DILUTION!)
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

    lin_bks = [bk for bn in bns for bk in v310.LIN_TOP[bn]]
    ml5 = EigenRidge(alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0), per_target=True, norm="zscore").fit(
        np.hstack([blk_tr[bk][n5_pi] for bk in lin_bks]), T_5)
    lo_l5, pr_l5 = ml5.loo_pred_, ml5.predict(np.hstack([blk_te[bk][n5_ti] for bk in lin_bks]))

    # Keep P1_tr strictly over strong KR+Ridge models (NO dilution by GPU_MT!)
    s1_P_kr_tr = {"v10": lo_v10[:, :K5], "v06": lo_v06[:, :K5], "mm": lo_mm5[:, :K5], "p2": lo_p25[:, :K5], "lin": lo_l5[:, :K5]}
    s1_P_kr_te = {"v10": pr_v10[:, :K5], "v06": pr_v06[:, :K5], "mm": pr_mm5[:, :K5], "p2": pr_p25[:, :K5], "lin": pr_l5[:, :K5]}
    P1_tr = np.clip(np.mean(list(s1_P_kr_tr.values()), axis=0), 0, 1)
    P1_te = np.clip(np.mean(list(s1_P_kr_te.values()), axis=0), 0, 1)
    # Pass gpu P_n5 as an extra feature column into Stage-2 HGB!
    s1_P_tr = {**s1_P_kr_tr, "gpu": gpu_tr["P_n5"][n5_pi]}
    s1_P_te = {**s1_P_kr_te, "gpu": gpu_te["P_n5"][n5_ti]}

    s1_M_tr = {
        "v10_l": np.expm1(lo_v10[:, K5]), "v10_s": np.maximum(lo_v10[:, K5 + 1], 0) ** 2,
        "v10_r": gm_tr[n5_pi] * np.exp(np.clip(lo_v10[:, K5 + 2], -2.0, 2.0)),
        "v06_l": np.expm1(lo_v06[:, K5]), "mm_l": np.expm1(lo_mm5[:, K5]),
        "mm_r": gm_tr[n5_pi] * np.exp(np.clip(lo_mm5[:, K5 + 2], -2.0, 2.0)),
        "p2_l": np.expm1(lo_p25[:, K5]), "lin_l": np.expm1(lo_l5[:, K5]),
        "all_mm_l": np.expm1(lo_mm[n5_pi, 0]),
        "gpu_d": gpu_tr["mass_dir"][n5_pi], "gpu_r": gpu_tr["mass_rat"][n5_pi],
    }
    s1_M_te = {
        "v10_l": np.expm1(pr_v10[:, K5]), "v10_s": np.maximum(pr_v10[:, K5 + 1], 0) ** 2,
        "v10_r": gm_te[n5_ti] * np.exp(np.clip(pr_v10[:, K5 + 2], -2.0, 2.0)),
        "v06_l": np.expm1(pr_v06[:, K5]), "mm_l": np.expm1(pr_mm5[:, K5]),
        "mm_r": gm_te[n5_ti] * np.exp(np.clip(pr_mm5[:, K5 + 2], -2.0, 2.0)),
        "p2_l": np.expm1(pr_p25[:, K5]), "lin_l": np.expm1(pr_l5[:, K5]),
        "all_mm_l": np.expm1(pr_mm[n5_ti, 0]),
        "gpu_d": gpu_te["mass_dir"][n5_ti], "gpu_r": gpu_te["mass_rat"][n5_ti],
    }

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

    Xco_tr, Xco_te = np.hstack([P1_tr, C_tr / 3.0]), np.hstack([P1_te, C_te / 3.0])
    m_cl = EigenRidge(alphas=(10.0, 30.0, 100.0, 300.0, 1000.0), per_target=True, norm="zscore").fit(Xco_tr, Y_5)
    P_cl_tr, P_cl_te = m_cl.loo_pred_, m_cl.predict(Xco_te)
    m_cr = EigenKernelRidge("rbf", 1.0, alphas=(0.01, 0.05, 0.2, 0.8, 3.0), per_target=True, norm="zscore_l2").fit(Xco_tr, Y_5)
    P_cr_tr, P_cr_te = m_cr.loo_pred_, m_cr.predict(Xco_te)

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

    p_hgb_te = np.mean([
        HistGradientBoostingClassifier(
            max_iter=320, learning_rate=0.04, max_leaf_nodes=lv, min_samples_leaf=70,
            l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 50 + lv
        ).fit(Xf_tr, yf_tr).predict_proba(Xf_te)[:, 1].reshape(len(n5_test), K5)
        for lv in (25, 39)
    ], axis=0)
    if use_lr_n5:
        sf = StandardScaler().fit(Xf_tr)
        p_lr_te = LogisticRegression(C=0.4, max_iter=250).fit(sf.transform(Xf_tr), yf_tr).predict_proba(sf.transform(Xf_te))[:, 1].reshape(len(n5_test), K5)
        P5_te = 0.25 * p_lr_te + 0.75 * p_hgb_te
    else:
        P5_te = p_hgb_te

    P5_oof = np.zeros((len(n5_pool), K5), dtype=np.float32)
    for ci, (iva, Xsub) in enumerate(chunks):
        Xo = np.vstack([c[1] for j, c in enumerate(chunks) if j != ci])
        yo = np.concatenate([Y_5[c[0]].ravel().astype(np.int32) for j, c in enumerate(chunks) if j != ci])
        ph_i = HistGradientBoostingClassifier(
            max_iter=260, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=70,
            l2_regularization=5.0, max_bins=128, max_features=0.8, random_state=seed * 20 + ci
        ).fit(Xo, yo).predict_proba(Xsub)[:, 1].reshape(len(iva), K5)
        if use_lr_n5:
            si = StandardScaler().fit(Xo)
            pl_i = LogisticRegression(C=0.4, max_iter=200).fit(si.transform(Xo), yo).predict_proba(si.transform(Xsub))[:, 1].reshape(len(iva), K5)
            P5_oof[iva] = 0.25 * pl_i + 0.75 * ph_i
        else:
            P5_oof[iva] = ph_i

    def bl_g(cG, kG, Gp, C, gG):
        gs = Gp["gepa"] + Gp["workshop_base"] + Gp["v1"]
        gm = np.where(C > 0, gs / np.maximum(C, 1.0), 0.0)
        base_g = np.exp(0.50 * np.log(np.maximum(cG, 0.5)) + 0.25 * np.log(np.maximum(kG, 0.5)) + 0.25 * np.log(np.maximum(gG, 0.5)))
        return np.where(C > 0, np.exp(0.75 * np.log(np.maximum(base_g, 0.5)) + 0.25 * np.log(np.maximum(gm, 0.5))), base_g)

    G5_tr = bl_g(cond_G_tr, knn_G_tr, Gp_tr, C_tr, gpu_tr["G_n5"][n5_pi])
    G5_te = bl_g(cond_G_te, knn_G_te, Gp_te, C_te, gpu_te["G_n5"][n5_ti])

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
    # BOX 2B: TASK 1 — JANUARY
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

    def featurize_jan_clean(ids, m_tp, visP, Pgv, Pgm, Ggm, st, Pgg):
        df, y_arr, meta = pv2.featurize_jan_cands(ids, meal_clusters, m_tp, visP, visP, vis_vocab_norm, st, gem)
        id_to_l = {m: i for i, m in enumerate(ids)}
        extra = []
        for (m, ci, c) in meta:
            li = id_to_l[m]; cls = meal_clusters[m]; grp = c["group"]; gi_g = g2i.get(grp, -1)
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
            extra.append({
                "pg_vis": float(Pgv[li, gi_g]) if gi_g >= 0 else 0.0,
                "pg_mm":  float(Pgm[li, gi_g]) if gi_g >= 0 else 0.0,
                "gg_mm":  float(Ggm[li, gi_g]) if gi_g >= 0 else 0.0,
                "pg_gpu": float(Pgg[li, gi_g]) if gi_g >= 0 else 0.0,
                "sgc": float(sgc), "sgmv": sgmv,
                "sgrg": float(np.mean(list(c["g"].values()))) / max(sgsg + float(np.mean(list(c["g"].values()))), 1.0),
                "is_sub": is_sub, "is_sup": is_sup, "mjac": mjac,
            })
        return pd.concat([df, pd.DataFrame(extra)], axis=1), y_arr, meta

    X_c_parts, y_c_parts, meta_tr_all, f_row = [], [], [], []
    kf_j = KFold(5, shuffle=True, random_state=100 + seed)
    for fi_j, (itr, iva) in enumerate(kf_j.split(ja_pool)):
        in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
        st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
        iva_g = [ja_pi[j] for j in iva]
        Xf, yf, mf = featurize_jan_clean(in_va, meal_tp, visP_tr[iva], P_grp_vis_tr[iva_g], P_grp_mm_tr[iva_g],
                                         G_grp_mm_tr[iva_g], st, gpu_tr["P_grp"][iva_g])
        X_c_parts.append(Xf); y_c_parts.append(yf); meta_tr_all.extend(mf); f_row.extend([fi_j] * len(Xf))
    X_c_tr = pd.concat(X_c_parts, ignore_index=True)
    y_c_tr = np.concatenate(y_c_parts)
    f_row = np.array(f_row)
    st_f = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
    X_c_te, _, meta_te = featurize_jan_clean(ja_test, None, visP_te, P_grp_vis_te[ja_ti], P_grp_mm_te[ja_ti],
                                             G_grp_mm_te[ja_ti], st_f, gpu_te["P_grp"][ja_ti])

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

    def mk_mj(ids, gidxs, lo_v, lo_m, lo_p, gm_a, gpu_d):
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
            gd1, gd2 = max(float(gpu_d["mass_dir"][gi]), 1.0), max(float(gpu_d["mass_rat"][gi]), 1.0)
            rows.append([
                lms[0], lms[1], lms[2], float(np.median(lms)),
                ms[0], ms[1], ms[2], float(np.median(ms)),
                vm_v, np.log(vm_v), vm_m, np.log(vm_m), vm_s, np.log(vm_s), vm_p, np.log(vm_p),
                mv_r, np.log(mv_r), mm_r, np.log(mm_r),
                gd1, np.log(gd1), gd2, np.log(gd2),
            ])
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
            hp_c = np.array([1.0 if c["group"] in pv2.HIGH_PROT_GROUPS else 0.0 for c in items])
            osp[gi] = float((eg * ppg_c).sum())
            oshp[gi] = float((eg * ppg_c * hp_c).sum())

    # =====================================================================
    # BOX 3: TASK 2 — CLEAN 3-MODEL PROTEIN STACKER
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

    def build_prot_X(ids, lo_v, lo_m, lo_p, ing_d, m_arr, sp_arr, shp_arr, Ggrp, p_anc, pr_add, pr_mul, gpu_d):
        rows = []
        for i, m in enumerate(ids):
            src = source_of(m); is_j = float(src == "january"); mh = max(float(m_arr[i]), 5.0)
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
            gp1, gp2, gp3 = float(gpu_d["prot_dir"][i]), float(gpu_d["prot_dens"][i]) * mh, float(gpu_d["prot_res"][i])
            rows.append([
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
                gp1, gp2, gp3,
                is_j * float(np.median(dirs)), is_j * t1_lk, is_j * float(sp_arr[i]),
                is_j * pr_add[i], is_j * p_mm_add, is_j * gp1, is_j * gp3,
            ])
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
    return ing_test, dict(zip(test, np.round(np.clip(p_hat, 0, None), 1))), {"w5": np.round(w5, 3), "wj": np.round(wj, 3)}


def main():
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()

    blk_all = {k: load_features_matrix(sp, fit_ids) for k, sp in v310.V3_BLOCKS.items()}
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
    print("PHASE 4 POLISH SHOWDOWN (5-FOLD CV | v2 TARGET: InF1=0.8365 GrF1=0.8872 wM=15.19% P=4.127g)")
    print("=" * 126)

    for label, bns, use_lr in [
        ("P4-1: 2B(Q+D518)+GPU_MTv2 (HGB)",      ("Q", "D518"),         False),
        ("P4-2: 2B(Q+D518)+GPU_MTv2 (LR+HGB)",   ("Q", "D518"),         True),
        ("P4-3: 2B(S384+D518)+GPU_MTv2 (LR+HGB)",("S384", "D518"),      True),
        ("P4-4: 3B(Q+S384+D518)+GPU_MTv2",       ("Q", "S384", "D518"), True),
    ]:
        t0 = time.time()
        oof_ing, oof_prot = {}, {}
        ws = []
        for fi, (tr, va) in enumerate(folds):
            ing, prot, w = build_v3_polish(tr, va, blk_all, id_to_i, gem, all_groups, g2i, Y_grp_all, G_grp_all, aux_all,
                                           bns=bns, use_lr_n5=use_lr, seed=fi)
            oof_ing.update(ing); oof_prot.update(prot); ws.append(w)
        res = score_predictions(fit_ids, oof_ing, oof_prot)
        a, n5, ja = res["all"], res["n5k"], res["january"]
        print(f"  {label:38s} | InF1={a['ingr_f1']:.4f} GrF1={a['group_f1']:.4f} wM={a['wMAPE']:5.2f}% mM={a['matched_wMAPE']:5.2f}% P={a['prot_mae']:.3f}g | "
              f"n5:{n5['ingr_f1']:.4f}/{n5['wMAPE']:5.2f}%/{n5['prot_mae']:.3f}g | "
              f"ja:{ja['ingr_f1']:.4f}/{ja['group_f1']:.4f}/{ja['wMAPE']:5.2f}%/{ja['prot_mae']:.3f}g ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

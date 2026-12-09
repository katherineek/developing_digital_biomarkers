"""Benchmark: High-Res 1B/2B Frozen Backbones + GPU Multi-Task Exact-Loss Residual Head on 5-Fold CV!

Runs on RTX 3060 Ti (solution/.venv_gpu):
  Part 1: Stage-1 comparison of DINOv2-b518 (518px flip-avg), SigLIP-b384 (384px flip-avg), Qwen3-VL
          in 1B and 2B combinations (+ MiniLM-Text + dom_boost=1.0).
  Part 2: GPU Multi-Task Exact-Loss Residual Net (`BlockMultiTaskNet`, exact BCE + wMAPE-L1 + Protein-MAE)
          on the top 2-backbone combos (~30s for all 5 folds on CUDA!), compared against Kernel Ridge
          and the clean 2-head blend (1 Kernel Ridge + 1 GPU Multi-Task Net)!
"""
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import numpy as np
import torch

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
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini
from fast_utils import load_features_matrix, weighted_median_scale
from foodlab import heads as H

BLOCKS = {
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d224_m":  [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean"])],
    "d224_l":  [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
    "d518_m":  [("dinov2-b518", ["L06_cls", "L06_mean", "L09_cls", "L09_mean"])],
    "d518_l":  [("dinov2-b518", ["L12_cls", "L12_mean"])],
    "s384_s":  [("siglip-b384", ["pooler", "L12_mean"])],
    "s384_m":  [("siglip-b384", ["L09_mean", "L12_std"])],
}

BN_W = {
    "Q":    {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50},
    "D224": {"d224_m": 0.35, "d224_l": 0.65},
    "D518": {"d518_m": 0.40, "d518_l": 0.60},
    "S384": {"s384_s": 0.65, "s384_m": 0.35},
}


def main():
    t0 = time.time()
    print("CUDA available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()

    blk = {k: load_features_matrix(sp, fit_ids) for k, sp in BLOCKS.items()}
    blk.update(v34.load_minilm(fit_ids))

    ym = b.meals.loc[fit_ids, "total_mass_g"].values.astype(np.float64)
    yp = b.meals.loc[fit_ids, "protein_g"].values.astype(np.float64)
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])
    src_arr = (~is_n5).astype(np.int64)
    aux_all = np.column_stack([
        np.log1p(np.maximum(b.meals.loc[fit_ids, "energy_kcal"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[fit_ids, "carb_g"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[fit_ids, "fat_g"].values, 0.0)),
    ]).astype(np.float32)

    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    n_grps = len(all_groups)
    Y_grp = np.zeros((len(fit_ids), n_grps), dtype=np.float32)
    G_grp = np.zeros((len(fit_ids), n_grps), dtype=np.float32)
    for i, m in enumerate(fit_ids):
        tot = max(float(ym[i]), 1.0)
        for nm, gr in sc.truth[m]:
            if nm and mapper(nm) in g2i:
                Y_grp[i, g2i[mapper(nm)]] = 1.0
                G_grp[i, g2i[mapper(nm)]] += gr / tot

    # Part 1: Fast Stage-1 Kernel comparison of D518, S384, Q
    print("\n" + "=" * 108)
    print("PART 1: HIGH-RES 1B / 2B KERNEL STAGE-1 BENCHMARK (5-FOLD CV, + MiniLM-Text w=0.25, dom_boost=1.0)")
    print("=" * 108)
    T_j = np.column_stack([np.log1p(ym), np.sqrt(ym), np.log1p(yp), np.sqrt(np.maximum(yp, 0)), Y_grp])
    n5_ids = [fit_ids[i] for i in range(len(fit_ids)) if is_n5[i]]
    t_n5_full = H.Targets(b, n5_ids, k=215)
    Y_n5_full, _, _ = t_n5_full.matrices(n5_ids)
    n5_loc = {m: i for i, m in enumerate(n5_ids)}

    def eval_kr(lbl, bns, txt_w=0.25):
        w = {}
        vw = (1.0 - txt_w) / len(bns)
        for bn in bns:
            for k, val in BN_W[bn].items():
                w[k] = val * vw
        if txt_w > 0:
            w["txt_all"] = 0.65 * txt_w; w["txt_items"] = 0.35 * txt_w
        pm, pp, pg = np.zeros(len(fit_ids)), np.zeros(len(fit_ids)), np.zeros((len(fit_ids), n_grps))
        f1s = []
        for tr_ids, va_ids in folds:
            ti, vi = np.array([id_to_i[m] for m in tr_ids]), np.array([id_to_i[m] for m in va_ids])
            d2t, d2v, _, _ = pv2.precompute_block_kernels({k: blk[k][ti] for k in w}, {k: blk[k][vi] for k in w})
            Kt, Kv = v34.apply_dom_boost(*pv2.mkl_rbf(d2t, d2v, w, 1.0), is_n5[ti], is_n5[vi], 1.0)
            lo, pr = pv2.solve_kr_loocv(Kt, Kv, T_j[ti])
            mt = 0.5 * np.expm1(lo[:, 0]) + 0.5 * (np.maximum(lo[:, 1], 0) ** 2)
            mv = 0.5 * np.expm1(pr[:, 0]) + 0.5 * (np.maximum(pr[:, 1], 0) ** 2)
            for sf in (True, False):
                pm[vi[is_n5[vi] == sf]] = weighted_median_scale(ym[ti][is_n5[ti] == sf], np.maximum(mt[is_n5[ti] == sf], 1.0)) * mv[is_n5[vi] == sf]
            pp[vi] = np.clip(0.5 * np.expm1(pr[:, 2]) + 0.5 * (np.maximum(pr[:, 3], 0) ** 2), 0, 300)
            pg[vi] = pr[:, 4:]
            tr5 = [j for j, m in enumerate(tr_ids) if source_of(m) == "n5k"]
            va5 = [j for j, m in enumerate(va_ids) if source_of(m) == "n5k"]
            Y5t = Y_n5_full[[n5_loc[tr_ids[j]] for j in tr5]]
            Y5v = Y_n5_full[[n5_loc[va_ids[j]] for j in va5]]
            _, pr5 = pv2.solve_kr_loocv(Kt[np.ix_(tr5, tr5)], Kv[np.ix_(va5, tr5)], Y5t)
            pb = (pr5 > 0.35).astype(float)
            tp = (pb * Y5v).sum(1)
            f1s.extend(np.where(pb.sum(1) + Y5v.sum(1) > 0, 2 * tp / np.maximum(pb.sum(1) + Y5v.sum(1), 1), 1.0).tolist())
        gb = (pg > 0.40).astype(float)
        tpg = (gb * Y_grp).sum(1)
        gf1 = np.mean(np.where(gb.sum(1) + Y_grp.sum(1) > 0, 2 * tpg / np.maximum(gb.sum(1) + Y_grp.sum(1), 1), 1.0))
        print(f"  {lbl:28s} | n5F1={np.mean(f1s):.4f} gF1={gf1:.4f} | "
              f"wM: n5={100*np.abs(pm[is_n5]-ym[is_n5]).sum()/ym[is_n5].sum():5.2f}% ja={100*np.abs(pm[~is_n5]-ym[~is_n5]).sum()/ym[~is_n5].sum():5.2f}% | "
              f"P: all={np.abs(pp-yp).mean():.3f}g n5={np.abs(pp[is_n5]-yp[is_n5]).mean():.3f}g ja={np.abs(pp[~is_n5]-yp[~is_n5]).mean():.3f}g", flush=True)
        return pm, pp, pg

    eval_kr("1B: D518 (vis only)",     ["D518"], txt_w=0.0)
    eval_kr("1B: S384 (vis only)",     ["S384"], txt_w=0.0)
    eval_kr("1B: Q (vis only)",        ["Q"],    txt_w=0.0)
    print("-" * 108)
    kr_qd_m, kr_qd_p, _ = eval_kr("2B: Q + D224 + TXT",      ["Q", "D224"], txt_w=0.25)
    kr_qd5_m, kr_qd5_p, _ = eval_kr("2B: Q + D518 + TXT",    ["Q", "D518"], txt_w=0.25)
    eval_kr("2B: Q + S384 + TXT",      ["Q", "S384"], txt_w=0.25)
    eval_kr("2B: S384 + D518 + TXT",   ["S384", "D518"], txt_w=0.25)
    eval_kr("3B: Q + D518 + S384 + T", ["Q", "D518", "S384"], txt_w=0.25)

    # Part 2: GPU Multi-Task Exact-Loss Residual Net on 2B (Q + D518 + TXT) and 2B (Q + S384 + TXT) and 2B (S384 + D518 + TXT)!
    print("\n" + "=" * 108)
    print("PART 2: GPU MULTI-TASK EXACT-LOSS RESIDUAL NET (5-FOLD CV ON RTX 3060 Ti!)")
    print("=" * 108)

    def eval_gpu_mt(lbl, blk_keys):
        ts = time.time()
        m_dir, m_rat, p_dir, p_res, p_dxm = [np.zeros(len(fit_ids)) for _ in range(5)]
        pg = np.zeros((len(fit_ids), n_grps))
        f1s = []
        for fi, (tr_ids, va_ids) in enumerate(folds):
            ti, vi = np.array([id_to_i[m] for m in tr_ids]), np.array([id_to_i[m] for m in va_ids])
            tbl = v34.UpgradedProteinTable(tr_ids, src_shrink=50.0)
            def get_anc(ids):
                gm_a, pa_a = np.zeros(len(ids), np.float32), np.zeros(len(ids), np.float32)
                for i, m in enumerate(ids):
                    src = source_of(m)
                    ms, lks, dirs = [], [], []
                    for p in pv2.PROMPTS:
                        gd, d = gem[p].get(m, ({}, None))
                        ms.append(max(float(sum(gd.values())), 10.0))
                        lk = float(tbl.total(gd, src=src))
                        lks.append(lk); dirs.append(float(d) if d is not None else lk)
                    gm_a[i] = np.median(ms); pa_a[i] = 0.5 * np.median(lks) + 0.5 * np.median(dirs)
                return gm_a, pa_a
            gm_tr, pa_tr = get_anc(tr_ids)
            gm_va, pa_va = get_anc(va_ids)

            n5_tr = [m for m in tr_ids if source_of(m) == "n5k"]
            n5_va = [m for m in va_ids if source_of(m) == "n5k"]
            t_n5 = H.Targets(b, n5_tr, k=215)
            Y5_tr_s, G5_tr_s, _ = t_n5.matrices(n5_tr)
            Y5_va_s, _, _ = t_n5.matrices(n5_va)
            n5m = {m: i for i, m in enumerate(n5_tr)}
            Y5_tr = np.zeros((len(tr_ids), len(t_n5.vocab)), np.float32)
            G5_tr = np.zeros((len(tr_ids), len(t_n5.vocab)), np.float32)
            for i, m in enumerate(tr_ids):
                if m in n5m:
                    Y5_tr[i] = Y5_tr_s[n5m[m]]; G5_tr[i] = G5_tr_s[n5m[m]]

            out = fit_predict_gpu_multitask(
                [blk[k][ti] for k in blk_keys], [blk[k][vi] for k in blk_keys],
                src_arr[ti], src_arr[vi],
                ym[ti].astype(np.float32), yp[ti].astype(np.float32),
                gm_tr, gm_va, pa_tr, pa_va,
                Y_grp[ti], G_grp[ti], Y5_tr, G5_tr, is_n5[ti], aux_all[ti],
                seeds=(fi * 3, fi * 3 + 1, fi * 3 + 2), epochs=55,
            )
            m_dir[vi], m_rat[vi] = out["mass_dir"], out["mass_rat"]
            p_dir[vi], p_res[vi] = out["prot_dir"], out["prot_res"]
            p_dxm[vi] = out["prot_dens"] * out["mass_dir"]
            pg[vi] = out["P_grp"]

            pb = (out["P_n5"][is_n5[vi]] > 0.38).astype(float)
            tp = (pb * Y5_va_s).sum(1)
            f1s.extend(np.where(pb.sum(1) + Y5_va_s.sum(1) > 0, 2 * tp / np.maximum(pb.sum(1) + Y5_va_s.sum(1), 1), 1.0).tolist())

        gb = (pg > 0.42).astype(float)
        tpg = (gb * Y_grp).sum(1)
        gf1 = np.mean(np.where(gb.sum(1) + Y_grp.sum(1) > 0, 2 * tpg / np.maximum(gb.sum(1) + Y_grp.sum(1), 1), 1.0))
        m_bl = 0.5 * m_dir + 0.5 * m_rat
        p_bl = 0.4 * p_dir + 0.4 * p_res + 0.2 * p_dxm
        print(f"  {lbl:28s} | n5F1={np.mean(f1s):.4f} gF1={gf1:.4f} | "
              f"wM_dir: n5={100*np.abs(m_dir[is_n5]-ym[is_n5]).sum()/ym[is_n5].sum():5.2f}% ja={100*np.abs(m_dir[~is_n5]-ym[~is_n5]).sum()/ym[~is_n5].sum():5.2f}% | "
              f"wM_bl: n5={100*np.abs(m_bl[is_n5]-ym[is_n5]).sum()/ym[is_n5].sum():5.2f}% ja={100*np.abs(m_bl[~is_n5]-ym[~is_n5]).sum()/ym[~is_n5].sum():5.2f}% | "
              f"P_bl: all={np.abs(p_bl-yp).mean():.3f}g n5={np.abs(p_bl[is_n5]-yp[is_n5]).mean():.3f}g ja={np.abs(p_bl[~is_n5]-yp[~is_n5]).mean():.3f}g ({time.time()-ts:.0f}s)", flush=True)
        return m_bl, p_bl

    gm_qd5, gp_qd5 = eval_gpu_mt("GPU_MT: 2B Q+D518+TXT",    ["q_early", "q_mid", "q_late", "d518_m", "d518_l", "txt_all", "txt_items"])
    eval_gpu_mt("GPU_MT: 2B Q+S384+TXT",    ["q_early", "q_mid", "q_late", "s384_s", "s384_m", "txt_all", "txt_items"])
    eval_gpu_mt("GPU_MT: 2B S384+D518+TXT", ["s384_s", "s384_m", "d518_m", "d518_l", "txt_all", "txt_items"])
    eval_gpu_mt("GPU_MT: 1B Q+TXT",         ["q_early", "q_mid", "q_late", "txt_all", "txt_items"])

    # Quick synergy check: 50/50 blend of 1 Kernel Ridge + 1 GPU Multi-Task Net on 2B Q+D518+TXT!
    bm = 0.5 * kr_qd5_m + 0.5 * gm_qd5
    bp = 0.5 * kr_qd5_p + 0.5 * gp_qd5
    print(f"\n  >>> SYNERGY (50% KR + 50% GPU_MT on 2B Q+D518+TXT, ZERO Stage-2 yet!):")
    print(f"      wM: n5={100*np.abs(bm[is_n5]-ym[is_n5]).sum()/ym[is_n5].sum():5.2f}% ja={100*np.abs(bm[~is_n5]-ym[~is_n5]).sum()/ym[~is_n5].sum():5.2f}% | "
          f"P: all={np.abs(bp-yp).mean():.3f}g n5={np.abs(bp[is_n5]-yp[is_n5]).mean():.3f}g ja={np.abs(bp[~is_n5]-yp[~is_n5]).mean():.3f}g", flush=True)
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

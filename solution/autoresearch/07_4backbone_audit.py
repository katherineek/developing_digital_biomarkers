"""Phase 7: 4-Backbone Multi-Kernel Audit (Qwen3-VL + DINOv2-base + SigLIP-base-224 + ConvNeXt-base-224).

Measures exact 5-fold CV (`fit`) lift from adding `siglip-b224` and `convnext-b224` on:
  - n5k ingredients (if1, gf1) & n5k mass (wMAPE)
  - all-meals & january mass (wMAPE)
  - all-meals, n5k, and january vision-only protein (MAE)
"""
import os
import sys
import time
from importlib import import_module

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer  # noqa: E402
from fast_utils import load_features_matrix  # noqa: E402
from foodlab import heads as H  # noqa: E402

mod5 = import_module("05_n5k_round2")
norm_block_fit_transform = mod5.norm_block_fit_transform
block_d2 = mod5.block_d2
solve_kernel_ridge_loocv = mod5.solve_kernel_ridge_loocv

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


def main():
    b = bench()
    sc = get_scorer()
    folds = get_cv_folds()
    fit_ids = get_fit_ids()
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]

    print("=== Phase 7: 4-Backbone Multi-Kernel Audit (5-fold CV on fit) ===", flush=True)
    mats = {bk: load_features_matrix(spec, fit_ids) for bk, spec in ALL_BLOCKS.items()}
    id2i = {m: i for i, m in enumerate(fit_ids)}
    get_B = lambda bk, ids: mats[bk][[id2i[m] for m in ids]]

    # Precompute per-fold normalized D2 for all 9 blocks (on all `tr`->`va` AND `tr_n5`->`va_n5`)
    fold_d2_all = []
    fold_d2_n5 = []
    for tr, va in folds:
        dtr, dva = {}, {}
        for bk in ALL_BLOCKS:
            zt, zv = norm_block_fit_transform(get_B(bk, tr), get_B(bk, va))
            d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
            dtr[bk] = block_d2(zt, zt) / d_sc
            dva[bk] = block_d2(zv, zt) / d_sc
        fold_d2_all.append((tr, va, dtr, dva))

        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        va_n5 = [m for m in va if source_of(m) == "n5k"]
        t_n5 = H.Targets(b, tr_n5, k=215)
        Y, G, M = t_n5.matrices(tr_n5)
        dtr5, dva5 = {}, {}
        for bk in ALL_BLOCKS:
            zt, zv = norm_block_fit_transform(get_B(bk, tr_n5), get_B(bk, va_n5))
            d_sc = float(np.mean(np.sum((zt - zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
            dtr5[bk] = block_d2(zt, zt) / d_sc
            dva5[bk] = block_d2(zv, zt) / d_sc
        fold_d2_n5.append((tr_n5, va_n5, t_n5, Y, M, dtr5, dva5))

    configs = [
        ("1. Qwen only",           {"q_early": 0.2, "q_mid": 0.3, "q_late": 0.5}, 0.8),
        ("2. DINOv2-base only",    {"d_mid": 0.35, "d_late": 0.65}, 1.0),
        ("3. SigLIP-b224 only",    {"s_sem": 0.65, "s_mid": 0.35}, 1.0),
        ("4. ConvNeXt-b224 only",  {"c_s3": 0.35, "c_s4": 0.65}, 1.0),
        ("5. Qwen+Dino (prev)",    {"q_early": 0.15, "q_mid": 0.20, "q_late": 0.30, "d_mid": 0.10, "d_late": 0.25}, 1.0),
        ("6. Qwen+Dino+SigLIP",    {"q_early": 0.12, "q_mid": 0.18, "q_late": 0.25, "d_mid": 0.08, "d_late": 0.17, "s_sem": 0.13, "s_mid": 0.07}, 1.0),
        ("7. Qwen+Dino+ConvNeXt",  {"q_early": 0.12, "q_mid": 0.18, "q_late": 0.25, "d_mid": 0.08, "d_late": 0.17, "c_s3": 0.07, "c_s4": 0.13}, 1.0),
        ("8. ALL 4 (bal g=0.8)",   {"q_early": 0.10, "q_mid": 0.16, "q_late": 0.22, "d_mid": 0.07, "d_late": 0.15, "s_sem": 0.11, "s_mid": 0.05, "c_s3": 0.05, "c_s4": 0.09}, 0.8),
        ("9. ALL 4 (bal g=1.2)",   {"q_early": 0.10, "q_mid": 0.16, "q_late": 0.22, "d_mid": 0.07, "d_late": 0.15, "s_sem": 0.11, "s_mid": 0.05, "c_s3": 0.05, "c_s4": 0.09}, 1.2),
        ("10. ALL 4 (mass-heavy)", {"q_early": 0.10, "q_mid": 0.14, "q_late": 0.14, "d_mid": 0.10, "d_late": 0.20, "s_sem": 0.08, "s_mid": 0.04, "c_s3": 0.07, "c_s4": 0.13}, 1.2),
        ("11. ALL 4 (ingr-heavy)", {"q_early": 0.10, "q_mid": 0.18, "q_late": 0.26, "d_mid": 0.05, "d_late": 0.11, "s_sem": 0.14, "s_mid": 0.06, "c_s3": 0.03, "c_s4": 0.07}, 0.7),
    ]

    for cname, weights, gamma in configs:
        t0 = time.time()
        wsum = sum(weights.values())
        # n5k ingredients & mass
        f1s = []
        n5_ym, n5_pm = [], []
        for tr_n5, va_n5, t_n5, Y, M, dtr5, dva5 in fold_d2_n5:
            Ktr = np.exp(-gamma * sum((w / wsum) * dtr5[bk] for bk, w in weights.items()))
            Kva = np.exp(-gamma * sum((w / wsum) * dva5[bk] for bk, w in weights.items()))
            T = np.hstack([Y, np.log1p(M)[:, None]])
            _, pr, _ = solve_kernel_ridge_loocv(Ktr, Kva, T)
            P = pr[:, :-1].clip(0, 1)
            Mp = np.expm1(pr[:, -1])
            Yva, _, Mva = t_n5.matrices(va_n5)
            for i in range(len(va_n5)):
                yp = P[i] >= 0.40
                if not yp.any():
                    yp[int(np.argmax(P[i]))] = True
                yt = Yva[i] > 0.5
                tp = int((yp & yt).sum())
                den = int(yp.sum() + yt.sum())
                f1s.append(1.0 if den == 0 else 2.0 * tp / den)
            n5_ym.extend(Mva); n5_pm.extend(Mp)
        n5_if1 = float(np.mean(f1s))
        n5_wm = 100.0 * np.abs(np.array(n5_ym) - np.array(n5_pm)).sum() / np.sum(n5_ym)

        # all-meals mass & protein
        o_m, o_p = {}, {}
        for tr, va, dtr, dva in fold_d2_all:
            Ktr = np.exp(-gamma * sum((w / wsum) * dtr[bk] for bk, w in weights.items()))
            Kva = np.exp(-gamma * sum((w / wsum) * dva[bk] for bk, w in weights.items()))
            ym = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
            yp = np.sqrt(np.maximum(b.meals.loc[tr, "protein_g"].values.astype(np.float64), 0.0))
            _, pr, _ = solve_kernel_ridge_loocv(Ktr, Kva, np.column_stack([ym, yp]))
            for i, m in enumerate(va):
                o_m[m] = float(max(np.expm1(pr[i, 0]), 1.0))
                o_p[m] = float(max(pr[i, 1], 0.0) ** 2)

        ym_a = b.meals.loc[fit_ids, "total_mass_g"].values
        pm_a = np.array([o_m[m] for m in fit_ids])
        ym_j = b.meals.loc[jan_ids, "total_mass_g"].values
        pm_j = np.array([o_m[m] for m in jan_ids])
        yp_a = b.meals.loc[fit_ids, "protein_g"].values
        pp_a = np.array([o_p[m] for m in fit_ids])
        yp_j = b.meals.loc[jan_ids, "protein_g"].values
        pp_j = np.array([o_p[m] for m in jan_ids])
        print(f"  {cname:24s} ({time.time()-t0:4.1f}s): n5_if1={n5_if1:.4f} n5_wM={n5_wm:.2f}% | "
              f"all_wM={100*np.abs(ym_a-pm_a).sum()/ym_a.sum():.2f}% jan_wM={100*np.abs(ym_j-pm_j).sum()/ym_j.sum():.2f}% | "
              f"all_pMAE={np.abs(yp_a-pp_a).mean():.3f}g jan_pMAE={np.abs(yp_j-pp_j).mean():.3f}g", flush=True)


if __name__ == "__main__":
    main()

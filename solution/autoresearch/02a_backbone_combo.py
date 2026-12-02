"""Phase 2A: Compare multi-backbone & multi-layer combos + normalization on 5-fold CV (`fit`)."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer  # noqa: E402
from fast_utils import EigenRidge, load_features_matrix  # noqa: E402
from foodlab import heads as H  # noqa: E402


def eval_spec(sname, spec, norm="zscore", block_l2=False):
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    folds = get_cv_folds()
    t0 = time.time()

    def get_X(ids):
        if not block_l2:
            return load_features_matrix(spec, ids)
        parts = []
        for bn, keys in spec:
            for k in keys:
                x = load_features_matrix([(bn, [k])], ids)
                x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
                parts.append(x)
        return np.hstack(parts)

    alphas = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    oof_ing_n5 = {}
    oof_mass_all = {}
    oof_mass_jan = {}
    oof_prot_all = {}
    oof_prot_n5 = {}
    oof_prot_jan = {}

    for tr, va in folds:
        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        va_n5 = [m for m in va if source_of(m) == "n5k"]
        X_tr_n5, X_va_n5 = get_X(tr_n5), get_X(va_n5)
        t_n5 = H.Targets(b, tr_n5, k=215)
        Y, G, M = t_n5.matrices(tr_n5)
        T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
        mod = EigenRidge(alphas=alphas, per_target=True, norm=norm).fit(X_tr_n5, T)
        out = mod.predict(X_va_n5)
        k = Y.shape[1]
        P, Gp, Mp = out[:, :k].clip(0, 1), np.expm1(out[:, k:2 * k]), np.expm1(out[:, -1])
        for i, m in enumerate(va_n5):
            oof_ing_n5[m] = H.to_ingredients(t_n5.vocab, P[i], Gp[i], Mp[i], 0.35)

        X_tr, X_va = get_X(tr), get_X(va)
        ym = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
        yp = np.log1p(b.meals.loc[tr, "protein_g"].values.astype(np.float64))
        mod2 = EigenRidge(alphas=alphas, per_target=True, norm=norm).fit(X_tr, np.column_stack([ym, yp]))
        pred = np.expm1(mod2.predict(X_va))
        for i, m in enumerate(va):
            oof_mass_all[m] = float(max(pred[i, 0], 1.0))
            oof_prot_all[m] = float(max(pred[i, 1], 0.0))

    r_n5 = sc.score(oof_ing_n5)
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]
    ym_all = b.meals.loc[fit_ids, "total_mass_g"].values
    pm_all = np.array([oof_mass_all[m] for m in fit_ids])
    wm_all = 100.0 * np.abs(ym_all - pm_all).sum() / ym_all.sum()
    ym_jan = b.meals.loc[jan_ids, "total_mass_g"].values
    pm_jan = np.array([oof_mass_all[m] for m in jan_ids])
    wm_jan = 100.0 * np.abs(ym_jan - pm_jan).sum() / ym_jan.sum()
    yp_all = b.meals.loc[fit_ids, "protein_g"].values
    pp_all = np.array([oof_prot_all[m] for m in fit_ids])
    pmae_all = np.abs(yp_all - pp_all).mean()
    yp_jan = b.meals.loc[jan_ids, "protein_g"].values
    pp_jan = np.array([oof_prot_all[m] for m in jan_ids])
    pmae_jan = np.abs(yp_jan - pp_jan).mean()
    dim = get_X(fit_ids[:1]).shape[1]
    print(f"  {sname:36s} (d={dim:5d}, {time.time()-t0:4.1f}s): "
          f"n5k if1={r_n5['ingredient_f1']:.3f} gf1={r_n5['group_f1']:.3f} n5wM={r_n5['weight_wmape']:.1f}% | "
          f"all_wM={wm_all:.1f}% jan_wM={wm_jan:.1f}% | all_pMAE={pmae_all:.2f}g jan_pMAE={pmae_jan:.2f}g", flush=True)


def main():
    q_vis = ("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])
    q_base = ("qwen", ["vision_L23", "llm_L00_img"])
    d_base_912 = ("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])
    d_base_all = ("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean", "L09_cls", "L09_mean", "L12_cls", "L12_mean"])
    d_small_912 = ("dinov2-small", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])
    g_vis = ("gemma", ["vision_L11", "vision_L15", "llm_L00_img"])

    print("=== Phase 2A: Backbone & Normalization Sweep (5-fold CV on fit) ===", flush=True)
    eval_spec("qwen_base (zscore)", [q_base], norm="zscore", block_l2=False)
    eval_spec("qwen_vis_all (zscore)", [q_vis], norm="zscore", block_l2=False)
    eval_spec("qwen_vis_all (block_l2+center)", [q_vis], norm="center", block_l2=True)
    eval_spec("qwen_vis_all (zscore_l2)", [q_vis], norm="zscore_l2", block_l2=False)
    eval_spec("qwen_vis_all + dino_b_912 (zscore)", [q_vis, d_base_912], norm="zscore", block_l2=False)
    eval_spec("qwen_vis_all + dino_b_912 (blkL2)", [q_vis, d_base_912], norm="center", block_l2=True)
    eval_spec("qwen_vis_all + dino_b_all (zscore)", [q_vis, d_base_all], norm="zscore", block_l2=False)
    eval_spec("qwen_vis_all + dino_b_all (blkL2)", [q_vis, d_base_all], norm="center", block_l2=True)
    eval_spec("qwen_vis_all + dino_s_912 (blkL2)", [q_vis, d_small_912], norm="center", block_l2=True)
    eval_spec("qwen_vis_all + dino_b + gemma (blkL2)", [q_vis, d_base_all, g_vis], norm="center", block_l2=True)


if __name__ == "__main__":
    main()

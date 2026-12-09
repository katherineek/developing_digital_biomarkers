"""Test IRLS Exact-L1 Kernel Ridge + SigLIP-b384 + ProteinTable Tuning on 5-Fold CV (8 CPU threads).

Tests:
  1. Quick Stage-1 check of our newly extracted flip-averaged `siglip-b384` vs `siglip-b224`, `Qwen`, `DINOv2-base`!
  2. IRLS Exact-L1 Kernel Ridge (minimizes exact MAE in RKHS!) vs L2 Kernel Ridge vs QR50 vs HGB on Task 2 Protein!
  3. UpgradedProteinTable hyperparameters (src_shrink, raw USDA blend) on 5-fold CV!
"""
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
import v3_04_breakthrough_suite as v34
from common import bench, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer, load_all_gemini
from fast_utils import EigenKernelRidge, load_features_matrix, usda_protein_per_gram, weighted_median_scale


def fit_predict_irls_l1_kr(X_tr, y_tr, X_va, gamma=0.5, alpha=0.15, n_iter=7, eps=0.5):
    """Exact L1 (MAE) Kernel Ridge via Iteratively Reweighted Least Squares (IRLS) in RKHS!
    Solves: min_f sum_i |f(x_i) - y_i| + alpha * ||f||_H^2
    In dual form with weighted samples w_i = 1 / max(|r_i|, eps):
      (K + alpha * W^{-1}) c = y - b  (with intercept b = weighted median/mean)
    Takes ~0.15s for n=1,872!
    """
    sc = StandardScaler().fit(X_tr)
    Zt = np.clip(sc.transform(X_tr), -8, 8)
    Zv = np.clip(sc.transform(X_va), -8, 8)
    d_sc = float(np.mean(np.sum((Zt - Zt.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
    d2_tr = pv2.block_d2(Zt, Zt) / d_sc
    d2_va = pv2.block_d2(Zv, Zt) / d_sc
    K_tr = np.exp(-gamma * d2_tr)
    K_va = np.exp(-gamma * d2_va)

    n = len(y_tr)
    w = np.ones(n, dtype=np.float64)
    b = float(np.median(y_tr))
    c = np.zeros(n, dtype=np.float64)
    for _ in range(n_iter):
        # Solve (K + diag(alpha / w)) c = y - b
        # Symmetrized via W^{1/2}: (W^{1/2} K W^{1/2} + alpha I) u = W^{1/2}(y - b), c = W^{1/2} u
        sw = np.sqrt(w)
        A = (K_tr * sw[:, None]) * sw[None, :]
        A[np.diag_indices(n)] += alpha
        rhs = sw * (y_tr - b)
        u = np.linalg.solve(A, rhs)
        c = sw * u
        pred = b + K_tr @ c
        res = y_tr - pred
        # Update intercept b as weighted average / median of (y - K c)
        b = float(np.sum(w * (y_tr - K_tr @ c)) / np.sum(w))
        res = y_tr - (b + K_tr @ c)
        w = 1.0 / np.maximum(np.abs(res), eps)
        w = w / np.mean(w)  # keep alpha scale invariant!
    return np.clip(b + K_va @ c, 0.0, None)


def main():
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()

    # 1. Test UpgradedProteinTable hyperparameters on GT + Gemini lookups (5-fold CV, ~3s!)
    print("=" * 90)
    print("1. PROTEIN TABLE HYPERPARAMETER CHECK (5-FOLD CV, GEMINI LOOKUP & GT ORACLE)")
    print("=" * 90)
    yp_all = b.meals.loc[fit_ids, "protein_g"].values
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])
    for name, fn in [
        ("v2 EnhancedProteinTable (shrink=100)", lambda tr: pv2.EnhancedProteinTable(tr)),
        ("Upgraded (shrink=30, raw+usda25%)",    lambda tr: v34.UpgradedProteinTable(tr, src_shrink=30.0)),
        ("Upgraded (shrink=15, raw+usda25%)",    lambda tr: v34.UpgradedProteinTable(tr, src_shrink=15.0)),
        ("Upgraded (shrink=50, raw+usda25%)",    lambda tr: v34.UpgradedProteinTable(tr, src_shrink=50.0)),
    ]:
        gt_lk, gem_lk = {}, {}
        for tr, va in folds:
            tbl = fn(tr)
            for m in va:
                src = source_of(m)
                gt_d = {n: g for n, g in sc.truth[m] if n}
                gt_lk[m] = tbl.total(gt_d, src=src)
                gem_lk[m] = np.median([tbl.total(gem[p].get(m, ({}, None))[0], src=src) for p in pv2.PROMPTS])
        p_gt = np.array([gt_lk[m] for m in fit_ids])
        p_gm = np.array([gem_lk[m] for m in fit_ids])
        print(f"  {name:38s} | GT_tbl: n5={np.abs(p_gt[is_n5]-yp_all[is_n5]).mean():.3f}g ja={np.abs(p_gt[~is_n5]-yp_all[~is_n5]).mean():.3f}g | "
              f"Gem_lk: n5={np.abs(p_gm[is_n5]-yp_all[is_n5]).mean():.3f}g ja={np.abs(p_gm[~is_n5]-yp_all[~is_n5]).mean():.3f}g")

    # 2. Quick Stage-1 check of flip-averaged SigLIP-b384 vs SigLIP-b224 & Q+S384 vs Q+D!
    print("\n" + "=" * 90)
    print("2. SIGLIP-B384 (FLIP-AVG 384px) STAGE-1 CHECK (5-FOLD CV, dom_boost=1.0)")
    print("=" * 90)
    b_specs = {
        "q_early": [("qwen", ["vision_L05", "vision_L11"])],
        "q_mid":   [("qwen", ["vision_L17"])],
        "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
        "d_mid":   [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean"])],
        "d_late":  [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
        "s2_sem":  [("siglip-b224", ["pooler", "L12_mean"])],
        "s2_mid":  [("siglip-b224", ["L09_mean", "L12_std"])],
        "s3_sem":  [("siglip-b384", ["pooler", "L12_mean"])],
        "s3_mid":  [("siglip-b384", ["L09_mean", "L12_std"])],
    }
    blk = {k: load_features_matrix(sp, fit_ids) for k, sp in b_specs.items()}
    blk.update(v34.load_minilm(fit_ids))
    ym = b.meals.loc[fit_ids, "total_mass_g"].values.astype(np.float64)
    T_mp = np.column_stack([np.log1p(ym), np.sqrt(ym), np.log1p(yp_all), np.sqrt(np.maximum(yp_all, 0))])

    for lbl, wd in [
        ("1B: SigLIP-224",          {"s2_sem": 0.65, "s2_mid": 0.35}),
        ("1B: SigLIP-384 (flip)",   {"s3_sem": 0.65, "s3_mid": 0.35}),
        ("2B: Q + D_base + TXT",    {**{k: v*0.375 for k, v in pv2.W_Q.items()}, **{k: v*0.375 for k, v in pv2.W_D.items()}, "txt_all": 0.1625, "txt_items": 0.0875}),
        ("2B: Q + S384 + TXT",      {**{k: v*0.375 for k, v in pv2.W_Q.items()}, "s3_sem": 0.375*0.65, "s3_mid": 0.375*0.35, "txt_all": 0.1625, "txt_items": 0.0875}),
        ("2B: D_base + S384 + TXT", {**{k: v*0.375 for k, v in pv2.W_D.items()}, "s3_sem": 0.375*0.65, "s3_mid": 0.375*0.35, "txt_all": 0.1625, "txt_items": 0.0875}),
        ("3B: Q+D+S384 + TXT",      {**{k: v*0.25 for k, v in pv2.W_Q.items()}, **{k: v*0.25 for k, v in pv2.W_D.items()}, "s3_sem": 0.25*0.65, "s3_mid": 0.25*0.35, "txt_all": 0.1625, "txt_items": 0.0875}),
    ]:
        pm, pp = np.zeros(len(fit_ids)), np.zeros(len(fit_ids))
        for tr_ids, va_ids in folds:
            ti, vi = np.array([id_to_i[m] for m in tr_ids]), np.array([id_to_i[m] for m in va_ids])
            d2t, d2v, _, _ = pv2.precompute_block_kernels({k: blk[k][ti] for k in wd}, {k: blk[k][vi] for k in wd})
            Kt, Kv = v34.apply_dom_boost(*pv2.mkl_rbf(d2t, d2v, wd, 1.0), is_n5[ti], is_n5[vi], 1.0)
            lo, pr = pv2.solve_kr_loocv(Kt, Kv, T_mp[ti])
            mt = 0.5 * np.expm1(lo[:, 0]) + 0.5 * (np.maximum(lo[:, 1], 0) ** 2)
            mv = 0.5 * np.expm1(pr[:, 0]) + 0.5 * (np.maximum(pr[:, 1], 0) ** 2)
            for sf in (True, False):
                pm[vi[is_n5[vi] == sf]] = weighted_median_scale(ym[ti][is_n5[ti] == sf], np.maximum(mt[is_n5[ti] == sf], 1.0)) * mv[is_n5[vi] == sf]
            pp[vi] = np.clip(0.5 * np.expm1(pr[:, 2]) + 0.5 * (np.maximum(pr[:, 3], 0) ** 2), 0, 300)
        print(f"  {lbl:26s} | wM: n5={100*np.abs(pm[is_n5]-ym[is_n5]).sum()/ym[is_n5].sum():5.2f}% ja={100*np.abs(pm[~is_n5]-ym[~is_n5]).sum()/ym[~is_n5].sum():5.2f}% | "
              f"P: all={np.abs(pp-yp_all).mean():.3f}g n5={np.abs(pp[is_n5]-yp_all[is_n5]).mean():.3f}g ja={np.abs(pp[~is_n5]-yp_all[~is_n5]).mean():.3f}g")

    # 3. IRLS Exact-L1 Kernel Ridge vs L2 KR vs QR50 vs HGB on Protein!
    print("\n" + "=" * 90)
    print("3. IRLS EXACT-L1 KERNEL RIDGE ON PROTEIN STACKING (5-FOLD CV)")
    print("=" * 90)
    # Build clean 24-col protein matrix using Q+D+TXT (fast!)
    wd_qd = {**{k: v*0.375 for k, v in pv2.W_Q.items()}, **{k: v*0.375 for k, v in pv2.W_D.items()}, "txt_all": 0.1625, "txt_items": 0.0875}
    preds = {k: np.zeros(len(fit_ids)) for k in ("l2_kr_j", "l1_kr_j_a01", "l1_kr_j_a03", "l1_kr_s", "qr50_s", "hgb_j")}
    for fi, (tr_ids, va_ids) in enumerate(folds):
        ti, vi = np.array([id_to_i[m] for m in tr_ids]), np.array([id_to_i[m] for m in va_ids])
        d2t, d2v, _, _ = pv2.precompute_block_kernels({k: blk[k][ti] for k in wd_qd}, {k: blk[k][vi] for k in wd_qd})
        Kt, Kv = v34.apply_dom_boost(*pv2.mkl_rbf(d2t, d2v, wd_qd, 1.0), is_n5[ti], is_n5[vi], 1.0)
        lo, pr = pv2.solve_kr_loocv(Kt, Kv, np.column_stack([np.log1p(yp_all[ti]), np.sqrt(np.maximum(yp_all[ti], 0)), yp_all[ti], yp_all[ti] / np.maximum(ym[ti], 10.0), np.log1p(ym[ti])]))
        tbl = v34.UpgradedProteinTable(tr_ids, src_shrink=30.0)

        def mk_x(ids, arr):
            rows = []
            for i, m in enumerate(ids):
                src = source_of(m)
                mh = max(float(np.expm1(arr[i, 4])), 5.0)
                dirs, lks, lrs = [], [], []
                for p in pv2.PROMPTS:
                    gd, d = gem[p].get(m, ({}, None))
                    mp = max(float(sum(gd.values())), 10.0)
                    lk = float(tbl.total(gd, src=src))
                    dirs.append(float(d) if d is not None else lk)
                    lks.append(lk); lrs.append(lk * np.clip(mh / mp, 0.25, 4.0))
                rows.append([
                    float(src == "january"), mh, np.log(mh),
                    np.clip(np.expm1(arr[i, 0]), 0, 300), np.clip(max(arr[i, 1], 0)**2, 0, 300),
                    np.clip(arr[i, 2], 0, 300), np.clip(arr[i, 3], 0, 0.6) * mh,
                    dirs[0], dirs[1], dirs[2], np.median(dirs),
                    lks[0], lks[1], lks[2], np.median(lks),
                    lrs[0], lrs[1], lrs[2], np.median(lrs),
                ])
            return np.array(rows, dtype=np.float64)

        Xtr, Xva = mk_x(tr_ids, lo), mk_x(va_ids, pr)
        ytr = yp_all[ti]
        mk_l2 = EigenKernelRidge("rbf", 0.5, alphas=(0.03, 0.1, 0.3, 1.0, 3.0), per_target=True, norm="zscore").fit(
            Xtr, np.column_stack([np.sqrt(np.maximum(ytr, 0)), ytr]))
        pl2 = mk_l2.predict(Xva)
        preds["l2_kr_j"][vi] = np.clip(0.5 * (np.maximum(pl2[:, 0], 0)**2) + 0.5 * pl2[:, 1], 0, None)
        preds["l1_kr_j_a01"][vi] = fit_predict_irls_l1_kr(Xtr, ytr, Xva, gamma=0.5, alpha=0.10)
        preds["l1_kr_j_a03"][vi] = fit_predict_irls_l1_kr(Xtr, ytr, Xva, gamma=0.5, alpha=0.30)
        for sf, ga, al in [(True, 0.5, 0.15), (False, 0.4, 0.50)]:
            mt, mv = is_n5[ti] == sf, is_n5[vi] == sf
            preds["l1_kr_s"][vi[mv]] = fit_predict_irls_l1_kr(Xtr[mt], ytr[mt], Xva[mv], gamma=ga, alpha=al)
            sc_s = StandardScaler().fit(Xtr[mt])
            preds["qr50_s"][vi[mv]] = np.clip(QuantileRegressor(quantile=0.5, alpha=0.02 if sf else 0.04, solver="highs").fit(
                np.clip(sc_s.transform(Xtr[mt]), -8, 8), ytr[mt]).predict(np.clip(sc_s.transform(Xva[mv]), -8, 8)), 0, None)
        preds["hgb_j"][vi] = np.clip(HistGradientBoostingRegressor(loss="absolute_error", max_iter=350, learning_rate=0.03, max_leaf_nodes=14, min_samples_leaf=22, l2_regularization=3.0, random_state=fi).fit(Xtr, ytr).predict(Xva), 0, None)

    for k, arr in preds.items():
        print(f"  {k:16s} | ALL={np.abs(arr-yp_all).mean():.3f}g  n5={np.abs(arr[is_n5]-yp_all[is_n5]).mean():.3f}g  ja={np.abs(arr[~is_n5]-yp_all[~is_n5]).mean():.3f}g")
    # Blend checks
    for lbl, ks in [
        ("l2_kr_j + qr50_s",         ["l2_kr_j", "qr50_s"]),
        ("l1_kr_j_a03 + qr50_s",     ["l1_kr_j_a03", "qr50_s"]),
        ("l1_kr_s + qr50_s",         ["l1_kr_s", "qr50_s"]),
        ("l1_kr_j_a03 + qr50 + hgb", ["l1_kr_j_a03", "qr50_s", "hgb_j"]),
        ("l1_kr_s + qr50 + hgb",     ["l1_kr_s", "qr50_s", "hgb_j"]),
    ]:
        M = np.column_stack([preds[k] for k in ks])
        e_all = 0.0
        parts = {}
        for nm_s, msk in [("n5", is_n5), ("ja", ~is_n5)]:
            r = minimize(lambda w: np.abs(M[msk] @ w - yp_all[msk]).mean(), np.ones(len(ks))/len(ks),
                         bounds=[(0, 1)]*len(ks), constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
            parts[nm_s] = np.abs(M[msk] @ r.x - yp_all[msk]).mean()
            e_all += parts[nm_s] * msk.sum() / len(yp_all)
        print(f"  BLEND {lbl:26s} | ALL={e_all:.3f}g  n5={parts['n5']:.3f}g  ja={parts['ja']:.3f}g")
    print(f"\nElapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

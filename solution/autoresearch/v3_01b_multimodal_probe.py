"""Fast Multi-Modal Kernel & CKA Probe (5-fold CV on `fit`, ~25s).

Tests on pure Stage-1 (exact closed-form LOOCV / 5-fold CV):
  1. CKA similarity across all 4 vision backbones + MiniLM Gemini-Text embeddings.
  2. Every 1-backbone and 2-backbone vision combination on:
       - n5k ingredient F1, n5k mass wMAPE, jan mass wMAPE, n5k prot MAE, jan prot MAE, ALL food-group F1
  3. BIG IDEA 1: Domain-Aware Cross-Source Kernel: K_dom = K_img * (1 + gamma_s * I[same_source])
     Does sharing all 2,340 meals with source modulation improve january (and n5k) mass & protein?
  4. BIG IDEA 2: Multi-Modal Kernel (Vision + MiniLM Gemini-Text)
     Does fusing 1-2 vision backbones + Gemini-Text in ONE kernel crush 4 vision backbones?
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import pipeline_v2 as pv2
from common import HERE as SOL_HERE, bench, source_of
from cv_eval import get_cv_folds, get_fit_ids, get_scorer
from fast_utils import load_features_matrix, weighted_median_scale
from foodlab import heads as H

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
    return {k: z[k][sel].astype(np.float32) for k in ("gepa_txt", "wb_txt", "v1_txt", "items_only")}


def linear_cka(K1, K2):
    def center(K):
        mu = K.mean(0, keepdims=True)
        return K - mu - mu.T + K.mean()
    A, B = center(K1), center(K2)
    return float(np.sum(A * B) / (np.sqrt(np.sum(A * A) * np.sum(B * B)) + 1e-12))


def main():
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()

    blk_all = {bk: load_features_matrix(spec, fit_ids) for bk, spec in pv2.ALL_BLOCKS.items()}
    txt_all = load_minilm(fit_ids)
    blk_all["txt_all"] = np.hstack([txt_all["gepa_txt"], txt_all["wb_txt"], txt_all["v1_txt"]])
    blk_all["txt_items"] = txt_all["items_only"]

    D2_all, _, _, _ = pv2.precompute_block_kernels(blk_all, blk_all)
    n5_idx = [i for i, m in enumerate(fit_ids) if source_of(m) == "n5k"]
    ja_idx = [i for i, m in enumerate(fit_ids) if source_of(m) == "january"]

    # 1. CKA Matrix
    print("=" * 84)
    print("1. CKA MATRIX ACROSS 4 VISION BACKBONES + MINILM GEMINI-TEXT (RBF gamma=1.0)")
    print("=" * 84)
    b_weights = {
        "Q": pv2.W_Q, "D": pv2.W_D, "S": pv2.W_S, "C": pv2.W_C,
        "TXT": {"txt_all": 0.65, "txt_items": 0.35},
    }
    for sl, idx in [("ALL (2340)", None), ("n5k (1818)", n5_idx), ("january (522)", ja_idx)]:
        Ks = {bn: pv2.mkl_rbf(D2_all, D2_all, wb, 1.0, sub_tr=idx, sub_va=idx)[0] for bn, wb in b_weights.items()}
        print(f"\n  [{sl}]")
        cols = ("Q", "D", "S", "C", "TXT")
        print("        " + "  ".join(f"{c:>6s}" for c in cols))
        for c1 in cols:
            print(f"    {c1:>3s} " + "  ".join(f"{linear_cka(Ks[c1], Ks[c2]):6.3f}" for c2 in cols))

    # 2. Fast exact 5-fold CV Stage-1 evaluation of backbones, Domain-Aware kernel, and Multi-Modal kernel!
    print("\n" + "=" * 100)
    print("2. STAGE-1 KERNEL PROBE (5-FOLD CV): BACKBONES, DOMAIN-AWARE KERNEL, AND VISION+TEXT MULTIMODAL")
    print("=" * 100)
    ym = b.meals.loc[fit_ids, "total_mass_g"].values.astype(np.float64)
    yp = b.meals.loc[fit_ids, "protein_g"].values.astype(np.float64)
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])

    # Precompute 25-class food-group binary matrix across ALL 2,340 fit meals!
    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    Y_grp = np.zeros((len(fit_ids), len(all_groups)), dtype=np.float64)
    for i, m in enumerate(fit_ids):
        for g in sc.groups.get(m, set()):
            Y_grp[i, g2i[g]] = 1.0

    # Precompute n5k 215-vocab matrix
    n5_ids = [fit_ids[i] for i in n5_idx]
    t_n5 = H.Targets(b, n5_ids, k=215)
    Y_n5_all, _, _ = t_n5.matrices(n5_ids)
    n5_local = {m: i for i, m in enumerate(n5_ids)}

    T_joint = np.column_stack([
        np.log1p(ym), np.sqrt(ym),
        np.log1p(yp), np.sqrt(np.maximum(yp, 0)), yp,
        Y_grp,
    ])

    def eval_kernel_spec(label, w_dict, gamma=1.0, dom_boost=0.0):
        pred_m = np.zeros(len(fit_ids))
        pred_p = np.zeros(len(fit_ids))
        pred_g = np.zeros((len(fit_ids), len(all_groups)))
        pred_n5_f1 = []

        for tr_ids, va_ids in folds:
            tr_i = np.array([id_to_i[m] for m in tr_ids])
            va_i = np.array([id_to_i[m] for m in va_ids])
            btr = {bk: blk_all[bk][tr_i] for bk in w_dict}
            bte = {bk: blk_all[bk][va_i] for bk in w_dict}
            d2t, d2v, _, _ = pv2.precompute_block_kernels(btr, bte)
            Ktr, Kte = pv2.mkl_rbf(d2t, d2v, w_dict, gamma)

            if dom_boost > 0:
                s_tr = is_n5[tr_i][:, None]
                s_va = is_n5[va_i][:, None]
                same_tr = (s_tr == s_tr.T).astype(np.float64)
                same_va = (s_va == s_tr.T).astype(np.float64)
                Ktr = Ktr * (1.0 + dom_boost * same_tr) / (1.0 + dom_boost)
                Kte = Kte * (1.0 + dom_boost * same_va) / (1.0 + dom_boost)

            lo, pr = pv2.solve_kr_loocv(Ktr, Kte, T_joint[tr_i])
            # Calibrate log mass per source via weighted median
            m_tr_hat = 0.5 * np.expm1(lo[:, 0]) + 0.5 * (np.maximum(lo[:, 1], 0) ** 2)
            m_va_hat = 0.5 * np.expm1(pr[:, 0]) + 0.5 * (np.maximum(pr[:, 1], 0) ** 2)
            for sflag in (True, False):
                mtr_s = is_n5[tr_i] == sflag
                mva_s = is_n5[va_i] == sflag
                sc_s = weighted_median_scale(ym[tr_i][mtr_s], np.maximum(m_tr_hat[mtr_s], 1.0))
                pred_m[va_i[mva_s]] = sc_s * m_va_hat[mva_s]

            pred_p[va_i] = np.clip(0.5 * np.expm1(pr[:, 2]) + 0.5 * (np.maximum(pr[:, 3], 0) ** 2), 0, 300)
            pred_g[va_i] = pr[:, 5:]

            # n5k ingr F1 on n5k subset only
            tr5 = [j for j, m in enumerate(tr_ids) if source_of(m) == "n5k"]
            va5 = [j for j, m in enumerate(va_ids) if source_of(m) == "n5k"]
            Y5_tr = Y_n5_all[[n5_local[tr_ids[j]] for j in tr5]]
            Y5_va = Y_n5_all[[n5_local[va_ids[j]] for j in va5]]
            _, pr5 = pv2.solve_kr_loocv(Ktr[np.ix_(tr5, tr5)], Kte[np.ix_(va5, tr5)], Y5_tr)
            pb = (pr5 > 0.35).astype(float)
            tp = (pb * Y5_va).sum(1)
            f1 = np.where(pb.sum(1) + Y5_va.sum(1) > 0, 2 * tp / np.maximum(pb.sum(1) + Y5_va.sum(1), 1), 1.0)
            pred_n5_f1.extend(f1.tolist())

        # Group F1 at threshold 0.40
        gb = (pred_g > 0.40).astype(float)
        tp_g = (gb * Y_grp).sum(1)
        gf1_all = np.mean(np.where(gb.sum(1) + Y_grp.sum(1) > 0, 2 * tp_g / np.maximum(gb.sum(1) + Y_grp.sum(1), 1), 1.0))
        gf1_ja = np.mean(np.where(gb[~is_n5].sum(1) + Y_grp[~is_n5].sum(1) > 0,
                                  2 * tp_g[~is_n5] / np.maximum(gb[~is_n5].sum(1) + Y_grp[~is_n5].sum(1), 1), 1.0))

        wm_n5 = 100 * np.abs(pred_m[is_n5] - ym[is_n5]).sum() / ym[is_n5].sum()
        wm_ja = 100 * np.abs(pred_m[~is_n5] - ym[~is_n5]).sum() / ym[~is_n5].sum()
        pm_n5 = np.abs(pred_p[is_n5] - yp[is_n5]).mean()
        pm_ja = np.abs(pred_p[~is_n5] - yp[~is_n5]).mean()
        pm_all = np.abs(pred_p - yp).mean()
        print(f"  {label:30s} | n5F1={np.mean(pred_n5_f1):.4f} | gF1={gf1_all:.4f} (ja={gf1_ja:.4f}) | "
              f"wM: n5={wm_n5:5.2f}% ja={wm_ja:5.2f}% | P_MAE: all={pm_all:5.3f} n5={pm_n5:5.3f} ja={pm_ja:5.3f}", flush=True)

    def combine(bns, txt_w=0.0):
        w = {}
        vw = (1.0 - txt_w) / max(len(bns), 1)
        for bn in bns:
            wb = {"Q": pv2.W_Q, "D": pv2.W_D, "S": pv2.W_S, "C": pv2.W_C}[bn]
            for bk, val in wb.items():
                w[bk] = val * vw
        if txt_w > 0:
            w["txt_all"] = 0.65 * txt_w
            w["txt_items"] = 0.35 * txt_w
        return w

    # Single & multi-backbone vision only
    for name, bns in [
        ("1B: Qwen", ["Q"]), ("1B: DINOv2", ["D"]), ("1B: SigLIP-224", ["S"]), ("1B: ConvNeXt", ["C"]),
        ("2B: Q+D", ["Q", "D"]), ("2B: Q+S", ["Q", "S"]), ("2B: Q+C", ["Q", "C"]), ("2B: D+S", ["D", "S"]),
        ("3B: Q+D+S", ["Q", "D", "S"]), ("4B: Q+D+S+C", ["Q", "D", "S", "C"]),
    ]:
        eval_kernel_spec(name, combine(bns), gamma=1.0, dom_boost=0.0)

    print("-" * 100)
    # Domain-aware kernel boost on Q+S and Q+D+S+C!
    for db in (0.5, 1.5, 3.0):
        eval_kernel_spec(f"2B Q+S + dom_boost={db}", combine(["Q", "S"]), gamma=1.0, dom_boost=db)
    for db in (0.5, 1.5):
        eval_kernel_spec(f"4B QDSC + dom_boost={db}", combine(["Q", "D", "S", "C"]), gamma=1.0, dom_boost=db)

    print("-" * 100)
    # Multi-Modal Kernel (Vision + MiniLM Gemini-Text)!!
    eval_kernel_spec("TXT only (MiniLM Gemini)", {"txt_all": 0.65, "txt_items": 0.35}, gamma=1.0, dom_boost=0.5)
    for bns, nm in [(["Q"], "1B Q"), (["Q", "S"], "2B Q+S"), (["Q", "D"], "2B Q+D"), (["Q", "D", "S", "C"], "4B QDSC")]:
        for tw in (0.25, 0.40):
            eval_kernel_spec(f"{nm} + TXT(w={tw}) + dom=1.0", combine(bns, txt_w=tw), gamma=1.0, dom_boost=1.0)

    print(f"\nElapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

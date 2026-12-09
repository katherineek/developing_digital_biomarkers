"""Fast 5-Fold CV Stage-1 Benchmark of Flagship High-Res Backbones (1B vs 2B vs 4B) + MiniLM-Text.

Compares:
  - 1-Backbone: Qwen, DINOv2-base, SigLIP-b384, SigLIP-SO400M-384, DINOv2-Large
  - 2-Backbone: Q+D_base, Q+D_large, Q+S384, Q+SO400M, SO400M+D_large, S384+D_large
  - Reference:  Old 4-Backbone (Q+D_base+S224+C224)
Both pure-vision AND multimodal (+ MiniLM Gemini-Text + dom_boost=1.0).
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

EXT_BLOCKS = {
    # Existing workshop / v2 blocks
    "q_early": [("qwen", ["vision_L05", "vision_L11"])],
    "q_mid":   [("qwen", ["vision_L17"])],
    "q_late":  [("qwen", ["vision_L23", "llm_L00_img"])],
    "d_mid":   [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean"])],
    "d_late":  [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
    "s_sem":   [("siglip-b224", ["pooler", "L12_mean"])],
    "s_mid":   [("siglip-b224", ["L09_mean", "L12_std"])],
    "c_s3":    [("convnext-b224", ["S3_mean"])],
    "c_s4":    [("convnext-b224", ["pooler", "S4_mean", "S4_max"])],
    # New GPU high-res flip-averaged backbones!
    "s384_sem": [("siglip-b384", ["pooler", "L12_mean"])],
    "s384_mid": [("siglip-b384", ["L09_mean", "L12_std"])],
    "so_mid":   [("siglip-so400m-384", ["L18_mean", "L24_mean"])],
    "so_late":  [("siglip-so400m-384", ["pooler", "L27_mean", "L27_std"])],
    "dl_mid":   [("dinov2-large", ["L12_cls", "L12_mean", "L18_cls", "L18_mean"])],
    "dl_late":  [("dinov2-large", ["L24_cls", "L24_mean"])],
}

BN_WEIGHTS = {
    "Q":      {"q_early": 0.20, "q_mid": 0.30, "q_late": 0.50},
    "D":      {"d_mid": 0.35, "d_late": 0.65},
    "S224":   {"s_sem": 0.65, "s_mid": 0.35},
    "C224":   {"c_s3": 0.35, "c_s4": 0.65},
    "S384":   {"s384_sem": 0.65, "s384_mid": 0.35},
    "SO400M": {"so_mid": 0.35, "so_late": 0.65},
    "DL":     {"dl_mid": 0.40, "dl_late": 0.60},
}


def load_minilm(ids):
    z = np.load(os.path.join(SOL_HERE, "cache", "features", "gemini_minilm_all.npz"))
    idx = {str(m): i for i, m in enumerate(z["ids"])}
    sel = [idx[m] for m in ids]
    return {
        "txt_all": np.hstack([z["gepa_txt"][sel], z["wb_txt"][sel], z["v1_txt"][sel]]).astype(np.float32),
        "txt_items": z["items_only"][sel].astype(np.float32),
    }


def main():
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()

    # Load all available blocks
    blk_all = {}
    avail_bns = set()
    for bn, wb in BN_WEIGHTS.items():
        ok = True
        for bk in wb:
            try:
                blk_all[bk] = load_features_matrix(EXT_BLOCKS[bk], fit_ids)
            except Exception as e:
                print(f"  [skip {bn}: {e}]", flush=True)
                ok = False
                break
        if ok:
            avail_bns.add(bn)
    blk_all.update(load_minilm(fit_ids))
    print("Available backbones:", sorted(avail_bns), flush=True)

    ym = b.meals.loc[fit_ids, "total_mass_g"].values.astype(np.float64)
    yp = b.meals.loc[fit_ids, "protein_g"].values.astype(np.float64)
    is_n5 = np.array([source_of(m) == "n5k" for m in fit_ids])
    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}
    Y_grp = np.zeros((len(fit_ids), len(all_groups)), dtype=np.float64)
    for i, m in enumerate(fit_ids):
        for g in sc.groups.get(m, set()):
            Y_grp[i, g2i[g]] = 1.0

    n5_ids = [fit_ids[i] for i in range(len(fit_ids)) if is_n5[i]]
    t_n5 = H.Targets(b, n5_ids, k=215)
    Y_n5_all, _, _ = t_n5.matrices(n5_ids)
    n5_local = {m: i for i, m in enumerate(n5_ids)}

    T_joint = np.column_stack([np.log1p(ym), np.sqrt(ym), np.log1p(yp), np.sqrt(np.maximum(yp, 0)), yp, Y_grp])

    def combine(bns, txt_w=0.0):
        w = {}
        vw = (1.0 - txt_w) / len(bns)
        for bn in bns:
            for bk, val in BN_WEIGHTS[bn].items():
                w[bk] = val * vw
        if txt_w > 0:
            w["txt_all"] = 0.65 * txt_w
            w["txt_items"] = 0.35 * txt_w
        return w

    def eval_spec(label, bns, txt_w=0.0, dom_boost=1.0):
        if not all(bn in avail_bns for bn in bns):
            return
        w_dict = combine(bns, txt_w)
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
            Ktr, Kte = pv2.mkl_rbf(d2t, d2v, w_dict, 1.0)
            if dom_boost > 0:
                s_tr, s_va = is_n5[tr_i][:, None], is_n5[va_i][:, None]
                Ktr = Ktr * (1.0 + dom_boost * (s_tr == s_tr.T)) / (1.0 + dom_boost)
                Kte = Kte * (1.0 + dom_boost * (s_va == s_tr.T)) / (1.0 + dom_boost)
            lo, pr = pv2.solve_kr_loocv(Ktr, Kte, T_joint[tr_i])
            m_tr = 0.5 * np.expm1(lo[:, 0]) + 0.5 * (np.maximum(lo[:, 1], 0) ** 2)
            m_va = 0.5 * np.expm1(pr[:, 0]) + 0.5 * (np.maximum(pr[:, 1], 0) ** 2)
            for sf in (True, False):
                mt, mv = is_n5[tr_i] == sf, is_n5[va_i] == sf
                pred_m[va_i[mv]] = weighted_median_scale(ym[tr_i][mt], np.maximum(m_tr[mt], 1.0)) * m_va[mv]
            pred_p[va_i] = np.clip(0.5 * np.expm1(pr[:, 2]) + 0.5 * (np.maximum(pr[:, 3], 0) ** 2), 0, 300)
            pred_g[va_i] = pr[:, 5:]

            tr5 = [j for j, m in enumerate(tr_ids) if source_of(m) == "n5k"]
            va5 = [j for j, m in enumerate(va_ids) if source_of(m) == "n5k"]
            Y5_tr = Y_n5_all[[n5_local[tr_ids[j]] for j in tr5]]
            Y5_va = Y_n5_all[[n5_local[va_ids[j]] for j in va5]]
            _, pr5 = pv2.solve_kr_loocv(Ktr[np.ix_(tr5, tr5)], Kte[np.ix_(va5, tr5)], Y5_tr)
            pb = (pr5 > 0.35).astype(float)
            tp = (pb * Y5_va).sum(1)
            pred_n5_f1.extend(np.where(pb.sum(1) + Y5_va.sum(1) > 0, 2 * tp / np.maximum(pb.sum(1) + Y5_va.sum(1), 1), 1.0).tolist())

        gb = (pred_g > 0.40).astype(float)
        tp_g = (gb * Y_grp).sum(1)
        gf1_all = np.mean(np.where(gb.sum(1) + Y_grp.sum(1) > 0, 2 * tp_g / np.maximum(gb.sum(1) + Y_grp.sum(1), 1), 1.0))
        gf1_ja = np.mean(np.where(gb[~is_n5].sum(1) + Y_grp[~is_n5].sum(1) > 0, 2 * tp_g[~is_n5] / np.maximum(gb[~is_n5].sum(1) + Y_grp[~is_n5].sum(1), 1), 1.0))
        wm_n5 = 100 * np.abs(pred_m[is_n5] - ym[is_n5]).sum() / ym[is_n5].sum()
        wm_ja = 100 * np.abs(pred_m[~is_n5] - ym[~is_n5]).sum() / ym[~is_n5].sum()
        pm_all, pm_n5, pm_ja = np.abs(pred_p - yp).mean(), np.abs(pred_p[is_n5] - yp[is_n5]).mean(), np.abs(pred_p[~is_n5] - yp[~is_n5]).mean()
        print(f"  {label:32s} | n5F1={np.mean(pred_n5_f1):.4f} | gF1={gf1_all:.4f} (ja={gf1_ja:.4f}) | "
              f"wM: n5={wm_n5:5.2f}% ja={wm_ja:5.2f}% | P: all={pm_all:5.3f} n5={pm_n5:5.3f} ja={pm_ja:5.3f}", flush=True)

    print("=" * 108)
    print("A. PURE VISION ONLY (dom_boost=1.0)")
    print("=" * 108)
    for lbl, bns in [
        ("1B: Qwen", ["Q"]),
        ("1B: DINOv2-base", ["D"]),
        ("1B: SigLIP-b384", ["S384"]),
        ("1B: SigLIP-SO400M-384", ["SO400M"]),
        ("1B: DINOv2-Large", ["DL"]),
        ("2B: Q + D_base", ["Q", "D"]),
        ("2B: Q + D_large", ["Q", "DL"]),
        ("2B: Q + S384", ["Q", "S384"]),
        ("2B: Q + SO400M", ["Q", "SO400M"]),
        ("2B: SO400M + D_large", ["SO400M", "DL"]),
        ("2B: S384 + D_large", ["S384", "DL"]),
        ("4B OLD: Q+D+S224+C224", ["Q", "D", "S224", "C224"]),
    ]:
        eval_spec(lbl, bns, txt_w=0.0, dom_boost=1.0)

    print("\n" + "=" * 108)
    print("B. MULTIMODAL (+ MiniLM Gemini-Text w=0.25, dom_boost=1.0)")
    print("=" * 108)
    for lbl, bns in [
        ("1B: Q + TXT", ["Q"]),
        ("1B: SO400M + TXT", ["SO400M"]),
        ("1B: D_large + TXT", ["DL"]),
        ("2B: Q + D_base + TXT", ["Q", "D"]),
        ("2B: Q + D_large + TXT", ["Q", "DL"]),
        ("2B: Q + SO400M + TXT", ["Q", "SO400M"]),
        ("2B: SO400M + D_large + TXT", ["SO400M", "DL"]),
        ("3B: Q + SO400M + D_large + TXT", ["Q", "SO400M", "DL"]),
        ("4B OLD: Q+D+S224+C224 + TXT", ["Q", "D", "S224", "C224"]),
    ]:
        eval_spec(lbl, bns, txt_w=0.25, dom_boost=1.0)

    print(f"\nElapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

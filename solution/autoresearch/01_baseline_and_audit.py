"""Phase 1: Fast exact baseline 5-fold CV on `fit` + deep error analysis + backbone audit."""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

import stack  # noqa: E402
from common import bench, source_of  # noqa: E402
from cv_eval import eval_cv, get_cv_folds, get_fit_ids, get_scorer, load_all_gemini  # noqa: E402
from fast_utils import EigenRidge, FastProteinTable, fast_mention_features, load_features_matrix  # noqa: E402
from foodlab import heads as H  # noqa: E402
from matching import matched_pairs, normalise  # noqa: E402

PROMPTS = ["gepa", "workshop_base", "v1"]
JAN_PROMPT = "gepa"
BASE_SPEC = [("qwen", ["vision_L23", "llm_L00_img"])]


def fast_baseline_build(pool, test):
    """Exact mathematical equivalent of stack.build, accelerated with EigenRidge + shared FoodDB."""
    b = bench()
    table = FastProteinTable(pool)
    X_pool = load_features_matrix(BASE_SPEC, pool)
    X_test = load_features_matrix(BASE_SPEC, test)
    gem = load_all_gemini()
    n5_pool = [m for m in pool if source_of(m) == "n5k"]
    i5 = [pool.index(m) for m in n5_pool]

    def fit_ridge_head(X, ids, targets, alpha=100.0):
        Y, G, M = targets.matrices(ids)
        T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
        m = EigenRidge(alphas=(alpha,), norm="zscore").fit(X, T)
        return m, Y.shape[1]

    def pred_ridge_head(m, k, X):
        out = m.predict(X)
        return out[:, :k].clip(0, 1).astype(np.float32), np.expm1(out[:, k:2 * k]).astype(np.float32), np.expm1(out[:, -1]).astype(np.float32)

    def oof_ridge_head(X, ids, targets, k=5):
        P = np.zeros((len(ids), len(targets.vocab)), np.float32)
        Gp, Mp = np.zeros_like(P), np.zeros(len(ids), np.float32)
        for tr, te in KFold(k, shuffle=True, random_state=0).split(ids):
            h, nv = fit_ridge_head(X[tr], [ids[i] for i in tr], targets)
            P[te], Gp[te], Mp[te] = pred_ridge_head(h, nv, X[te])
        return P, Gp, Mp

    # head A: all pool -> total weight
    t_all = H.Targets(b, pool, k=200)
    _, _, Mpp = oof_ridge_head(X_pool, pool, t_all)
    h_all, nv_all = fit_ridge_head(X_pool, pool, t_all)
    _, _, Mpt = pred_ridge_head(h_all, nv_all, X_test)

    # head B: n5k only -> presence, grams, total
    targets = H.Targets(b, n5_pool, k=200)
    P5, G5, M5 = oof_ridge_head(X_pool[i5], n5_pool, targets)
    Pp = np.zeros((len(pool), len(targets.vocab)), np.float32)
    Gpp = np.zeros_like(Pp)
    M5p = Mpp.copy()
    Pp[i5], Gpp[i5], M5p[i5] = P5, G5, M5
    h_n5, nv_n5 = fit_ridge_head(X_pool[i5], n5_pool, targets)
    Pt, Gpt, M5t = pred_ridge_head(h_n5, nv_n5, X_test)

    # Fuser
    _, _, Cp = fast_mention_features(gem, pool, targets.vocab)
    _, _, Ct = fast_mention_features(gem, test, targets.vocab)
    Yp, _, _ = targets.matrices(n5_pool)
    fuser = stack.Fuser().fit(Pp[i5], Cp[i5], Yp)
    Pp, Pt = fuser.predict(Pp, Cp), fuser.predict(Pt, Ct)

    # January
    w = 0.5
    def jan_total(m, head_mass):
        g = sum(gem[JAN_PROMPT][m][0].values())
        return float(np.exp((1 - w) * np.log(max(g, 1)) + w * np.log(max(head_mass, 1))))

    jan = [i for i, m in enumerate(pool) if source_of(m) == "january" and gem[JAN_PROMPT][m][0]]
    jan_scale = float(np.median([b.meals.at[pool[i], "total_mass_g"] / jan_total(pool[i], Mpp[i]) for i in jan]))

    def ingredients(ids, P, Gp, M5, Mall):
        out = {}
        for i, m in enumerate(ids):
            g = gem[JAN_PROMPT][m][0]
            if source_of(m) == "january" and g:
                tot = jan_scale * jan_total(m, Mall[i])
                s = sum(g.values()) or 1
                out[m] = {n: round(v * tot / s, 1) for n, v in g.items()}
            else:
                out[m] = H.to_ingredients(targets.vocab, P[i], Gp[i], M5[i], 0.40)
        return out

    ing_pool = ingredients(pool, Pp, Gpp, M5p, Mpp)
    ing_test = ingredients(test, Pt, Gpt, M5t, Mpt)

    # Protein stacker
    y_pool = b.meals.loc[pool, "protein_g"].values
    ridge_p = np.zeros(len(pool))
    for tr, te in KFold(5, shuffle=True, random_state=1).split(pool):
        rp_mod = EigenRidge(alphas=(300.0,), norm="zscore").fit(X_pool[tr], np.log1p(y_pool[tr]))
        ridge_p[te] = np.expm1(rp_mod.predict(X_pool[te]))
    ridge_t = np.expm1(EigenRidge(alphas=(300.0,), norm="zscore").fit(X_pool, np.log1p(y_pool)).predict(X_test))

    def pfeats(ids, ing, Mp, rp):
        rows = []
        for i, m in enumerate(ids):
            r = {"january": float(source_of(m) == "january"), "head_mass": float(Mp[i]),
                 "final_lookup": table.total(ing[m]), "ridge_protein": float(rp[i])}
            for p in PROMPTS:
                g, d = gem[p][m]
                lk = table.total(g)
                r[p + "_direct"] = d if d is not None else lk
                r[p + "_lookup"] = lk
                r[p + "_mass"] = sum(g.values())
            rows.append(r)
        return pd.DataFrame(rows)

    Fp, Ft = pfeats(pool, ing_pool, Mpp, ridge_p), pfeats(test, ing_test, Mpt, ridge_t)
    gbm = HistGradientBoostingRegressor(loss="absolute_error", max_iter=400, learning_rate=0.04,
                                        max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                        random_state=0).fit(Fp, y_pool)
    prot = np.clip(gbm.predict(Ft), 0, None)
    return ing_test, dict(zip(test, prot.round(1)))


def main():
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    gem = load_all_gemini()

    print("=== 1. BASELINE 5-FOLD CV ON FIT (2,340 meals) ===", flush=True)
    res, oof_ing, oof_prot = eval_cv(fast_baseline_build, "baseline_stack_v0", "exact stack.py default config")

    print("\n=== 2. VOCABULARY COVERAGE AUDIT ON FIT ===", flush=True)
    n5_ids = [m for m in fit_ids if source_of(m) == "n5k"]
    jan_ids = [m for m in fit_ids if source_of(m) == "january"]
    comps = b.components[b.components.component != "deprecated"]
    for label, sub in [("n5k", n5_ids), ("january", jan_ids), ("all", fit_ids)]:
        cnt = comps[comps.meal_id.isin(set(sub))].component.value_counts()
        tot = cnt.sum()
        parts = [f"K={k}:{cnt.iloc[:k].sum()/tot:.3f}" for k in (100, 150, 200, 250, 300, 400, 500) if k <= len(cnt)]
        print(f"  {label:8s}: unique={len(cnt):4d}, count>=2:{(cnt>=2).sum():4d}, count>=3:{(cnt>=3).sum():4d} | " + " ".join(parts), flush=True)

    print("\n=== 3. ERROR ANALYSIS (OOF ON FIT) ===", flush=True)
    for src, sub in [("n5k", n5_ids), ("january", jan_ids)]:
        missed_c = collections.Counter()
        halluc_c = collections.Counter()
        unmapped_c = collections.Counter()
        missed_in_gem = 0
        missed_tot = 0
        top200 = set(normalise(x) for x in comps[comps.meal_id.isin(set(n5_ids))].component.value_counts().index[:200])
        missed_oov = 0
        missed_oov_in_gem = 0
        true_masses, pred_masses = [], []
        for m in sub:
            r = sc.meal(m, oof_ing[m])
            true_masses.append(r["true_g"])
            pred_masses.append(r["pred_g"])
            g_all = set()
            for p in PROMPTS:
                g_all.update(gem[p][m][0].keys())
            for x in r["missed_names"]:
                missed_c[x] += 1
                missed_tot += 1
                in_g = bool(matched_pairs([x], list(g_all))) if g_all else False
                if in_g:
                    missed_in_gem += 1
                if x not in top200:
                    missed_oov += 1
                    if in_g:
                        missed_oov_in_gem += 1
            for x in r["hallucinated_names"]:
                halluc_c[x] += 1
            for k in oof_ing[m]:
                if sc.mapper(k) == "unmapped":
                    unmapped_c[k] += 1
        tm, pm = np.array(true_masses), np.array(pred_masses)
        print(f"\n--- {src} (n={len(sub)}) ---", flush=True)
        print(f"  missed={missed_tot} (in_any_gemini={missed_in_gem}, {100*missed_in_gem/max(missed_tot,1):.1f}%), "
              f"OOV_of_top200={missed_oov} (in_any_gemini={missed_oov_in_gem})", flush=True)
        print(f"  mass: true_mean={tm.mean():.1f}, pred_mean={pm.mean():.1f}, bias={(pm-tm).mean():+.1f}, "
              f"median_ratio={np.median(tm/np.maximum(pm,1)):.3f}", flush=True)
        print("  Top 15 missed:", missed_c.most_common(15), flush=True)
        print("  Top 15 halluc:", halluc_c.most_common(15), flush=True)
        if unmapped_c:
            print(f"  Unmapped total={sum(unmapped_c.values())}, top 15:", unmapped_c.most_common(15), flush=True)

    print("\n=== 4. JANUARY GEMINI 3-PROMPT COMPARISON ON FIT ===", flush=True)
    for p in PROMPTS:
        preds = {m: gem[p][m][0] for m in jan_ids}
        r = sc.score(preds)
        print(f"  {p:15s}: if1={r['ingredient_f1']:.3f} gf1={r['group_f1']:.3f} wmape={r['weight_wmape']:.1f}% "
              f"missed={r['missed']} halluc={r['hallucinated']}", flush=True)

    print("\n=== 5. BACKBONE AUDIT ON FIT (5-fold CV, EigenRidge LOOCV alpha) ===", flush=True)
    folds = get_cv_folds()
    specs = {
        "qwen_base(v23+l00)": [("qwen", ["vision_L23", "llm_L00_img"])],
        "qwen_v17_v23_l00": [("qwen", ["vision_L17", "vision_L23", "llm_L00_img"])],
        "qwen_vis_all(05,11,17,23+l00)": [("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])],
        "qwen_llm_deep(+l14+l28)": [("qwen", ["vision_L23", "llm_L00_img", "llm_L14_img", "llm_L28_img", "llm_L28_last"])],
        "dinov2-base(L09+L12)": [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
        "dinov2-small(L09+L12)": [("dinov2-small", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
        "gemma(v15+l00)": [("gemma", ["vision_L15", "llm_L00_img"])],
        "qwen+dino_base": [("qwen", ["vision_L23", "llm_L00_img"]), ("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
        "qwen+dino_small": [("qwen", ["vision_L23", "llm_L00_img"]), ("dinov2-small", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])],
        "qwen+gemma(v15+l00)": [("qwen", ["vision_L23", "llm_L00_img"]), ("gemma", ["vision_L15", "llm_L00_img"])],
        "qwen+dino_base+gemma": [("qwen", ["vision_L23", "llm_L00_img"]), ("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"]), ("gemma", ["vision_L15", "llm_L00_img"])],
    }
    alphas = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    for sname, spec in specs.items():
        t0 = time.time()
        oof_ing_n5, oof_mass_all, oof_prot_all = {}, {}, {}
        for tr, va in folds:
            tr_n5 = [m for m in tr if source_of(m) == "n5k"]
            va_n5 = [m for m in va if source_of(m) == "n5k"]
            X_tr_n5 = load_features_matrix(spec, tr_n5)
            X_va_n5 = load_features_matrix(spec, va_n5)
            t_n5 = H.Targets(b, tr_n5, k=200)
            Y, G, M = t_n5.matrices(tr_n5)
            T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
            mod = EigenRidge(alphas=alphas, per_target=True, norm="zscore").fit(X_tr_n5, T)
            out = mod.predict(X_va_n5)
            k = Y.shape[1]
            P, Gp, Mp = out[:, :k].clip(0, 1), np.expm1(out[:, k:2*k]), np.expm1(out[:, -1])
            for i, m in enumerate(va_n5):
                oof_ing_n5[m] = H.to_ingredients(t_n5.vocab, P[i], Gp[i], Mp[i], 0.40)

            X_tr = load_features_matrix(spec, tr)
            X_va = load_features_matrix(spec, va)
            ym = np.log1p(b.meals.loc[tr, "total_mass_g"].values.astype(np.float64))
            yp = np.log1p(b.meals.loc[tr, "protein_g"].values.astype(np.float64))
            mod2 = EigenRidge(alphas=alphas, per_target=True, norm="zscore").fit(X_tr, np.column_stack([ym, yp]))
            pred = np.expm1(mod2.predict(X_va))
            for i, m in enumerate(va):
                oof_mass_all[m] = float(max(pred[i, 0], 1.0))
                oof_prot_all[m] = float(max(pred[i, 1], 0.0))

        r_n5 = sc.score(oof_ing_n5)
        ym_all = b.meals.loc[fit_ids, "total_mass_g"].values
        pm_all = np.array([oof_mass_all[m] for m in fit_ids])
        wmape_all = 100.0 * np.abs(ym_all - pm_all).sum() / ym_all.sum()
        yp_all = b.meals.loc[fit_ids, "protein_g"].values
        pp_all = np.array([oof_prot_all[m] for m in fit_ids])
        pmae_all = np.abs(yp_all - pp_all).mean()
        dim = load_features_matrix(spec, fit_ids[:1]).shape[1]
        print(f"  {sname:32s} (d={dim:5d}, {time.time()-t0:4.1f}s): n5k if1={r_n5['ingredient_f1']:.3f} gf1={r_n5['group_f1']:.3f} "
              f"n5_wM={r_n5['weight_wmape']:.1f}% | all_mass_wM={wmape_all:.1f}% all_prot_MAE={pmae_all:.2f}g", flush=True)


if __name__ == "__main__":
    main()

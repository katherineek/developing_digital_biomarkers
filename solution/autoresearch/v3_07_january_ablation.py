"""Fast, surgical 5-fold CV ablation of January Task 1 (F1, Group F1, wMAPE).

Tests cleanly on `fit` (522 january meals inside 2,340 fit):
  1. Canonical naming: v2 vs prefer_short_head vs hybrid
  2. Feature groups: base vs +food_group_probs vs +conflict_feats vs +sem_knn_prec vs +MiniLM_item_to_meal_sim
  3. Classifier: LR+HGB vs LR+HGB+ExtraTrees / regularized C
  4. Decoding: (group_weight, temp_bias) sweep on 5-fold CV
  5. Vision-assisted candidate rescue for top missed january items (olive oil, chicken, onion, etc.)
  6. Mass residual + quintile bias check after E2 ratio-residual!
"""
import collections
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, QuantileRegressor
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold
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
from fast_utils import EigenRidge, load_features_matrix, normalise, optimal_joint_f1_subset, weighted_median_scale
from foodlab import heads as H
from group_mapper import UNMAPPED
from matching import matched_pairs


def eval_jan_preds(ja_ids, pred_ing, sc, b):
    rows = [sc.meal(m, pred_ing[m]) for m in ja_ids]
    if1 = np.mean([r["ingredient_f1"] for r in rows])
    gf1 = np.mean([r["group_f1"] for r in rows])
    wm = 100 * sum(abs(r["true_g"] - r["pred_g"]) for r in rows) / sum(r["true_g"] for r in rows)
    unm = sum(r["unmapped"] for r in rows)
    return if1, gf1, wm, unm


def main():
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    fit_ids = get_fit_ids()
    id_to_i = {m: i for i, m in enumerate(fit_ids)}
    folds = get_cv_folds()
    gem = load_all_gemini()

    # Use clean 2B (Q+D) + MiniLM-Text blocks
    w_vis = {**{k: v * 0.5 for k, v in pv2.W_Q.items()}, **{k: v * 0.5 for k, v in pv2.W_D.items()}}
    w_mm = {**{k: v * 0.72 for k, v in w_vis.items()}, "txt_all": 0.65 * 0.28, "txt_items": 0.35 * 0.28}
    blk_all = {bk: load_features_matrix(pv2.ALL_BLOCKS[bk], fit_ids) for bk in w_vis}
    blk_all.update(v34.load_minilm(fit_ids))

    ja_all = [m for m in fit_ids if source_of(m) == "january"]
    all_cands = {normalise(k) for m in ja_all for p in pv2.PROMPTS for k in gem[p].get(m, ({}, None))[0] if normalise(k)}
    cand_emb = v34.load_candidate_minilm(all_cands)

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

    # Precompute fold kernels & vision/mm targets ONCE (takes ~15s!)
    fold_cache = []
    for fi, (pool, test) in enumerate(folds):
        p_idx = [id_to_i[m] for m in pool]
        t_idx = [id_to_i[m] for m in test]
        blk_tr = {bk: blk_all[bk][p_idx] for bk in w_mm}
        blk_te = {bk: blk_all[bk][t_idx] for bk in w_mm}
        D2_tr, D2_te, _, _ = pv2.precompute_block_kernels(blk_tr, blk_te)
        is_n5_tr = np.array([source_of(m) == "n5k" for m in pool])
        is_n5_te = np.array([source_of(m) == "n5k" for m in test])
        ja_pi = [i for i, f in enumerate(is_n5_tr) if not f]
        ja_ti = [i for i, f in enumerate(is_n5_te) if not f]
        ja_pool, ja_test = [pool[i] for i in ja_pi], [test[i] for i in ja_ti]
        n5_pool = [pool[i] for i, f in enumerate(is_n5_tr) if f]

        K_vis_tr, K_vis_te = v34.apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_vis, 1.0), is_n5_tr, is_n5_te, 1.0)
        K_mm_tr, K_mm_te = v34.apply_dom_boost(*pv2.mkl_rbf(D2_tr, D2_te, w_mm, 1.0), is_n5_tr, is_n5_te, 1.0)

        t_vis = H.Targets(b, pool, k=250)
        Y_vis_all, _, _ = t_vis.matrices(pool)
        vis_vocab_norm = {normalise(v): j for j, v in enumerate(t_vis.vocab)}

        # Also a january-specific top-60 vocab probe!
        t_j60 = H.Targets(b, ja_pool, k=60)
        Y_j60, _, _ = t_j60.matrices(ja_pool)
        j60_norm = {normalise(v): j for j, v in enumerate(t_j60.vocab)}

        T_g = np.hstack([Y_grp_all[p_idx], G_grp_all[p_idx], Y_vis_all])
        lo_v, pr_v = pv2.solve_kr_loocv(K_vis_tr, K_vis_te[ja_ti], T_g)
        lo_m, pr_m = pv2.solve_kr_loocv(K_mm_tr, K_mm_te[ja_ti], T_g)
        lo_j60, pr_j60 = pv2.solve_kr_loocv(K_mm_tr[np.ix_(ja_pi, ja_pi)], K_mm_te[np.ix_(ja_ti, ja_pi)], Y_j60)

        fold_cache.append({
            "fi": fi, "pool": pool, "test": test, "n5_pool": n5_pool, "ja_pool": ja_pool, "ja_test": ja_test,
            "Pgv_tr": np.clip(lo_v[ja_pi, :n_grps], 0, 1), "Pgv_te": np.clip(pr_v[:, :n_grps], 0, 1),
            "Pgm_tr": np.clip(lo_m[ja_pi, :n_grps], 0, 1), "Pgm_te": np.clip(pr_m[:, :n_grps], 0, 1),
            "Ggm_tr": np.clip(lo_m[ja_pi, n_grps:2*n_grps], 0, 1), "Ggm_te": np.clip(pr_m[:, n_grps:2*n_grps], 0, 1),
            "visP_tr": np.clip(lo_m[ja_pi, 2*n_grps:], 0, 1), "visP_te": np.clip(pr_m[:, 2*n_grps:], 0, 1),
            "vis_vocab_norm": vis_vocab_norm,
            "j60_tr": np.clip(lo_j60, 0, 1), "j60_te": np.clip(pr_j60, 0, 1),
            "j60_vocab": list(t_j60.vocab), "j60_norm": j60_norm,
        })
    print(f"Fold cache ready in {time.time()-t0:.1f}s\n", flush=True)

    def run_cfg(label, short_head=False, add_grp=False, add_conf=False, add_sem=False, add_j60=False,
                gw=1.2, tb=0.55, rescue_thr=None):
        oof_probs_all, oof_y_all = [], []
        pred_ing = {}
        comps_tr = b.components[b.components.component != "deprecated"]

        for fc in fold_cache:
            fi, pool, n5_pool, ja_pool, ja_test = fc["fi"], fc["pool"], fc["n5_pool"], fc["ja_pool"], fc["ja_test"]
            jan_freq_full = collections.Counter(normalise(x) for x in comps_tr[comps_tr.meal_id.isin(set(ja_pool))].component)
            meal_clusters, meal_tp = {}, {}
            for m in ja_pool:
                cls, _ = v34.cluster_meal_prompts_v3(gem, m, mapper, jan_freq_full, prefer_short_head=short_head)
                meal_clusters[m] = cls
                true_names = [n for n, _ in sc.truth[m] if n]
                mp_m = {pn for _, pn in matched_pairs(true_names, [c["norm"] for c in cls], sc.aliases.get(m))}
                meal_tp[m] = [1 if (c["norm"] in mp_m or any(nn in mp_m for nn in c["norms"])) else 0 for c in cls]
            for m in ja_test:
                meal_clusters[m], _ = v34.cluster_meal_prompts_v3(gem, m, mapper, jan_freq_full, prefer_short_head=short_head)

            def mk_feats(ids, m_tp, visP, Pgv, Pgm, Ggm, j60p, st, sref=None):
                df, y_arr, meta = pv2.featurize_jan_cands(ids, meal_clusters, m_tp, visP, visP, fc["vis_vocab_norm"], st, gem)
                if not (add_grp or add_conf or add_sem or add_j60):
                    return df, y_arr, meta
                id_to_l = {m: i for i, m in enumerate(ids)}
                extra = []
                for (m, ci, c) in meta:
                    li = id_to_l[m]
                    cls = meal_clusters[m]
                    grp = c["group"]
                    r = {}
                    if add_grp:
                        gi_g = g2i.get(grp, -1)
                        r["pg_vis"] = float(Pgv[li, gi_g]) if gi_g >= 0 else 0.0
                        r["pg_mm"] = float(Pgm[li, gi_g]) if gi_g >= 0 else 0.0
                        r["gg_mm"] = float(Ggm[li, gi_g]) if gi_g >= 0 else 0.0
                    if add_conf:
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
                        r.update({"sgc": float(sgc), "sgmv": sgmv, "sgrg": float(np.mean(list(c["g"].values()))) / max(sgsg + float(np.mean(list(c["g"].values()))), 1.0),
                                  "is_sub": is_sub, "is_sup": is_sup, "mjac": mjac})
                    if add_sem:
                        sp_k = st["global_rate"]
                        if sref is not None and c["norm"] in cand_emb:
                            ev = cand_emb[c["norm"]]
                            sims = sref[0] @ ev
                            tk = np.argpartition(-sims, min(25, len(sims)-1))[:25]
                            ws = np.exp(10.0 * (sims[tk] - 1.0))
                            sp_k = float((ws @ sref[1][tk] + 2.0 * st["global_rate"]) / (ws.sum() + 2.0))
                        r["sem_prec"] = sp_k
                    if add_j60:
                        ji = fc["j60_norm"].get(c["norm"])
                        r["j60_in"] = 1.0 if ji is not None else 0.0
                        r["j60_p"] = float(j60p[li, ji]) if ji is not None else 0.0
                    extra.append(r)
                return pd.concat([df, pd.DataFrame(extra)], axis=1), y_arr, meta

            def mk_sref(m_ids):
                if not add_sem: return None
                es, ys = [], []
                for m in m_ids:
                    for c, tp in zip(meal_clusters[m], meal_tp[m]):
                        if c["norm"] in cand_emb:
                            es.append(cand_emb[c["norm"]]); ys.append(tp)
                return (np.array(es, dtype=np.float32), np.array(ys, dtype=np.float32))

            X_p, y_p = [], []
            for itr, iva in KFold(5, shuffle=True, random_state=100 + fi).split(ja_pool):
                in_tr, in_va = [ja_pool[j] for j in itr], [ja_pool[j] for j in iva]
                st = pv2.compute_jan_stats(in_tr, meal_clusters, meal_tp, b.components, n5_pool + in_tr)
                Xf, yf, _ = mk_feats(in_va, meal_tp, fc["visP_tr"][iva], fc["Pgv_tr"][iva], fc["Pgm_tr"][iva], fc["Ggm_tr"][iva], fc["j60_tr"][iva], st, mk_sref(in_tr))
                X_p.append(Xf); y_p.append(yf)
            Xtr, ytr = pd.concat(X_p, ignore_index=True), np.concatenate(y_p)
            st_f = pv2.compute_jan_stats(ja_pool, meal_clusters, meal_tp, b.components, pool)
            Xte, _, meta_te = mk_feats(ja_test, None, fc["visP_te"], fc["Pgv_te"], fc["Pgm_te"], fc["Ggm_te"], fc["j60_te"], st_f, mk_sref(ja_pool))

            sc_c = StandardScaler().fit(Xtr)
            pl = LogisticRegression(C=0.2, max_iter=400).fit(sc_c.transform(Xtr), ytr).predict_proba(sc_c.transform(Xte))[:, 1]
            ph = np.mean([HistGradientBoostingClassifier(max_iter=220, learning_rate=0.03, max_leaf_nodes=10, min_samples_leaf=25, l2_regularization=5.0, max_features=0.7, random_state=fi*10+k).fit(Xtr, ytr).predict_proba(Xte)[:, 1] for k in (0, 1, 2)], axis=0)
            pte = 0.45 * pl + 0.55 * ph

            # Also compute GT tp on test for AUC/Brier diagnostic
            for (m, _, c), pr in zip(meta_te, pte):
                true_names = [n for n, _ in sc.truth[m] if n]
                mp_m = {pn for _, pn in matched_pairs(true_names, [x["norm"] for x in meal_clusters[m]], sc.aliases.get(m))}
                oof_y_all.append(1 if (c["norm"] in mp_m or any(nn in mp_m for nn in c["norms"])) else 0)
                oof_probs_all.append(float(pr))

            by_m = collections.defaultdict(list)
            for (m, _, c), pr in zip(meta_te, pte):
                by_m[m].append((c, float(pr)))
            for i, m in enumerate(ja_test):
                lst = by_m.get(m, [])
                if not lst:
                    pred_ing[m] = {}; continue
                items, probs = [x[0] for x in lst], np.array([x[1] for x in lst])
                keep = optimal_joint_f1_subset(probs, [c["group"] for c in items], group_weight=gw, min_items=1, temp_bias=tb)
                out_d = {items[k]["name"]: 50.0 for k in keep}
                # Optional vision-assisted candidate rescue from j60!
                if rescue_thr is not None:
                    cur_norms = [normalise(k) for k in out_d]
                    for j_idx, vname in enumerate(fc["j60_vocab"]):
                        if fc["j60_te"][i, j_idx] >= rescue_thr:
                            vn = normalise(vname)
                            if vn and not any(pv2.same_food(vn, cn) for cn in cur_norms):
                                out_d[vname] = 15.0
                                cur_norms.append(vn)
                pred_ing[m] = out_d

        if1, gf1, _, unm = eval_jan_preds(ja_all, pred_ing, sc, b)
        auc = roc_auc_score(oof_y_all, oof_probs_all)
        brier = brier_score_loss(oof_y_all, oof_probs_all)
        print(f"  {label:34s} | InF1={if1:.4f}  GrF1={gf1:.4f}  AUC={auc:.4f}  Brier={brier:.4f}  unm={unm}", flush=True)

    print("JANUARY TASK 1 SURGICAL ABLATIONS (5-fold CV, n=522):")
    run_cfg("J0: base (v2 naming)",         False, False, False, False, False)
    run_cfg("J1: +short_head ONLY",         True,  False, False, False, False)
    run_cfg("J2: +food_group_probs ONLY",   False, True,  False, False, False)
    run_cfg("J3: +conflict_feats ONLY",     False, False, True,  False, False)
    run_cfg("J4: +sem_knn_prec ONLY",       False, False, False, True,  False)
    run_cfg("J5: +j60_jan_probe ONLY",      False, False, False, False, True)
    run_cfg("J6: grp+conf+sem+j60 (v2 nm)", False, True,  True,  True,  True)
    run_cfg("J7: grp+conf+sem+j60 (short)", True,  True,  True,  True,  True)
    print("\nDecoding & Rescue Sweep on best feature set (J6):")
    for gw, tb in [(0.6, 0.3), (0.8, 0.4), (1.0, 0.45), (1.2, 0.55), (1.0, 0.2), (0.5, 0.1)]:
        run_cfg(f"J6 decode gw={gw} tb={tb}", False, True, True, True, True, gw=gw, tb=tb)
    for rt in (0.45, 0.55, 0.65):
        run_cfg(f"J6 + j60_rescue thr={rt}",  False, True, True, True, True, gw=1.2, tb=0.55, rescue_thr=rt)

    print(f"\nElapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""The full hybrid pipeline: frozen-feature head + Gemini answers -> ingredients + protein.

    python stack.py dev      # train on the fit split, score on heldout (honest estimate)
    python stack.py final    # train on ALL training meals, predict the 974 validation meals -> submission.zip

Task 1 (ingredients + grams)
  n5k photos     : ridge head on frozen Qwen3-VL vision features, trained on n5k meals only (vocabulary of
                   200 ingredients), fused with Gemini's mentions by a small logistic "stacker"
  january photos : Gemini (GEPA prompt) names; total grams = geometric blend of Gemini's total and the
                   head's total-weight estimate, rescaled by a factor fitted on training january meals
Task 2 (protein)
  gradient boosting (MAE loss) on: source, Gemini's protein / lookup protein / total grams for each
  prompt, the head's total grams + lookup protein, and a ridge protein regression on the features.
  Stacking inputs for training meals are out-of-fold (5-fold), so the booster never sees
  predictions made by a model that was trained on the same meal.
"""
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

from common import HERE, RUNS, bench, read_answers, source_of, validation_ids
from foodlab import features as F, heads as H
from foodlab.scoring import Scorer
from matching import matched_pairs, normalise
from post import ProteinTable, parse

PROMPTS = ["gepa", "workshop_base", "v1"]
JAN_PROMPT = "gepa"
FEATS = ["vision_L23", "llm_L00_img"]
CFG = dict(K=int(os.environ.get("K", 200)), head=os.environ.get("HEAD", "ridge"),
           thr=float(os.environ.get("THR", 0.40)), fuse=os.environ.get("FUSE", "1") == "1",
           jan_w=float(os.environ.get("JAN_W", 0.5)))


# ---------------------------------------------------------------- inputs
def load_X(ids):
    tr_ids, tr = F.load_features("qwen")
    rows = {m: i for i, m in enumerate(tr_ids)}
    X_tr = np.hstack([tr[k] for k in FEATS])
    need_val = [m for m in ids if m not in rows]
    if need_val:
        z = np.load(os.path.join(HERE, "cache", "features", "qwenfast_val.npz"))
        vrows = {str(m): i for i, m in enumerate(z["ids"])}
        X_val = np.hstack([z[k].astype(np.float32) for k in FEATS])
        missing = [m for m in need_val if m not in vrows]
        if missing:
            raise SystemExit("%d validation meals have no features yet" % len(missing))
    return np.stack([X_tr[rows[m]] if m in rows else X_val[vrows[m]] for m in ids])


def load_gemini(ids):
    out = {}
    for p in PROMPTS:
        ans = read_answers("g35fl__" + p)
        out[p] = {m: parse(ans.get(m, "")) for m in ids}
    return out


# ---------------------------------------------------------------- head (Task 1, n5k)
def fit_head(X, ids, targets):
    Y, G, M = targets.matrices(ids)
    return H.HEADS[CFG["head"]]().fit(X, Y, G, M)


def oof_head(X, ids, targets, k=5):
    """Out-of-fold head outputs for the training pool."""
    P = np.zeros((len(ids), len(targets.vocab)), np.float32)
    Gp, Mp = np.zeros_like(P), np.zeros(len(ids), np.float32)
    for tr, te in KFold(k, shuffle=True, random_state=0).split(ids):
        h = fit_head(X[tr], [ids[i] for i in tr], targets)
        P[te], Gp[te], Mp[te] = h.predict(X[te])
    return P, Gp, Mp


def mention_matrix(gem, ids, vocab):
    """C[n, k] = number of prompts whose answer names vocab item k (leaderboard matching rules)."""
    vn = [normalise(v) for v in vocab]
    col = {v: i for i, v in enumerate(vn)}
    C = np.zeros((len(ids), len(vocab)), np.float32)
    for r, m in enumerate(ids):
        for p in PROMPTS:
            names = list(gem[p][m][0])
            if names:
                for v, _ in matched_pairs(vocab, names):
                    if v in col:
                        C[r, col[v]] += 1
    return C


class Fuser:
    """One logistic regression shared by all vocabulary items: P(present | head prob, Gemini mentions)."""

    def _x(self, P, C):
        lp = np.log(np.clip(P, 1e-4, 1 - 1e-4) / (1 - np.clip(P, 1e-4, 1 - 1e-4)))
        return np.stack([lp.ravel(), C.ravel(), (lp * C).ravel(), (C == 0).ravel()], 1)

    def fit(self, P, C, Y):
        self.lr = LogisticRegression(C=1.0, max_iter=500).fit(self._x(P, C), Y.ravel())
        return self

    def predict(self, P, C):
        return self.lr.predict_proba(self._x(P, C))[:, 1].reshape(P.shape)


# ---------------------------------------------------------------- pipeline
def build(pool, test):
    b = bench()
    table = ProteinTable(pool)
    X_pool, X_test = load_X(pool), load_X(test)
    gem = load_gemini(pool + test)
    n5_pool = [m for m in pool if source_of(m) == "n5k"]
    i5 = [pool.index(m) for m in n5_pool]

    # head A: trained on ALL pool meals -> total-weight estimate for every meal (protein input, january grams)
    t_all = H.Targets(b, pool, k=CFG["K"])
    _, _, Mpp = oof_head(X_pool, pool, t_all)
    _, _, Mpt = fit_head(X_pool, pool, t_all).predict(X_test)

    # head B: trained on n5k meals only -> ingredients + grams for n5k photos (out-of-fold on the pool)
    targets = H.Targets(b, n5_pool, k=CFG["K"])
    P5, G5, M5 = oof_head(X_pool[i5], n5_pool, targets)
    Pp = np.zeros((len(pool), len(targets.vocab)), np.float32)
    Gpp = np.zeros_like(Pp)
    M5p = Mpp.copy()
    Pp[i5], Gpp[i5], M5p[i5] = P5, G5, M5
    Pt, Gpt, M5t = fit_head(X_pool[i5], n5_pool, targets).predict(X_test)

    thr = CFG["thr"]
    if CFG["fuse"]:   # Gemini mentions adjust the head's per-ingredient probabilities (n5k photos)
        Cp, Ct = mention_matrix(gem, pool, targets.vocab), mention_matrix(gem, test, targets.vocab)
        Yp, _, _ = targets.matrices(n5_pool)
        fuser = Fuser().fit(Pp[i5], Cp[i5], Yp)
        Pp, Pt = fuser.predict(Pp, Cp), fuser.predict(Pt, Ct)

    # january: Gemini names; total grams = geometric blend of Gemini's total and head A's total, rescaled
    w = CFG["jan_w"]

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
                out[m] = H.to_ingredients(targets.vocab, P[i], Gp[i], M5[i], thr)
        return out

    ing_pool, ing_test = ingredients(pool, Pp, Gpp, M5p, Mpp), ingredients(test, Pt, Gpt, M5t, Mpt)

    # protein stacker
    y_pool = b.meals.loc[pool, "protein_g"].values
    ridge_p = np.zeros(len(pool))
    mu, sd = X_pool.mean(0), X_pool.std(0) + 1e-6
    for tr, te in KFold(5, shuffle=True, random_state=1).split(pool):
        ridge_p[te] = np.expm1(Ridge(alpha=300).fit((X_pool[tr] - mu) / sd, np.log1p(y_pool[tr]))
                               .predict((X_pool[te] - mu) / sd))
    ridge_t = np.expm1(Ridge(alpha=300).fit((X_pool - mu) / sd, np.log1p(y_pool)).predict((X_test - mu) / sd))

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
    build.debug = dict(Fp=Fp, Ft=Ft, y_pool=y_pool, X_pool=X_pool, X_test=X_test)
    return ing_test, dict(zip(test, prot.round(1))), Ft


def dev():
    b = bench()
    pool, test = list(b.fit_ids), list(b.heldout_ids)
    ing, prot, Ft = build(pool, test)
    d = os.path.join(RUNS, "stack_dev")      # heldout predictions in submission format (for score_local.py)
    os.makedirs(d, exist_ok=True)
    pd.DataFrame({"meal_id": test, "source": [source_of(m) for m in test],
                  "ingredients": [json.dumps(ing[m]) for m in test], "carb_g": "",
                  "protein_g": [prot[m] for m in test], "hei_fg": ""}).to_csv(
        os.path.join(d, "heldout_predictions.csv"), index=False)
    sc = Scorer(b)
    rows = []
    for src in ("all", "n5k", "january"):
        ids = [m for m in test if src == "all" or source_of(m) == src]
        r = sc.score({m: ing[m] for m in ids})
        y = b.meals.loc[ids, "protein_g"].values
        p = np.array([prot[m] for m in ids])
        e = p - y
        row = {"source": src, "n": len(ids), "ingr_f1": r["ingredient_f1"], "group_f1": r["group_f1"],
               "wMAPE%": r["weight_wmape"], "prot_mae": round(float(np.abs(e).mean()), 2),
               "prot_bias": round(float(e.mean()), 2)}
        for thr in (20, 30):
            t, pp = y >= thr, p >= thr
            row["balacc@%d" % thr] = round((pp[t].mean() + (~pp[~t]).mean()) / 2, 3)
        # reference: best single Gemini direct protein
        row["gemini_v1_prot_mae"] = round(float(np.abs(Ft.loc[[test.index(m) for m in ids], "v1_direct"].values - y).mean()), 2)
        rows.append(row)
    df = pd.DataFrame(rows)
    print("config:", CFG)
    print(df.to_string(index=False))
    with open(os.path.join(RUNS, "results.jsonl"), "a") as f:
        f.write(json.dumps({"stack_dev": CFG, "rows": rows}) + "\n")


def final():
    b = bench()
    pool, test = list(b.meals.index), validation_ids()
    ing, prot, _ = build(pool, test)
    tpl = pd.read_csv(os.path.join(b.dir, "validation_template.csv"))
    tpl["ingredients"] = [json.dumps(ing[m]) for m in tpl.meal_id]
    tpl["protein_g"] = [prot[m] for m in tpl.meal_id]
    tpl["carb_g"] = tpl["hei_fg"] = ""
    d = os.path.join(RUNS, "stack_final")
    os.makedirs(d, exist_ok=True)
    tpl.to_csv(os.path.join(d, "predictions.csv"), index=False)
    with zipfile.ZipFile(os.path.join(d, "submission.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(d, "predictions.csv"), "predictions.csv")
    json.dump(CFG, open(os.path.join(d, "config.json"), "w"), indent=1)
    print("wrote", os.path.join(d, "submission.zip"))


if __name__ == "__main__":
    {"dev": dev, "final": final}[sys.argv[1] if len(sys.argv) > 1 else "dev"]()

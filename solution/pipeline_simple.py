"""pipeline_simple.py: the simplified pipeline (one picture, four steps).

    photo ─► Gemini (3 prompts) ─► STEP 1: merge into one candidate list with grams
         └─► fingerprints (Qwen + DINOv2-518 + MiniLM of Gemini text)
                      │
                      ▼
             STEP 2: ONE similarity model (kernel ridge) predicts, from similar training meals:
                     • weight and protein
                     • for the 300 most common foods: "do similar meals contain it, and how much?"
                      │
                      ▼
             STEP 3: ONE keep/drop classifier (logistic regression) per candidate ingredient.
                     Candidates = Gemini's foods, snapped onto the common-food names from the labels
                     (+ for cafeteria photos: common foods similar meals usually contain).
                     → Task 1 list; grams = share × total weight
             STEP 4: weight and protein = median-regression blend of the similarity model's
                     prediction and Gemini's own estimates → Task 2
                     (cafeteria protein also mixes in a lookup on our own final list)

Steps 2-4 are each fitted once per photo type (cafeteria 'n5k' / everyday 'january').

The similarity model's training predictions are exact leave-one-out, so steps 3-4 can learn
from them without any extra cross-validation folds.
Inputs are the cached Gemini answers and cached frozen features (nothing is re-extracted).

    python pipeline_simple.py cv          # 5-fold CV on the 2,340 'fit' meals
    python pipeline_simple.py heldout     # train on fit, score the 583 held-back meals once
    python pipeline_simple.py final_test  # train on all, predict validation + class test
"""
import argparse
import collections
import json
import os
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, QuantileRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "features")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import CLASS_TEST, RUNS, bench, source_of, test_ids, validation_ids  # noqa: E402
from cv_eval import eval_cv, get_fit_ids, get_heldout_ids, get_scorer, load_all_gemini, print_summary, score_predictions  # noqa: E402
from fast_utils import load_features_matrix, normalise, usda_protein_per_gram  # noqa: E402
from group_mapper import UNMAPPED  # noqa: E402
from matching import matched_pairs, same_food  # noqa: E402
from matching import normalise as match_norm  # noqa: E402  (the scorer's own name normalisation)

PROMPTS = ("gepa", "workshop_base", "v1")

# Which cached feature layers make up each fingerprint block.
BLOCKS = {
    "qwen": [("qwen", ["vision_L17", "vision_L23", "llm_L00_img"])],
    "dino": [("dinov2-b518", ["L09_mean", "L12_cls", "L12_mean"])],
}

# The few settings (all chosen on 5-fold CV of the 'fit' meals).
DEFAULT = dict(
    blocks={"qwen": 0.25, "dino": 0.5, "text": 0.25},  # fingerprint blocks and how much each counts
    width=0.5,                         # kernel width (× median distance): smaller = only very similar meals count
    prompts=PROMPTS,                   # which Gemini prompts to use
    vocab=300,                         # how many common foods get a "do similar meals contain it?" score
    extra_cands=("n5k",),              # photo types where common foods Gemini missed are also proposed
    extra_min=0.10,                    # ... when the similarity model gives them at least this probability
    thr={"n5k": 0.40, "january": 0.40},  # keep an ingredient when P(correct) ≥ this
    list_weight={"n5k": 0.6, "january": 0.15},  # protein: weight of the lookup on our final Task 1 list
    ablate=None,                       # report ablations: None, "no_sim" (drop Step 2), "no_gemini" (protein without Gemini)
    sim_split=True,                    # similarity model: True = fit per photo type; False = fit on all meals;
                                       # "jan_all" = 'january' fitted on all meals, 'n5k' on n5k only
)


# =========================================================================
# Small shared helpers
# =========================================================================
def gem_list(gem, p, m):
    return gem[p].get(m, ({}, None))[0] or {}


def gem_mass(gem, m, prompts):
    """Gemini's total weight: median over prompts."""
    return float(np.median([max(sum(gem_list(gem, p, m).values()), 1.0) for p in prompts]))


def block(name, ids):
    if name == "text":
        z = _text()
        return np.hstack([z[k][[z["idx"][m] for m in ids]] for k in ("gepa_txt", "wb_txt", "v1_txt", "items_only")])
    return load_features_matrix(BLOCKS[name], ids)


_TEXT = None


def _text():
    global _TEXT
    if _TEXT is None:
        z = np.load(os.path.join(HERE, "cache", "features", "gemini_minilm_all.npz"))
        _TEXT = {k: z[k].astype(np.float32) for k in z.files if k != "ids"}
        _TEXT["idx"] = {str(m): i for i, m in enumerate(z["ids"])}
    return _TEXT


# =========================================================================
# STEP 1: merge the Gemini lists into one candidate list
# =========================================================================
def merge_gemini(gem, m, prompts, mapper):
    """Group the same food across prompts ('grilled chicken' + 'chicken breast' = 1 candidate).

    Returns a list of candidates: {name, norm, votes, grams (mean over prompts that named it), share}.
    """
    totals = {p: max(sum(gem_list(gem, p, m).values()), 1.0) for p in prompts}
    cands = []
    for p in prompts:
        for raw, g in gem_list(gem, p, m).items():
            nn = normalise(raw)
            if not nn:
                continue
            hit = next((c for c in cands if nn in c["norms"]), None) or \
                next((c for c in cands if any(same_food(nn, x) for x in c["norms"])), None)
            if hit is None:
                hit = {"norms": set(), "raws": [], "g": collections.defaultdict(float)}
                cands.append(hit)
            hit["norms"].add(nn)
            hit["raws"].append(raw)
            hit["g"][p] += float(g)
    for c in cands:
        # Name: prefer a name the scorer can map to a food group, then the shortest.
        c["name"] = sorted(c["raws"], key=lambda r: (mapper(r) == UNMAPPED, len(r)))[0]
        c["norm"] = normalise(c["name"])
        c["group"] = mapper(c["name"])
        c["votes"] = len(c["g"])
        c["grams"] = float(np.mean(list(c["g"].values())))
        c["share"] = float(np.mean([c["g"][p] / totals[p] for p in c["g"]]))
    return cands


# =========================================================================
# STEP 2: one similarity model (kernel ridge, alpha chosen by exact leave-one-out)
# =========================================================================
def fingerprints(blocks, tr, te):
    """Each block standardised + unit length, then joined with its weight."""
    Ztr, Zte = [], []
    for name, wt in blocks.items():
        A, B = block(name, tr).astype(np.float64), block(name, te).astype(np.float64)
        mu, sd = A.mean(0), A.std(0) + 1e-6
        A, B = (A - mu) / sd, (B - mu) / sd
        A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-8
        B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-8
        Ztr.append(A * np.sqrt(wt))
        Zte.append(B * np.sqrt(wt))
    return np.hstack(Ztr), np.hstack(Zte)


def similarity_model(Ztr, Zte, Y, width=0.3, alphas=(0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)):
    """RBF kernel ridge for many targets at once.

    Returns (leave-one-out predictions for the training meals, predictions for the new meals).
    The leave-one-out predictions are exact and need no retraining.
    """
    def d2(A, B):
        return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)
    D_tr = d2(Ztr, Ztr)
    scale = width * np.median(D_tr)
    K, K_te = np.exp(-D_tr / scale), np.exp(-d2(Zte, Ztr) / scale)
    # Centre the kernel (= an unpenalised intercept)
    kc, km = K.mean(0), K.mean()
    Kc = K - kc[None] - kc[:, None] + km
    Kc_te = K_te - K_te.mean(1, keepdims=True) - kc[None] + km
    y_mean = Y.mean(0)
    w, Q = np.linalg.eigh(Kc)
    w = np.maximum(w, 0)
    QtY, Q2, n = Q.T @ (Y - y_mean), Q ** 2, len(Y)
    best, loo, pred = np.full(Y.shape[1], np.inf), np.zeros_like(Y), np.zeros((len(Zte), Y.shape[1]))
    for a in alphas:
        f = w / (w + a)
        res = Q @ ((1 - f)[:, None] * QtY)
        loo_err = res / np.maximum(1 - (1 / n + Q2 @ f), 1e-6)[:, None]
        mse = (loo_err ** 2).mean(0)
        better = mse < best
        if better.any():
            best[better] = mse[better]
            loo[:, better] = (Y - loo_err)[:, better]
            dual = Q @ (QtY[:, better] / (w + a)[:, None])
            pred[:, better] = y_mean[better] + Kc_te @ dual
    return loo, pred


# =========================================================================
# Protein per gram, learned from training labels (falls back to the USDA database)
# =========================================================================
class ProteinTable:
    def __init__(self, ids, shrink=50.0):
        b = bench()
        c = b.components[b.components.meal_id.isin(set(ids)) & (b.components.grams > 0)]
        g = c.assign(k=c.component.map(lambda s: normalise(str(s)))).groupby("k")[["protein_g", "grams"]].sum()
        self.p, self.g, self.shrink, self._c = g.protein_g.to_dict(), g.grams.to_dict(), shrink, {}
        # Exact label names keep details ("chicken breast" vs "fried chicken wing") that normalising drops.
        r = c.assign(k=c.component.map(lambda s: str(s).lower().strip())).groupby("k")[["protein_g", "grams"]].sum()
        self.raw = {k: (row.protein_g, row.grams) for k, row in r.iterrows() if row.grams >= 20}

    def per_gram(self, name):
        raw = str(name).lower().strip()
        if raw in self.raw:
            P, G = self.raw[raw]
            return (P + self.shrink * self._norm(name)) / (G + self.shrink)
        return self._norm(name)

    def _norm(self, name):
        k = normalise(name)
        if k not in self._c:
            usda = usda_protein_per_gram(name)
            hits = [x for x in ([k] if k in self.g else [x for x in self.g if x and same_food(k, x)])]
            P, G = sum(self.p[x] for x in hits), sum(self.g[x] for x in hits)
            self._c[k] = (P + self.shrink * usda) / (G + self.shrink)  # shrink rare foods toward USDA
        return self._c[k]

    def total(self, items):
        return sum(g * self.per_gram(n) for n, g in items.items())


# =========================================================================
# The whole pipeline: train on `tr`, predict `te`
# =========================================================================
def build(tr, te, cfg=None):
    cfg = {**DEFAULT, **(cfg or {})}
    b, sc = bench(), get_scorer()
    gem, prompts = load_all_gemini(), cfg["prompts"]
    mapper = sc.mapper
    table = ProteinTable(tr)

    # ---- STEP 1: merge Gemini's lists; Gemini's own weight and protein estimates ----
    cands = {m: merge_gemini(gem, m, prompts, mapper) for m in tr + te}
    gmass = {m: gem_mass(gem, m, prompts) for m in tr + te}

    def gem_protein_guess(m):
        g = [float(x) for x in (gem[p].get(m, ({}, None))[1] for p in prompts) if x is not None]
        return float(np.median(g)) if g else 0.0
    lookup = {m: table.total({c["name"]: c["grams"] for c in cands[m]}) for m in tr + te}
    guess = {m: gem_protein_guess(m) for m in tr + te}

    # ---- STEP 2: one similarity model, many targets --------------------------
    # Targets: log weight, protein, and for each common food "is it in the meal" and "what share".
    comps = b.components[b.components.meal_id.isin(set(tr)) & (b.components.component != "deprecated")]
    comps = comps.assign(k=comps.component.map(lambda s: normalise(str(s))))
    vocab = [k for k, _ in collections.Counter(comps.k).most_common(cfg["vocab"]) if k]
    raw_name = {k: collections.Counter(g).most_common(1)[0][0] for k, g in comps.groupby("k").component}
    v_idx = {k: j for j, k in enumerate(vocab)}
    Y_has = np.zeros((len(tr), len(vocab)))
    Y_sh = np.zeros((len(tr), len(vocab)))
    row = {m: i for i, m in enumerate(tr)}
    mass_tr = b.meals.loc[tr, "total_mass_g"].values.astype(float)
    for r in comps.itertuples():
        j = v_idx.get(r.k)
        if j is not None:
            Y_has[row[r.meal_id], j] = 1.0
            Y_sh[row[r.meal_id], j] += r.grams / max(mass_tr[row[r.meal_id]], 1.0)
    prot_tr = b.meals.loc[tr, "protein_g"].values.astype(float)
    Y = np.column_stack([np.log(np.maximum(mass_tr, 1.0)), prot_tr, Y_has, Y_sh])

    Ztr, Zte = fingerprints(cfg["blocks"], tr, te)
    nv = len(vocab)
    out_tr, out_te = {}, {}  # per meal: [log weight, protein, has(food 1..V), share(food 1..V)]
    split = cfg["sim_split"]
    if split is False:  # one model on all training meals
        loo, pred = similarity_model(Ztr, Zte, Y, width=cfg["width"])
        out_tr.update(zip(tr, loo))
        out_te.update(zip(te, pred))
    else:
        for src in ("n5k", "january"):  # same model, fitted once per photo type
            pool_all = split == "jan_all" and src == "january"
            itr = [i for i, m in enumerate(tr) if pool_all or source_of(m) == src]
            ite = [i for i, m in enumerate(te) if source_of(m) == src]
            if not ite:
                continue
            loo, pred = similarity_model(Ztr[itr], Zte[ite], Y[itr], width=cfg["width"])
            out_tr.update({tr[i]: loo[k] for k, i in enumerate(itr) if source_of(tr[i]) == src})
            out_te.update({te[i]: pred[k] for k, i in enumerate(ite)})
    # Protein lookup on the similar meals' food mix: sum over foods of share × weight × protein/gram.
    ppg_vocab = np.array([table.per_gram(raw_name[k]) for k in vocab])

    def mix_lookup(o):
        return float(np.exp(o[0]) * (np.clip(o[2 + nv:], 0, None) * ppg_vocab).sum())

    # Snap Gemini's names onto the common-food list (merging e.g. "red grape" + "green grape" into
    # "grapes"), then add common foods Gemini missed when similar meals usually contain them.
    vocab_of = {}

    def vocab_index(c):
        if c["norm"] not in vocab_of:
            j = min((v_idx[x] for x in c["norms"] if x in v_idx), default=None)  # most common match (deterministic)
            if j is None:
                j = next((v_idx[k] for k in vocab if same_food(c["norm"], k)), None)
            vocab_of[c["norm"]] = j
        return vocab_of[c["norm"]]

    def snap_and_extend(m, o):
        merged, out = {}, []
        for c in cands[m]:
            j = vocab_index(c)
            if j is None:
                out.append(c)
            elif j in merged:
                t = merged[j]
                for p, g in c["g"].items():
                    t["g"][p] = t["g"].get(p, 0.0) + g
                t["share"] += c["share"]
            else:
                merged[j] = {**c, "g": dict(c["g"]), "name": raw_name[vocab[j]], "norm": vocab[j],
                             "group": mapper(raw_name[vocab[j]])}
        for j, t in merged.items():
            t["votes"] = len(t["g"])
            t["grams"] = float(np.mean(list(t["g"].values())))
            t["j"] = j
            out.append(t)
        if source_of(m) in cfg["extra_cands"]:
            for j in np.where(o[2:2 + nv] >= cfg["extra_min"])[0]:
                if j not in merged:
                    k = vocab[j]
                    out.append({"name": raw_name[k], "norm": k, "norms": {k}, "group": mapper(raw_name[k]),
                                "votes": 0, "g": {}, "grams": 0.0, "j": j,
                                "share": max(float(o[2 + nv + j]), 0.005)})
        return out
    full_tr = {m: snap_and_extend(m, out_tr[m]) for m in tr}
    full_te = {m: snap_and_extend(m, out_te[m]) for m in te}

    # ---- STEP 3: one keep/drop classifier ------------------------------------
    labels = {}
    for m in tr:
        true_names = [n for n, _ in sc.truth[m] if n]
        hit = {pn for _, pn in matched_pairs(true_names, [c["name"] for c in full_tr[m]], sc.aliases.get(m))}
        labels[m] = [int(match_norm(c["name"]) in hit) for c in full_tr[m]]

    def feats(m, cl, o):
        rows = []
        for c in cl:
            j = c.get("j", vocab_index(c))
            rows.append([
                c["votes"],                                    # how many prompts named it (0-3)
                *[float(p in c["g"]) for p in prompts],        # which prompts named it
                np.log1p(c["grams"]), c["share"],              # how big Gemini thinks it is
                float(o[2 + j]) if (j is not None and cfg["ablate"] != "no_sim") else -1.0,  # do similar meals contain it?
                float(c["group"] != UNMAPPED),
                float(source_of(m) == "n5k"),
                len(cl),
            ])
        return rows

    def fit_clf(ids):  # logistic regression on standardised features
        X = np.array([r for m in ids for r in feats(m, full_tr[m], out_tr[m])])
        y = np.array([y for m in ids for y in labels[m]])
        mu, sd = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=1000).fit((X - mu) / sd, y)
        return lambda Z: lr.predict_proba((np.asarray(Z) - mu) / sd)[:, 1]
    clfs = {src: fit_clf([m for m in tr if source_of(m) == src]) for src in ("n5k", "january")}

    # ---- STEP 4: combine the similarity model with Gemini's own estimates -------
    # One small median-regression per photo type, for weight and for protein. It learns from the
    # similarity model's leave-one-out predictions, so no extra folds are needed.
    def est(m, o):
        if cfg["ablate"] == "no_sim":
            return np.array([np.log(gmass[m])]), np.array([lookup[m], guess[m]])
        if cfg["ablate"] == "no_gemini":
            return np.array([o[0]]), np.array([o[1], mix_lookup(o)])
        return (np.array([o[0], np.log(gmass[m])]),                       # log weight: similar meals, Gemini
                np.array([o[1], lookup[m], guess[m], mix_lookup(o)]))
                # protein: similar meals, lookup on Gemini's list, Gemini's guess, lookup on similar meals' mix
    W, P = {}, {}
    for src in ("n5k", "january"):
        ids = [m for m in tr if source_of(m) == src]
        if not ids:
            continue
        Xw = np.array([est(m, out_tr[m])[0] for m in ids])
        Xp = np.array([est(m, out_tr[m])[1] for m in ids])
        W[src] = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(Xw, np.log(mass_tr[[row[m] for m in ids]]))
        P[src] = QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(Xp, prot_tr[[row[m] for m in ids]])

    # ---- Task 1 list with grams, Task 2 protein --------------------------------
    ing, prot = {}, {}
    for m in te:
        cl, o = full_te[m], out_te[m]
        xw, xp = est(m, o)
        total = float(np.exp(W[source_of(m)].predict(xw[None])[0]))
        if cl:
            pr = clfs[source_of(m)](feats(m, cl, o))
            keep = [i for i in range(len(cl)) if pr[i] >= cfg["thr"][source_of(m)]] or [int(np.argmax(pr))]
            def share(c):  # Gemini's share, averaged with the similar meals' share for common foods
                if c.get("j") is not None and c["votes"] > 0 and cfg["ablate"] != "no_sim":
                    return 0.5 * c["share"] + 0.5 * max(float(o[2 + nv + c["j"]]), 0.005)
                return c["share"]
            shares = np.array([share(cl[i]) for i in keep])
            ing[m] = {cl[i]["name"]: round(float(s * total / shares.sum()), 1) for i, s in zip(keep, shares)}
        else:
            ing[m] = {}
        p_model = max(float(P[source_of(m)].predict(xp[None])[0]), 0.0)
        lw = 0.0 if cfg["ablate"] == "no_gemini" else cfg["list_weight"][source_of(m)]  # mix in the lookup on our final list
        prot[m] = round((1 - lw) * p_model + lw * table.total(ing[m]), 1)
    return ing, prot


# =========================================================================
# Entry points
# =========================================================================
def run_cv(cfg=None, name="simple"):
    return eval_cv(lambda tr, va: build(tr, va, cfg), name, notes=json.dumps(cfg or {}))


def run_heldout(cfg=None):
    tr, te = get_fit_ids(), get_heldout_ids()
    ing, prot = build(tr, te, cfg)
    print_summary("pipeline_simple heldout", score_predictions(te, ing, prot))


def run_final_test(cfg=None, out_dir="stack_simple_test"):
    b = bench()
    val, tst = validation_ids(), test_ids()
    t0 = time.time()
    ing, prot = build(list(b.meals.index), val + tst, cfg)
    d = os.path.join(RUNS, out_dir)
    os.makedirs(d, exist_ok=True)
    tpl = pd.read_csv(os.path.join(CLASS_TEST, "validation_and_test_template.csv"))
    tpl["ingredients"] = [json.dumps(ing[m]) for m in tpl.meal_id]
    tpl["protein_g"] = [prot[m] for m in tpl.meal_id]
    tpl["carb_g"] = tpl["hei_fg"] = ""
    tpl.to_csv(os.path.join(d, "predictions.csv"), index=False)
    with zipfile.ZipFile(os.path.join(d, "submission.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(os.path.join(d, "predictions.csv"), "predictions.csv")
    print(f"Wrote {d} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "heldout", "final_test"])
    a = ap.parse_args()
    {"cv": run_cv, "heldout": run_heldout, "final_test": run_final_test}[a.mode]()

"""Leak-free 5-fold stratified CV harness on the 2,340 `fit` meals.

`heldout` (583 meals) is strictly untouched during hill climbing and only
used as a final clean local test set.

Composite objective (equal weight across all 4 headline metrics, higher is better):
  We track all 4 raw metrics + per-source breakdowns + matched_wmape + balacc@20/30,
  plus a normalized composite gain vs baseline:
    score = (if1 - base_if1)/0.01 + (gf1 - base_gf1)/0.01
            + (base_wmape - wmape)/1.0 + (base_mae - mae)/0.25
  (roughly 1 point = +0.01 F1 = -1.0% wMAPE = -0.25 g Protein MAE).
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from common import bench, read_answers, source_of  # noqa: E402
from foodlab.scoring import Scorer  # noqa: E402
from post import parse  # noqa: E402

LOG_PATH = os.path.join(HERE, "experiments.jsonl")

_SCORER = None
_FOLDS = None
_GEMINI_CACHE = None


def get_scorer():
    global _SCORER
    if _SCORER is None:
        _SCORER = Scorer(bench())
    return _SCORER


def get_fit_ids():
    return sorted(bench().fit_ids)


def get_heldout_ids():
    return sorted(bench().heldout_ids)


def get_cv_folds(n_splits=5, seed=42):
    """5-fold stratified by source on `fit` (2,340 meals). Deterministic."""
    global _FOLDS
    if _FOLDS is None:
        ids = get_fit_ids()
        y_src = np.array([source_of(m) for m in ids])
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        _FOLDS = [
            ([ids[i] for i in tr], [ids[i] for i in va])
            for tr, va in skf.split(ids, y_src)
        ]
    return _FOLDS


def load_all_gemini(prompts=("gepa", "workshop_base", "v1")):
    """Load and parse all cached Gemini answers once (zero API calls)."""
    global _GEMINI_CACHE
    if _GEMINI_CACHE is None:
        _GEMINI_CACHE = {}
        for p in prompts:
            ans = read_answers("g35fl__" + p)
            _GEMINI_CACHE[p] = {m: parse(t) for m, t in ans.items()}
    return _GEMINI_CACHE


def score_predictions(ids, ing_preds, prot_preds):
    """Exact leaderboard metrics over `ids`, overall and per source."""
    b = bench()
    sc = get_scorer()
    out = {}
    for src in ("all", "n5k", "january"):
        sub_ids = [m for m in ids if src == "all" or source_of(m) == src]
        r = sc.score({m: ing_preds[m] for m in sub_ids})
        # High-precision versions (Scorer.score rounds to 3/1 decimals; compute exact too)
        rows = [sc.meal(m, ing_preds[m]) for m in sub_ids]
        n = len(rows)
        tot = sum(x["true_g"] for x in rows)
        mt = sum(x["matched_true_g"] for x in rows)
        if1 = sum(x["ingredient_f1"] for x in rows) / n
        gf1 = sum(x["group_f1"] for x in rows) / n
        wmape = 100.0 * sum(abs(x["true_g"] - x["pred_g"]) for x in rows) / tot
        m_wmape = 100.0 * sum(x["matched_abs_err"] for x in rows) / mt if mt else float("nan")
        unmapped = sum(x["unmapped"] for x in rows)
        missed = sum(x["missed"] for x in rows)
        halluc = sum(x["hallucinated"] for x in rows)

        y = b.meals.loc[sub_ids, "protein_g"].values
        p = np.array([prot_preds[m] for m in sub_ids], dtype=np.float64)
        e = p - y
        mae = float(np.abs(e).mean())
        bias = float(e.mean())
        bal20 = float(((p >= 20)[y >= 20].mean() + (~(p >= 20))[~(y >= 20)].mean()) / 2)
        bal30 = float(((p >= 30)[y >= 30].mean() + (~(p >= 30))[~(y >= 30)].mean()) / 2)

        out[src] = {
            "n": n,
            "ingr_f1": round(if1, 5),
            "group_f1": round(gf1, 5),
            "wMAPE": round(wmape, 3),
            "matched_wMAPE": round(m_wmape, 3),
            "prot_mae": round(mae, 4),
            "prot_bias": round(bias, 3),
            "bal20": round(bal20, 4),
            "bal30": round(bal30, 4),
            "unmapped": int(unmapped),
            "missed": int(missed),
            "halluc": int(halluc),
        }
    return out


def eval_cv(build_fn, name, notes="", log=True):
    """Run build_fn(train_ids, val_ids) across all 5 folds on `fit`, aggregate OOF predictions."""
    t0 = time.time()
    folds = get_cv_folds()
    all_ing, all_prot = {}, {}
    for fi, (tr, va) in enumerate(folds):
        ing, prot = build_fn(tr, va)
        all_ing.update(ing)
        all_prot.update(prot)
    elapsed = round(time.time() - t0, 2)
    fit_ids = get_fit_ids()
    res = score_predictions(fit_ids, all_ing, all_prot)
    rec = {"name": name, "notes": notes, "elapsed_s": elapsed, "metrics": res}
    if log:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    print_summary(name, res, elapsed)
    return res, all_ing, all_prot


def print_summary(name, res, elapsed=0.0):
    a, n5, ja = res["all"], res["n5k"], res["january"]
    print(f"\n=== {name} ({elapsed:.1f}s) ===")
    print(f"  ALL     (n={a['n']:4d}): ingr_f1={a['ingr_f1']:.4f}  group_f1={a['group_f1']:.4f}  "
          f"wMAPE={a['wMAPE']:.2f}% (m={a['matched_wMAPE']:.1f}%)  prot_mae={a['prot_mae']:.3f}g "
          f"(bias={a['prot_bias']:+.2f}, b20={a['bal20']:.3f}, b30={a['bal30']:.3f}, unmap={a['unmapped']})")
    print(f"  n5k     (n={n5['n']:4d}): ingr_f1={n5['ingr_f1']:.4f}  group_f1={n5['group_f1']:.4f}  "
          f"wMAPE={n5['wMAPE']:.2f}% (m={n5['matched_wMAPE']:.1f}%)  prot_mae={n5['prot_mae']:.3f}g")
    print(f"  january (n={ja['n']:4d}): ingr_f1={ja['ingr_f1']:.4f}  group_f1={ja['group_f1']:.4f}  "
          f"wMAPE={ja['wMAPE']:.2f}% (m={ja['matched_wMAPE']:.1f}%)  prot_mae={ja['prot_mae']:.3f}g")

"""Held-back numbers of the report: train the simple pipeline on the 2,340 'fit' meals and score
the 583 held-back meals once.

    python heldout_report.py   -> runs/stack_simple_heldout/protein_heldout.csv + printed tables

Prints protein MAE, bias, CCC and Bland-Altman values, the 20 g / 30 g decision metrics, the error
by protein range and the error by meal type (H4). Meal type = food group of the true ingredient
with the most protein; under 5 g counts as "no clear source".
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "features"), os.path.join(HERE, "autoresearch")):
    if p not in sys.path:
        sys.path.insert(0, p)

import pipeline_simple as ps  # noqa: E402
from common import RUNS, bench, source_of  # noqa: E402
from cv_eval import get_fit_ids, get_heldout_ids  # noqa: E402

ANIMAL = {"poultry", "red_meat", "processed_meat", "fish_seafood", "eggs", "cheese", "milk_yogurt"}
PLANT = {"legumes_soy", "nuts_seeds"}
MIXED = {"mixed_dishes", "soups_broths", "pizza_sandwiches"}


def meal_types(b, ids):
    c = b.components[b.components.meal_id.isin(set(ids))]
    top = c.sort_values("protein_g").groupby("meal_id").tail(1).set_index("meal_id")

    def typ(m):
        if m not in top.index or top.loc[m, "protein_g"] < 5:
            return "4 no clear source"
        g = top.loc[m, "food_group"]
        return ("1 visible meat/fish/egg/dairy" if g in ANIMAL else "2 plant protein" if g in PLANT
                else "3 mixed dish" if g in MIXED else "4 no clear source")
    return [typ(m) for m in ids]


def ccc(a, b):
    return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)


def main():
    b = bench()
    tr, te = get_fit_ids(), get_heldout_ids()
    _, prot = ps.build(tr, te)
    d = pd.DataFrame({"meal_id": te, "source": [source_of(m) for m in te],
                      "true": b.meals.loc[te, "protein_g"].values.astype(float),
                      "pred": [prot[m] for m in te]})
    d["type"] = meal_types(b, te)
    d["err"] = d.pred - d.true
    out = os.path.join(RUNS, "stack_simple_heldout")
    os.makedirs(out, exist_ok=True)
    d.to_csv(os.path.join(out, "protein_heldout.csv"), index=False)

    for name, s in [("all", d), ("n5k", d[d.source == "n5k"]), ("january", d[d.source == "january"])]:
        e, mean = s.err.values, (s.pred + s.true).values / 2
        sd = e.std(ddof=1)
        print(f"{name:8s} n={len(s):3d}  MAE {np.abs(e).mean():.2f}  bias {e.mean():+.2f}  "
              f"CCC {ccc(s.true.values, s.pred.values):.3f}  LoA {e.mean() - 1.96 * sd:.1f} to "
              f"{e.mean() + 1.96 * sd:.1f}  BA slope {np.polyfit(mean, e, 1)[0]:+.3f}")
        for t in (20, 30):
            T, P = s.true.values >= t, s.pred.values >= t
            se, sp = (P & T).sum() / T.sum(), (~P & ~T).sum() / (~T).sum()
            print(f"    {t} g: sens {se:.2f}  spec {sp:.2f}  bal.acc {(se + sp) / 2:.2f}  "
                  f"(TP {(P & T).sum()}, FN {(~P & T).sum()}, FP {(P & ~T).sum()}, TN {(~P & ~T).sum()})")

    print("\nError by true protein (g):")
    bins = pd.cut(d.true, [0, 10, 20, 30, 40, np.inf], right=False)
    print(d.groupby(bins, observed=True).err.agg(n="size", MAE=lambda x: x.abs().mean(), bias="mean")
          .round(2).to_string())
    for name, s in [("all", d), ("n5k", d[d.source == "n5k"]), ("january", d[d.source == "january"])]:
        print(f"\nError by meal type ({name}):")
        print(s.groupby("type").apply(lambda g: pd.Series({
            "n": len(g), "true": g.true.mean(), "MAE": g.err.abs().mean(), "bias": g.err.mean(),
            "rel_%": 100 * g.err.abs().sum() / g.true.sum()})).round(1).to_string())


if __name__ == "__main__":
    main()

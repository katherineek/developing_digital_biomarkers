"""Compare runs side by side on their common held-out meals, overall and per source (no calibration).

    python compare.py g35fl__v1 g35fl__v2 g35fl__v3 g35fl__v4
"""
import sys

import numpy as np
import pandas as pd

from common import bench, read_answers
from foodlab.scoring import Scorer
from post import features


def main(runs):
    b = bench()
    held = set(b.heldout_ids)
    answers = {r: {m: t for m, t in read_answers(r).items() if m in held} for r in runs}
    common_ids = sorted(set.intersection(*(set(a) for a in answers.values())))
    scorer = Scorer(b)
    rows = []
    for r in runs:
        feats = features({m: answers[r][m] for m in common_ids})
        for src in ("all", "n5k", "january"):
            ids = [m for m in common_ids if src == "all" or b.meals.at[m, "source"] == src]
            s = scorer.score({m: feats[m]["ingredients"] for m in ids})
            true_p = np.array([b.meals.at[m, "protein_g"] for m in ids])
            row = {"run": r, "source": src, "n": len(ids), "ingr_f1": s["ingredient_f1"],
                   "group_f1": s["group_f1"], "wMAPE%": s["weight_wmape"], "w_bias_g": s["weight_bias_g"]}
            for mode in ("direct", "lookup"):
                p = np.array([feats[m]["protein_" + mode] if feats[m]["protein_" + mode] is not None
                              else feats[m]["protein_lookup"] for m in ids])
                row["prot_%s_mae" % mode] = round(float(np.mean(np.abs(p - true_p))), 2)
                row["prot_%s_bias" % mode] = round(float(np.mean(p - true_p)), 2)
            row["no_direct"] = sum(feats[m]["protein_direct"] is None for m in ids)
            rows.append(row)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    for src in ("all", "n5k", "january"):
        print("\n== %s (n=%d) ==" % (src, df[df.source == src].n.iloc[0]))
        print(df[df.source == src].drop(columns=["source", "n"]).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:])

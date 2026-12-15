"""Ablation for the report: protein MAE when one part of the simple pipeline is removed.

5-fold CV on the 2,340 'fit' meals (same folds as all other choices). For each variant the
change in MAE vs the full pipeline gets a 95% CI from a paired bootstrap over meals.

    python ablation.py      -> runs/ablation/protein_oof.csv, runs/ablation/summary.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "autoresearch"))

import pipeline_simple as ps  # noqa: E402
from common import RUNS, bench, source_of  # noqa: E402
from cv_eval import eval_cv, get_fit_ids  # noqa: E402

VARIANTS = {
    "full": {},
    "no_similarity_model": {"ablate": "no_sim", "extra_cands": ()},
    "no_gemini_estimates": {"ablate": "no_gemini"},
    "one_prompt_gepa": {"prompts": ("gepa",)},
    "one_prompt_workshop_base": {"prompts": ("workshop_base",)},
    "one_prompt_v1": {"prompts": ("v1",)},
    "no_final_list_mix": {"list_weight": {"n5k": 0.0, "january": 0.0}},
}


def main():
    out = os.path.join(RUNS, "ablation")
    os.makedirs(out, exist_ok=True)
    ids = get_fit_ids()
    truth = bench().meals.loc[ids, "protein_g"].values.astype(float)
    preds = {}
    for name, cfg in VARIANTS.items():
        _, _, prot = eval_cv(lambda tr, va, c=cfg: ps.build(tr, va, c), "ablation_" + name, log=False)
        preds[name] = np.array([prot[m] for m in ids])
    df = pd.DataFrame({"meal_id": ids, "source": [source_of(m) for m in ids], "true": truth, **preds})
    df.to_csv(os.path.join(out, "protein_oof.csv"), index=False)

    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(ids), size=(2000, len(ids)))
    err_full = np.abs(df["full"].values - truth)
    rows = []
    for name in VARIANTS:
        err = np.abs(df[name].values - truth)
        d = err - err_full
        bd = d[boot].mean(1)
        row = {"variant": name, "mae": err.mean(), "delta": d.mean(),
               "ci_lo": np.percentile(bd, 2.5), "ci_hi": np.percentile(bd, 97.5)}
        for src in ("n5k", "january"):
            m = df.source.values == src
            row["mae_" + src] = err[m].mean()
        rows.append(row)
    s = pd.DataFrame(rows).round(3)
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()

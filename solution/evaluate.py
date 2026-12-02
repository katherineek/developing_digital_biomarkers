"""Score a run on held-out training meals with the leaderboard metrics + protein decision metrics.

    python evaluate.py g35fl__v1                          # raw, no calibration
    python evaluate.py g35fl__v1 --mode lookup            # protein from ingredients
    python evaluate.py g35fl__v1 --calib g35fl__v1_fit     # calibration fit on another run's fit-split meals

Calibration must be fit on *fit*-split meals (run predict.py --split fit --run <name>), never on
the held-out meals you score. The fitted calibration is saved to runs/<calib>/calib_<mode>.json
and picked up by submit.py.
"""
import argparse
import json
import os

import numpy as np

from common import RUNS, bench, read_answers
from foodlab.scoring import Scorer
from post import apply, features, fit_calibration, save_json


def protein_metrics(pred, true):
    e = pred - true
    out = {"protein_mae": round(float(np.mean(np.abs(e))), 2), "protein_bias": round(float(np.mean(e)), 2)}
    for thr in (20, 30):
        t, p = true >= thr, pred >= thr
        sens = float(np.mean(p[t])) if t.any() else float("nan")
        spec = float(np.mean(~p[~t])) if (~t).any() else float("nan")
        out["sens@%d" % thr], out["spec@%d" % thr] = round(sens, 3), round(spec, 3)
        out["balacc@%d" % thr] = round((sens + spec) / 2, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mode", default="direct", choices=["direct", "lookup", "blend"])
    ap.add_argument("--calib", default=None, help="run with fit-split answers to fit calibration on")
    a = ap.parse_args()

    b = bench()
    held = set(b.heldout_ids)
    answers = {m: t for m, t in read_answers(a.run).items() if m in held}
    if not answers:
        raise SystemExit("no held-out answers in runs/%s" % a.run)

    calib = None
    if a.calib:
        fit_ans = {m: t for m, t in read_answers(a.calib).items() if m in set(b.fit_ids)}
        calib = fit_calibration(features(fit_ans), a.mode)
        save_json(calib, os.path.join(RUNS, a.calib, "calib_%s.json" % a.mode))
        print("calibration:", calib)

    preds = apply(features(answers), calib, a.mode)
    ids = sorted(preds)
    res = Scorer(b).score({m: preds[m]["ingredients"] for m in ids})
    res.update(protein_metrics(np.array([preds[m]["protein_g"] for m in ids]),
                               np.array([b.meals.at[m, "protein_g"] for m in ids])))
    res.update(run=a.run, mode=a.mode, calib=a.calib)
    print(json.dumps(res, indent=1))
    with open(os.path.join(RUNS, "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()

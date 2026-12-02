"""Build submission.zip from a run that covers all 974 validation meals.

    python submit.py g35fl__v1 --mode direct --calib g35fl__v1_fit
"""
import argparse
import json
import os
import zipfile

import pandas as pd

from common import RUNS, bench, read_answers
from post import apply, features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--mode", default="direct", choices=["direct", "lookup", "blend"])
    ap.add_argument("--calib", default=None, help="run whose calib_<mode>.json to apply")
    a = ap.parse_args()

    tpl = pd.read_csv(os.path.join(bench().dir, "validation_template.csv"))
    answers = read_answers(a.run)
    missing = [m for m in tpl.meal_id if m not in answers]
    if missing:
        raise SystemExit("%d validation meals have no answer (e.g. %s). Re-run predict.py --split val."
                         % (len(missing), missing[:3]))

    calib = None
    if a.calib:
        calib = json.load(open(os.path.join(RUNS, a.calib, "calib_%s.json" % a.mode)))
    preds = apply(features({m: answers[m] for m in tpl.meal_id}), calib, a.mode)

    tpl["ingredients"] = [json.dumps(preds[m]["ingredients"]) for m in tpl.meal_id]
    tpl["protein_g"] = [preds[m]["protein_g"] for m in tpl.meal_id]
    tpl["carb_g"] = tpl["hei_fg"] = ""
    csv_path = os.path.join(RUNS, a.run, "predictions.csv")
    tpl.to_csv(csv_path, index=False)
    zip_path = os.path.join(RUNS, a.run, "submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "predictions.csv")
    print("wrote", zip_path)


if __name__ == "__main__":
    main()

"""Which frozen features + head work best, per source? Fit on the fit split, score on heldout.

    python heads_eval.py
"""
import os
import sys

import numpy as np
import pandas as pd

from common import bench
from foodlab import features as F, heads as H
from foodlab.scoring import Scorer

_cache = {}


def feats(backbone, *names):
    if backbone not in _cache:
        _cache[backbone] = F.load_features(backbone)
    ids, f = _cache[backbone]
    return ids, np.hstack([f[n] for n in names])


def Xof(spec, ids):
    """spec: [(backbone, name), ...] -> matrix for ids (concatenated)."""
    parts = []
    for bb, name in spec:
        all_ids, X = feats(bb, name)
        idx = {m: i for i, m in enumerate(all_ids)}
        parts.append(X[[idx[m] for m in ids]])
    return np.hstack(parts)


def evaluate(spec, Head, fit_ids, test_ids, targets, scorer, thr=0.35, src_feature=False):
    Xf, Xt = Xof(spec, fit_ids), Xof(spec, test_ids)
    if src_feature:
        s = lambda ids: np.array([[bench().meals.at[m, "source"] == "january"] for m in ids], np.float32) * 5
        Xf, Xt = np.hstack([Xf, s(fit_ids)]), np.hstack([Xt, s(test_ids)])
    Y, G, M = targets.matrices(fit_ids)
    head = Head().fit(Xf, Y, G, M)
    P, Gp, Mp = head.predict(Xt)
    preds = {m: H.to_ingredients(targets.vocab, P[i], Gp[i], Mp[i], thr) for i, m in enumerate(test_ids)}
    out = {}
    for src in ("all", "n5k", "january"):
        ids = [m for m in test_ids if src == "all" or bench().meals.at[m, "source"] == src]
        r = scorer.score({m: preds[m] for m in ids})
        out[src] = (r["ingredient_f1"], r["group_f1"], r["weight_wmape"])
    return out


def main():
    b = bench()
    scorer = Scorer(b)
    targets = H.Targets(b, b.fit_ids, k=int(os.environ.get("K", 120)))
    specs = {
        "dino-base L12": [("dinov2-base", "L12_cls"), ("dinov2-base", "L12_mean")],
        "qwen vis23": [("qwen", "vision_L23")],
        "qwen llm00": [("qwen", "llm_L00_img")],
        "qwen vis23+llm00": [("qwen", "vision_L23"), ("qwen", "llm_L00_img")],
        "qwen+dino": [("qwen", "vision_L23"), ("dinov2-base", "L12_cls"), ("dinov2-base", "L12_mean")],
    }
    heads = {"ridge": H.RidgeHead, "linear": H.LinearHead, "mlp": H.MLPHead}
    only = sys.argv[1:]
    rows = []
    for sname, spec in specs.items():
        for hname, Head in heads.items():
            if only and hname not in only:
                continue
            r = evaluate(spec, Head, b.fit_ids, b.heldout_ids, targets, scorer)
            rows.append({"features": sname, "head": hname, **{"%s_%s" % (s, k): v for s in r for k, v in
                                                              zip(("if1", "gf1", "wmape"), r[s])}})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

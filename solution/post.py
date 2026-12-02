"""Turn raw model answers into final predictions: ingredients + protein.

Knobs to optimise live here:
  - parsing of the answer
  - weight calibration (one scale factor on all grams, fit on training meals)
  - protein: "direct" (model's number), "lookup" (sum over ingredients via a nutrient table), "blend"
  - linear protein calibration (a * x + b, fit on training meals)
"""
import json
import re

import numpy as np

from common import bench
from foodlab.kb import FoodDB
from foodlab.scoring import parse_ingredients
from matching import normalise  # leaderboard's own name normaliser (on sys.path via foodlab)


def parse(text):
    """-> (ingredients {name: grams}, direct protein or None)."""
    ingredients = parse_ingredients(text)
    m = re.findall(r'"protein_g"\s*:\s*(-?\d+(?:\.\d+)?)', text or "")
    return ingredients, (float(m[-1]) if m else None)  # last one = meal total (v3 also has per-item values)


class ProteinTable:
    """Protein per gram for a food name.

    1st choice: the training set's own components (same labelling as the hidden truth), using
    only the fit split so the held-out evaluation stays honest.
    Fallback: the USDA FNDDS table (fuzzy name match).
    """

    def __init__(self, ids=None):
        b = bench()
        c = b.components[b.components.meal_id.isin(set(ids if ids is not None else b.fit_ids))]
        c = c.assign(key=c.component.map(lambda s: normalise(str(s))))
        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        self.db = None

    def per_gram(self, name):
        k = normalise(name)
        if k in self.train:
            return self.train[k]
        if self.db is None:
            self.db = FoodDB()
        return float(self.db.match(name).protein_g) / 100.0

    def total(self, ingredients):
        return sum(g * self.per_gram(n) for n, g in ingredients.items())


_table = None


def protein_table():
    global _table
    if _table is None:
        _table = ProteinTable()
    return _table


def features(answers):
    """{meal_id: text} -> {meal_id: dict(ingredients, mass, protein_direct, protein_lookup)}."""
    t = protein_table()
    out = {}
    for m, text in answers.items():
        ing, direct = parse(text)
        out[m] = {"ingredients": ing, "mass": sum(ing.values()),
                  "protein_direct": direct, "protein_lookup": t.total(ing)}
    return out


def protein_raw(f, mode):
    d, l = f["protein_direct"], f["protein_lookup"]
    if mode == "direct":
        return d if d is not None else l
    if mode == "lookup":
        return l
    return 0.5 * (l + (d if d is not None else l))  # blend


def fit_calibration(feats, mode):
    """Fit weight scale + linear protein map on training meals that have labels."""
    meals = bench().meals
    ids = [m for m in feats if m in meals.index]
    true_mass = np.array([meals.at[m, "total_mass_g"] for m in ids])
    pred_mass = np.array([feats[m]["mass"] for m in ids])
    scale = float(np.median(true_mass / np.maximum(pred_mass, 1.0)))
    x = np.array([protein_raw(feats[m], mode) for m in ids])
    y = np.array([meals.at[m, "protein_g"] for m in ids])
    a, b = np.polyfit(x, y, 1)
    return {"n": len(ids), "mode": mode, "weight_scale": scale, "protein_a": float(a), "protein_b": float(b)}


def apply(feats, calib=None, mode="direct"):
    """-> {meal_id: {"ingredients": {...}, "protein_g": float}}"""
    calib = calib or {"weight_scale": 1.0, "protein_a": 1.0, "protein_b": 0.0}
    out = {}
    for m, f in feats.items():
        s = calib["weight_scale"]
        p = calib["protein_a"] * protein_raw(f, calib.get("mode", mode)) + calib["protein_b"]
        out[m] = {"ingredients": {n: round(g * s, 1) for n, g in f["ingredients"].items()},
                  "protein_g": round(max(p, 0.0), 1)}
    return out


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)

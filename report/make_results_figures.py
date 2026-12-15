"""Results figures for the report (held-back meals, simple pipeline).

Run from the repo root:  python report/make_results_figures.py  (writes report/fig_agreement.pdf)
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "solution", "runs", "stack_simple_heldout", "protein_heldout.csv")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})
CAF, EVE, INK, MUTED, TREND = "#4C72B0", "#DD8452", "#222222", "#888888", "#C44E52"

d = pd.read_csv(DATA)
t, p = d["true"].values, d["pred"].values
diff, mean = p - t, (p + t) / 2
caf = d.source.values == "n5k"

fig, (a, b) = plt.subplots(1, 2, figsize=(6.1, 3.0), constrained_layout=True)

# (a) Bland-Altman
for m, c, lab in ((caf, CAF, "Cafeteria"), (~caf, EVE, "Everyday")):
    a.scatter(mean[m], diff[m], s=7, color=c, alpha=0.55, linewidths=0, label=lab)
bias, sd = diff.mean(), diff.std(ddof=1)
a.axhline(0, color=MUTED, lw=0.6)
a.axhline(bias, color=INK, lw=0.9)
for y in (bias - 1.96 * sd, bias + 1.96 * sd):
    a.axhline(y, color=INK, lw=0.8, ls="--")
k, c0 = np.polyfit(mean, diff, 1)
xs = np.array([0, mean.max()])
a.plot(xs, k * xs + c0, color=TREND, lw=1.4, label=f"Trend (slope {k:.2f})")
xr = mean.max() * 1.02
a.text(xr, bias + 1.96 * sd, f"+1.96 SD\n{bias + 1.96 * sd:.1f} g", fontsize=7, va="center", ha="left")
a.text(xr, bias - 1.96 * sd, f"$-$1.96 SD\n{bias - 1.96 * sd:.1f} g", fontsize=7, va="center", ha="left")
a.text(xr, bias, f"bias\n{bias:.1f} g", fontsize=7, va="center", ha="left")
a.set_xlim(0, mean.max() * 1.0 + 2)
a.set_xlabel("Mean of predicted and true protein (g)")
a.set_ylabel("Predicted $-$ true protein (g)")
a.set_title("(a) Bland-Altman", fontsize=9, loc="left")

# (b) Predicted vs true, with the 20 g and 30 g decision lines
lim = max(t.max(), p.max()) * 1.03
for m, c in ((caf, CAF), (~caf, EVE)):
    b.scatter(t[m], p[m], s=7, color=c, alpha=0.55, linewidths=0)
b.plot([0, lim], [0, lim], color=MUTED, lw=0.6)
for th in (20, 30):
    b.axvline(th, color=INK, lw=0.7, ls=":")
    b.axhline(th, color=INK, lw=0.7, ls=":")
b.set_xlim(0, lim)
b.set_ylim(0, lim)
b.set_aspect("equal")
b.set_xlabel("True protein (g)")
b.set_ylabel("Predicted protein (g)")
b.set_title("(b) Predicted vs true", fontsize=9, loc="left")

h, l = a.get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=3, frameon=False, markerscale=1.8)
fig.savefig(os.path.join(HERE, "fig_agreement.pdf"))
print("bias %.2f, LoA %.1f to %.1f, slope %.3f" % (bias, bias - 1.96 * sd, bias + 1.96 * sd, k))

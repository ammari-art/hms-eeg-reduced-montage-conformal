"""Draws Figure 6 of the paper (chosen against random montages) from the output of hms_revision2_pooled.py.

Usage: python make_random_montage_figure.py [OUTPUT_DIR]
The values below are copied from the R6MODEL and R6CON lines: pooled macro-AUROC of every montage, and the difference
from the mean of the random sets with its 95% interval (5,000 bootstrap resamples of patients).
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "."); OUT.mkdir(parents=True, exist_ok=True)
FULL = 0.9187
RANDOM = {"8 channels (12–14 electrodes)": [.9085, .9068, .8956, .9030, .9090, .9055],
          "10 electrodes (6–7 channels)": [.8947, .9010, .9082, .8998, .9055],
          "4 channels (6–8 electrodes)": [.8926, .8897, .8859, .8863, .8870, .8605]}
CHOSEN = [[("Temporal chains", .8984, (-.0064, -.0145, .0008)), ("Parasagittal chains", .8932, (-.0115, -.0186, -.0049)),
           ("Trained selector, no duplicates", .9088, (.0041, -.0023, .0097))],
          [("Temporal chains", .8984, (-.0035, -.0104, .0032)), ("Parasagittal chains", .8932, (-.0086, -.0158, -.0014))],
          [("Fronto-temporal", .8724, (-.0113, -.0247, .0005)), ("Trained selector, no duplicates", .8822, (-.0015, -.0103, .0065))]]
ORANGE, BLUE, GREY = "#C4502B", "#1F5FA8", "#8A8A8A"
STYLE = {"Temporal chains": ("s", ORANGE), "Parasagittal chains": ("^", ORANGE), "Fronto-temporal": ("D", ORANGE),
         "Trained selector, no duplicates": ("o", BLUE)}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.9), width_ratios=[1.0, 1.15], layout="constrained", sharey=True)
y, ticks, labels = 0.0, [], []
for g, (name, v) in enumerate(RANDOM.items()):
    v = sorted(v); offset = np.array([-.18, 0.0, .18] * 2)[:len(v)]
    a.plot(v, y + offset, "o", ms=4.2, mfc="white", mec=GREY, mew=1.1)
    a.plot([np.mean(v)] * 2, [y - .33, y + .33], color="black", lw=1.8)
    b.text(-.0385, y, name, va="center", fontweight="bold")
    ticks.append(y); labels.append(f"Random (n = {len(v)})")
    for n, auroc, (d, lo, hi) in CHOSEN[g]:
        y += 1; mk, col = STYLE[n]
        a.plot(auroc, y, mk, color=col, ms=6); ticks.append(y); labels.append(n)
        b.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=mk, color=col, ms=6, capsize=3, lw=1.4)
    y += 1
    if g < 2:
        for ax in (a, b): ax.axhline(y - .5, color="#CCCCCC", lw=.8)
a.axvline(FULL, color="black", ls=":", lw=1.2); a.text(FULL - .001, y - .62, "Full\nmontage", ha="right", va="bottom", fontsize=7.5)
b.axvline(0, color="black", lw=1)
a.set_yticks(ticks, labels); a.set_ylim(y - .5, -.55); a.set_xlim(.855, .924); b.set_xlim(-.04, .015)
a.set_xticks([.86, .88, .90, .92]); b.set_xticks([-.03, -.02, -.01, 0, .01])
a.set_xlabel("Macro-AUROC"); b.set_xlabel("Difference from the mean of the random sets"); b.tick_params(axis="y", length=0, labelleft=False)
for ax, l in ((a, "a"), (b, "b")): ax.grid(axis="x", alpha=.3); ax.set_axisbelow(True); ax.set_title(l, loc="left", fontweight="bold")
fig.savefig(OUT / "fig_random.png", dpi=400); print("saved fig_random.png to", OUT.resolve())

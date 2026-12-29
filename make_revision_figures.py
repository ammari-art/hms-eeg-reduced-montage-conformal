"""Draws the three figures added in the second revision: fig_split (Figure 1), fig_reliability (Figure 3), fig_conformal (Figure 5).

Usage: python make_revision_figures.py RESULTS_DIR [OUTPUT_DIR]
Runs posthoc_analysis.py (same folder) on RESULTS_DIR and draws from the values it computes (about 90 seconds).
Needs numpy, pandas, scipy and matplotlib.
"""
import contextlib, io, runpy, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "."); OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ["posthoc_analysis.py", RES]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(str(Path(__file__).resolve().parent / "posthoc_analysis.py"))

plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE, GREY = "#1F5A93", "#C0561A", "#4D4D4D"
letter = lambda ax, t: ax.text(-0.18, 1.02, t, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

# ---- Figure 1: allocation of patients
PAT, fold, half = g["PAT"], g["fold"], g["half"]
n_pat, n_rec = len(np.unique(PAT)), len(PAT); held = [len(np.unique(PAT[fold == f])) for f in range(5)]
rest = n_pat - held[4]; stop = int(rest * .10); cal = len(np.unique(PAT[(fold == 4) & (half == 0)])); test = held[4] - cal
fig, ax = plt.subplots(figsize=(7.1, 2.75)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(-.5, 100.5); ax.set_ylim(-.5, 40); ax.axis("off")

def box(x, y, w, h, t, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", fc=fc, ec="#444444", lw=.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)

def arrow(a, b): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=.9, color="#444444", shrinkA=0, shrinkB=0))

LB, LO = "#DCE6F0", "#F3D9A8"
box(0, 14.5, 19, 14, f"{n_pat:,} patients\n{n_rec:,} recordings\n(one window each)", "#FFFFFF")
for i in range(5): box(24, 29 - i * 6, 12, 4.6, f"Fold {i + 1}: {held[i]}", LO if i == 4 else LB, 7)
ax.text(30, 37.3, "GroupKFold by patient", ha="center", va="center", fontsize=8); arrow((19, 21.5), (23.6, 21.5))
box(41, 23, 16, 9.5, f"Four folds\n{rest:,} patients", LB); box(41, 3, 16, 9.5, f"Held-out fold\n{held[4]} patients", LO)
arrow((36.4, 27), (40.6, 27.8)); arrow((36.4, 7.3), (40.6, 7.6))
box(62, 29.5, 38, 8, f"Training: {rest - stop:,} patients\nmodel weights", LB)
box(62, 20, 38, 8, f"Early stopping: {stop} patients\ncheckpoint with lowest KL", LB)
box(62, 9.5, 38, 8, f"Calibration half: {cal} patients\ntemperature, conformal thresholds", LO, 7.6)
box(62, 0, 38, 8, f"Test half: {test} patients\nall reported metrics", "#F0B878")
for a, b in (((57, 28.5), (61.6, 33)), ((57, 27), (61.6, 24.5)), ((57, 8.5), (61.6, 13)), ((57, 7), (61.6, 4.5))): arrow(a, b)
fig.savefig(OUT / "fig_split.png"); plt.close(fig)

# ---- Figure 3: reliability after temperature scaling (bins with at least 30 windows)
def rel(p, target, nb=10):
    c = p.max(1); b = np.clip(np.ceil(c * nb).astype(int) - 1, 0, nb - 1)
    return np.array([(c[b == k].mean(), target[b == k].mean()) for k in range(nb) if (b == k).sum() >= 30])

ti, lt, Yt = g["ti"], g["lt"], g["Yt"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained", sharey=True)
for j, (a, t) in enumerate(zip(axs, ("Against the majority label", "Against the vote share"))):
    a.plot([.2, 1], [.2, 1], color="#6B6B6B", lw=.9, ls="--")
    for n, col, mk, ls, lab in (("full18_kl", BLUE, "o", "-", "Full montage (18 channels)"), ("temporal8_kl", ORANGE, "s", "--", "Temporal chains (8 channels)")):
        p = g["P"][n][ti]; am = p.argmax(1); r = rel(p, (am == lt).astype(float) if j == 0 else Yt[np.arange(len(p)), am])
        a.plot(r[:, 0], r[:, 1], color=col, marker=mk, ms=4.5, lw=1.2, ls=ls, label=lab)
    a.set_title(t); a.set_xlabel("Predicted probability of top class"); a.set_xlim(.2, 1.02); a.set_ylim(.2, 1.02)
axs[0].set_ylabel("Observed frequency"); axs[0].legend(loc="upper left"); letter(axs[0], "a"); letter(axs[1], "b")
fig.savefig(OUT / "fig_reliability.png"); plt.close(fig)

# ---- Figure 5: worst-decile coverage against its expected value; plausible-set coverage against set size
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained"); xs = np.arange(3)
for off, M, col, mk, lab in ((-.17, "Naive", BLUE, "o", "naive"), (.17, "PL", ORANGE, "s", "patient-level")):
    o, e, lo, hi = np.array([g["EXPECT"]["full18_kl", M, m] for m in (1, 5, 10)]).T
    a.errorbar(xs + off - .06, e, yerr=[e - lo, hi - e], fmt=mk, mfc="white", mec=col, ecolor=col, ms=5, lw=1.1, capsize=2, label=f"Expected, {lab}")
    a.plot(xs + off + .06, o, mk, color=col, ms=5.5, ls="none", label=f"Observed, {lab}")
a.axhline(.9, color="#6B6B6B", lw=.9, ls="--"); a.text(-.42, .908, "90% target", fontsize=7, color="#555555", va="bottom")
a.set_xticks(xs, ["All", "≥ 5 windows", "≥ 10 windows"]); a.set_xlim(-.5, 2.5); a.set_ylim(.5, .96)
a.set_xlabel("Test patients included"); a.set_ylabel("Worst-decile patient coverage"); a.legend(fontsize=7, loc="lower right")
for M, col, mk, ls, lab in (("Naive", BLUE, "o", "-", "Naive"), ("PL", ORANGE, "s", "--", "Patient-level"), ("Mondrian", GREY, "^", ":", "Class-conditional")):
    c = np.array([v[M] for v in g["CURVE"].values()]); c = c[np.argsort(c[:, 2])]                          # columns: coverage, worst decile, set size, plausible-set coverage
    b.plot(c[:, 2], c[:, 3], color=col, marker=mk, ms=4, lw=1.2, ls=ls, label=lab)
b.set_xlabel("Mean set size (classes)"); b.set_ylabel("Plausible-set coverage"); b.set_xlim(.9, 4.05); b.set_ylim(.55, 1.0); b.legend(loc="lower right")
letter(a, "a"); letter(b, "b"); fig.savefig(OUT / "fig_conformal.png"); plt.close(fig)
print("saved fig_split.png, fig_reliability.png and fig_conformal.png to", OUT.resolve())

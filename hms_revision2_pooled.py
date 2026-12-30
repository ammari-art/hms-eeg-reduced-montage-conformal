"""Comparisons of the second revision that need the saved predictions of several runs. CPU only; nothing is trained.

1. Loss and montage contrasts averaged over the three training seeds.
2. Fixed montages and trained selectors against the mean of the random channel or electrode sets.

Usage: R6_ROOTS=dir1:dir2:... python hms_revision2_pooled.py
Each folder holds oof_*.npz files; one of them also holds meta_used.csv. Together they must contain the outputs of
hms_disagreement_reduced_montage.py, of hms_revision_experiments.py (R1 and R2) and of hms_revision2_experiments.py (R4).
Contrasts with missing files are skipped and reported. Without R6_ROOTS the script loads the authors' Kaggle runs
through kagglehub, which works only in an interactive Kaggle session of an account that can see them.
Output: R6MODEL (pooled metrics of one model), R6SET (a group of random sets), R6CON (difference, 95% interval, p).
"""
import json, os, shutil
from pathlib import Path
import numpy as np, pandas as pd

ROOTS = [r for r in os.environ.get("R6_ROOTS", "").split(":") if r]
if not ROOTS:
    import kagglehub
    for h in ("ammaridr/notebook221ab9193b", "ammaridr/fork-of-notebook221ab9193b/versions/7",
              "ammaridr/fork-of-notebook221ab9193b/versions/6", "ammaridr/hms-eeg-revision-2/versions/1"):
        try:
            p = kagglehub.notebook_output_download(h)                    # versions of one notebook share a folder: copy each one out
            q = Path(f"/tmp/r6/{len(ROOTS)}"); q.mkdir(parents=True, exist_ok=True)
            fs = [*Path(p).rglob("oof_*.npz"), *Path(p).rglob("meta_used.csv")]
            for f in fs: shutil.copy(f, q / f.name)
            ROOTS.append(str(q)); print("OK", h, [f.stem for f in fs], flush=True)
        except Exception as e:
            print("NOT LOADED", h, type(e).__name__, str(e)[:300], flush=True)
F, M = {}, None
for r in ROOTS:
    for f in sorted(Path(r).rglob("oof_*.npz")): F.setdefault(f.stem[4:], f)
    for f in Path(r).rglob("meta_used.csv"): M = M or f
print("R6FILES", json.dumps(sorted(F)), flush=True)
VOTES = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
meta = pd.read_csv(M); V = meta[VOTES].values.astype(float); nv = V.sum(1); Y = V / nv[:, None]; lab = Y.argmax(1); PAT = meta.patient_id.values

def softmax(z, T=1.0):
    z = np.asarray(z, float) / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def kl_i(y, p):
    p = np.clip(p, 1e-15, 1); return np.where(y > 0, y * (np.log(np.clip(y, 1e-15, 1)) - np.log(p)), 0).sum(1)
def fit_grid(L, y):                                  # temperature as in the main pipeline
    f = lambda g: [kl_i(y, softmax(L, T)).mean() for T in g]
    g = np.exp(np.linspace(np.log(.25), np.log(8), 200)); T0 = g[int(np.argmin(f(g)))]
    h = np.linspace(T0 * .9, T0 * 1.1, 101); return float(h[int(np.argmin(f(h)))])

z = np.load(F["full18_kl"], allow_pickle=True); fold, half = z["fold"], z["half"]
ti = np.where(half == 1)[0]; Yt, lt, nt = Y[ti], lab[ti], nv[ti]
up, pi = np.unique(PAT[ti], return_inverse=True); npt = len(up)
B = int(os.environ.get("R6_B", 5000)); rng = np.random.default_rng(2026); cnt = np.zeros((B + 1, npt), np.float32); cnt[0] = 1
for b in range(1, B + 1): cnt[b] = np.bincount(rng.integers(0, npt, npt), minlength=npt)      # row 0 = the observed sample
STR = {">=1": nt >= 1, ">=10": nt >= 10}

def boot_kl(p, m):
    x = kl_i(Yt, p)
    return (cnt @ np.bincount(pi[m], weights=x[m], minlength=npt)) / (cnt @ np.bincount(pi[m], minlength=npt).astype(float))
def boot_auc(p, m):                                  # macro one-vs-rest AUROC with patient weights, ties counted half
    idx = np.where(m)[0]; out = np.zeros((B + 1, 6))
    for c in range(6):
        o = idx[np.argsort(p[idx, c], kind="stable")]; pos = (lt[o] == c); pp = pi[o]
        for s in range(0, B + 1, 250):
            w = cnt[s:s + 250][:, pp].astype(np.float64); wp = w * pos; wn = w - wp
            out[s:s + 250, c] = (wp * (np.cumsum(wn, 1) - wn / 2)).sum(1) / (wp.sum(1) * wn.sum(1))
    return out.mean(1)

G = {}
def get(n):
    if n not in G:
        d = np.load(F[n], allow_pickle=True)
        assert (d["eeg_id"] == meta.eeg_id.values).all() and (d["fold"] == fold).all() and (d["half"] == half).all(), n
        L = d["logits"].astype(float); p = np.full((len(meta), 6), np.nan)
        for f in range(5):
            c = (fold == f) & (half == 0); p[fold == f] = softmax(L[fold == f], fit_grid(L[c], Y[c]))
        G[n] = {(m, s): fn(p[ti], w) for s, w in STR.items() for m, fn in (("KL", boot_kl), ("AUROC", boot_auc))}
        print("R6MODEL", json.dumps({"name": n, **{f"{m} {s}": round(float(v[0]), 4) for (m, s), v in G[n].items()}}), flush=True)
    return G[n]
def contrast(tag, a, b):                             # mean over models in a minus mean over models in b
    miss = [n for n in a + b if n not in F]
    if miss: print("R6SKIP", tag, miss, flush=True); return
    r = {}
    for k in get("full18_kl"):
        d = np.mean([get(n)[k] for n in a], 0) - np.mean([get(n)[k] for n in b], 0); s = d[1:]
        r[" ".join(k)] = [round(float(d[0]), 4), *np.round(np.percentile(s, [2.5, 97.5]), 4).tolist(),
                          round(float(min(1, max(2 * min((s <= 0).mean(), (s >= 0).mean()), 2 / B))), 4)]
    print("R6CON", json.dumps({"contrast": tag, **r}), flush=True)

S = lambda n: [n, n + "_s1", n + "_s2"]
contrast("CE - KL, full montage, three seeds", S("full18_ce"), S("full18_kl"))
contrast("temporal8 - full18, KL, three seeds", S("temporal8_kl"), S("full18_kl"))
R8, E10, R4 = [[f"{q}_d{i}_kl" for i in range(n)] for q, n in (("rand8", 6), ("relec10", 5), ("rand4", 6))]
for q, x in (("rand8", R8), ("relec10", E10), ("rand4", R4)):
    if all(n in F for n in x):
        v = {" ".join(k): [get(n)[k][0] for n in x] for k in get("full18_kl")}
        print("R6SET", json.dumps({"set": q, **{k: dict(mean=round(float(np.mean(u)), 4), sd=round(float(np.std(u, ddof=1)), 4),
                                                         min=round(float(min(u)), 4), max=round(float(max(u)), 4)) for k, u in v.items()}}), flush=True)
    contrast(f"mean {q} - full18", x, ["full18_kl"])
for a in (["temporal8_kl"], S("temporal8_kl"), ["parasagittal8_kl"], ["learned_k8_kl"], ["topk_k8_kl"], ["topk_k8_kl", "topk_k8_kl_s1"]):
    contrast(f"{'+'.join(a)} - mean rand8", a, R8)
for a in (["temporal8_kl"], S("temporal8_kl"), ["parasagittal8_kl"]): contrast(f"{'+'.join(a)} - mean relec10", a, E10)
for a in (["frontotemporal4_kl"], ["learned_k4_kl"], ["topk_k4_kl"]): contrast(f"{'+'.join(a)} - mean rand4", a, R4)
print("R6DONE", flush=True)

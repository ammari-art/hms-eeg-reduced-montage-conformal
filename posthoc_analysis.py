"""Post hoc analyses of the second revision, computed from the saved out-of-fold predictions (no retraining).

Usage: python posthoc_analysis.py RESULTS_DIR
RESULTS_DIR holds meta_used.csv and oof_*.npz written by hms_disagreement_reduced_montage.py.
Needs numpy, pandas and scipy. Prints every number; writes nothing.
"""
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

if int(np.__version__.split(".")[0]) >= 2: np.set_printoptions(legacy="1.25")    # print plain numbers
D = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
VOTES = ["seizure_vote", "lpd_vote", "gpd_vote", "lrda_vote", "grda_vote", "other_vote"]
CL = ["Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other"]
A = 0.10
meta = pd.read_csv(D / "meta_used.csv")
V = meta[VOTES].values.astype(float); nv = V.sum(1); Y = V / nv[:, None]; lab = Y.argmax(1); PAT = meta.patient_id.values


def softmax(z, T=1.0):
    z = np.asarray(z, float) / T; z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def kl_i(y, p):
    p = np.clip(p, 1e-15, 1); return np.where(y > 0, y * (np.log(np.clip(y, 1e-15, 1)) - np.log(p)), 0).sum(1)

def fit_grid(L, y):                                  # temperature as in the main pipeline
    f = lambda g: [kl_i(y, softmax(L, T)).mean() for T in g]
    g = np.exp(np.linspace(np.log(.25), np.log(8), 200)); T0 = g[int(np.argmin(f(g)))]
    h = np.linspace(T0 * .9, T0 * 1.1, 101); return float(h[int(np.argmin(f(h)))])

def fit_T(L, y):                                     # faster search, only for the 200 repeated divisions
    r = minimize_scalar(lambda t: kl_i(y, softmax(L, np.exp(t))).mean(), bounds=(np.log(.25), np.log(8)),
                        method="bounded", options=dict(xatol=1e-3)); return float(np.exp(r.x))

def auc1(pos, s):
    n1 = pos.sum(); n0 = len(pos) - n1; r = rankdata(s); return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

aucs = lambda l, p: np.array([auc1(l == c, p[:, c]) for c in range(6)])
ci = lambda x: np.nanpercentile(x, [2.5, 97.5]).round(4).tolist()
pv = lambda x: max(2 * min((x <= 0).mean(), (x >= 0).mean()), 2 / len(x))

names = sorted(f.stem[4:] for f in D.glob("oof_*.npz")); O = {}
for n in names:
    d = np.load(D / f"oof_{n}.npz", allow_pickle=True); assert (d["eeg_id"] == meta.eeg_id.values).all()
    O[n] = (d["logits"].astype(float), d["fold"], d["half"])
_, fold, half = O["full18_kl"]
print("same folds and halves in all models:", all((O[n][1] == fold).all() and (O[n][2] == half).all() for n in names))
P = {}
for n in names:
    L = O[n][0]; p = np.full((len(meta), 6), np.nan)
    for f in range(5):
        c = (fold == f) & (half == 0); p[fold == f] = softmax(L[fold == f], fit_grid(L[c], Y[c]))
    P[n] = p
te = half == 1; ti = np.where(te)[0]; Yt, lt, nt = Y[ti], lab[ti], nv[ti]
up, pi = np.unique(PAT[ti], return_inverse=True); npt = len(up)

print("\n# 1. Ties in the majority label")
tie = (V == V.max(1, keepdims=True)).sum(1) > 1
print(tie.sum(), tie.mean().round(4), {k: tie[m].mean().round(3) for k, m in {"2": nv == 2, "3-9": (nv >= 3) & (nv < 10), ">=10": nv >= 10}.items()})

B = 10000; rng = np.random.default_rng(2026); cnt = np.zeros((B, npt), np.float32)
for b in range(B): cnt[b] = np.bincount(rng.integers(0, npt, npt), minlength=npt)

def boot_mean(x, m):
    a = np.bincount(pi[m], weights=x[m], minlength=npt).astype(np.float32); c = np.bincount(pi[m], minlength=npt).astype(np.float32)
    return (cnt @ a) / (cnt @ c)

def boot_auc(p, m, nb=B):
    idx = np.where(m)[0]; out = np.zeros((nb, 6), np.float32)
    for c in range(6):
        o = idx[np.argsort(p[idx, c], kind="stable")]; pos = (lt[o] == c).astype(np.float32); pp = pi[o]
        for s in range(0, nb, 500):
            w = cnt[s:s + 500][:, pp]; wn = w * (1 - pos); wp = w * pos
            out[s:s + 500, c] = (wp * np.cumsum(wn, 1)).sum(1) / (wp.sum(1) * wn.sum(1))
    return out.mean(1)

print("\n# 2. Vote-distribution minus majority-label training, KL by number of votes and agreement")
dk = kl_i(Yt, P["full18_kl"][ti]) - kl_i(Yt, P["full18_ce"][ti]); dom = Yt.max(1); g3 = nt >= 3
for k, m in {"all": nt > 0, "<3": nt < 3, "3-9": g3 & (nt < 10), ">=3": g3, ">=5": nt >= 5, ">=10": nt >= 10, "high agr": g3 & (dom >= .8),
             "moderate": g3 & (dom < .8) & (dom >= .5), "low": g3 & (dom < .5), "3-9 high": g3 & (nt < 10) & (dom >= .8),
             ">=10 high": (nt >= 10) & (dom >= .8), ">=10 lower": (nt >= 10) & (dom < .8)}.items():
    b = boot_mean(dk, m); print(f"{k:10s} n {m.sum():5d} d {dk[m].mean():+.4f} {ci(b)} p {pv(b):.4f} detectable {2.8 * b.std():.4f}")
bw = (cnt @ np.bincount(pi, weights=dk * nt, minlength=npt).astype(np.float32)) / (cnt @ np.bincount(pi, weights=nt, minlength=npt).astype(np.float32))
print("vote-weighted", round((dk * nt).sum() / nt.sum(), 4), ci(bw))

print("\n# 3. Montages: pooled macro-AUROC and difference from the full montage; subsets by label quality")
allm = nt > 0; ab = {n: boot_auc(P[n][ti], allm) for n in names}; me = {n: aucs(lt, P[n][ti]).mean() for n in names}
for n in names: print(f"{n:20s} {me[n]:.4f} d {me[n] - me['full18_kl']:+.4f} {ci(ab[n] - ab['full18_kl'])}")
for n in ("parasagittal8_kl", "learned_k10_kl"): x = ab[n] - ab["temporal8_kl"]; print(n, "- temporal8", round(me[n] - me["temporal8_kl"], 4), ci(x), "p", pv(x))
for k, m in {">=5": nt >= 5, ">=10": nt >= 10, "no ties": ~tie[ti]}.items(): print(k, m.sum(), {n: round(aucs(lt[m], P[n][ti][m]).mean(), 3) for n in names})

print("\n# 4. Sensitivity at fixed specificity and with tuned class offsets (set on the calibration half)")
def tuned(n):
    pred = np.zeros(len(meta), int); lp = np.log(np.clip(P[n], 1e-9, 1))
    for f in range(5):
        c = np.where((fold == f) & (half == 0))[0]; w = np.zeros(6)
        ba = lambda w: np.mean([((lp[c] + w).argmax(1)[lab[c] == k] == k).mean() for k in range(6)]); best = ba(w)
        for _ in range(4):
            for k in range(6):
                for v in np.linspace(-2, 3, 51):
                    w2 = w.copy(); w2[k] = v; b = ba(w2)
                    if b > best + 1e-9: best, w = b, w2
        t = (fold == f) & te; pred[t] = (lp[t] + w).argmax(1)
    return pred
for n in ("full18_kl", "temporal8_kl"):
    for sp in (.90, .95):
        h = np.zeros((len(meta), 6), bool)
        for f in range(5):
            c = (fold == f) & (half == 0); t = (fold == f) & te
            for k in range(6): h[t, k] = P[n][t, k] > np.quantile(P[n][c & (lab != k), k], sp)
        print(n, "specificity", sp, [round(h[te & (lab == k), k].mean(), 3) for k in range(6)])
    pr = tuned(n); print(n, "tuned", [round((pr[te & (lab == k)] == k).mean(), 3) for k in range(6)], "LRDA precision", round((lab[te & (pr == 3)] == 3).mean(), 3))

# ---- conformal prediction
def q_plain(s, a=A):
    n = len(s); k = int(math.ceil((n + 1) * (1 - a))); return 1.0 if k > n else float(np.sort(s)[k - 1])
def q_w(s, w, a=A):
    o = np.argsort(s); s, w = s[o], w[o]; al = np.append(w, w.mean()); c = np.cumsum(al) / al.sum(); i = int(np.searchsorted(c, 1 - a)); return 1.0 if i >= len(s) else float(s[i])
def sets(p, q):
    S = (1 - p) <= (np.asarray(q)[None] if np.ndim(q) else q); e = ~S.any(1); S[e, p[e].argmax(1)] = True; return S
def one_per_pat(pat, rng):
    r = rng.permutation(len(pat)); _, i = np.unique(pat[r], return_index=True); return r[i]
def wd(cov, pat, mn=1):
    _, i, c = np.unique(pat, return_inverse=True, return_counts=True); m = np.bincount(i, weights=cov) / c; return np.quantile(m[c >= mn], .1)
TM = {}
def fit_main(name, f):                               # temperature of the main pipeline, kept per model and fold
    if (name, f) not in TM: c = (fold == f) & (half == 0); TM[name, f] = fit_grid(O[name][0][c], Y[c])
    return TM[name, f]
def run_split(name, f, rng, cal=None, tst=None, indep=False, methods=("Naive", "Mondrian", "PW", "PL"), nd=20, a=A, rater=False):
    va = np.where(fold == f)[0]
    main = cal is not None and not indep             # the saved calibration/test division of the main pipeline
    if cal is None:
        u = rng.permutation(np.unique(PAT[va])); cs = set(u[:len(u) // 2]); ic = np.array([x in cs for x in PAT[va]]); cal, tst = va[ic], va[~ic]
    L = O[name][0]; tune = cal
    if indep:
        u = rng.permutation(np.unique(PAT[cal])); s = set(u[:len(u) // 2]); it = np.array([x in s for x in PAT[cal]]); tune, cal = cal[it], cal[~it]
    T = fit_main(name, f) if main else fit_T(L[tune], Y[tune]); pc, pt = softmax(L[cal], T), softmax(L[tst], T); lc = lab[cal]
    if rater: lc = np.array([rng.choice(6, p=Y[i]) for i in cal])
    sc = 1 - pc[np.arange(len(cal)), lc]; out = {}
    if "Naive" in methods: out["Naive"] = [sets(pt, q_plain(sc, a))]
    if "Mondrian" in methods: out["Mondrian"] = [sets(pt, np.array([q_plain(sc[lc == c], a) if (lc == c).any() else 1. for c in range(6)]))]
    if "PW" in methods: _, i, c = np.unique(PAT[cal], return_inverse=True, return_counts=True); out["PW"] = [sets(pt, q_w(sc, 1 / c[i], a))]
    if "PL" in methods: out["PL"] = [sets(pt, q_plain(sc[one_per_pat(PAT[cal], rng)], a)) for _ in range(nd)]
    return tst, out
def met(S, t):
    cov = S[np.arange(len(t)), lab[t]].astype(float); a = Y[t] >= .25
    return dict(cov=cov.mean(), wd=wd(cov, PAT[t]), size=S.sum(1).mean(), rater=(Y[t] * S).sum(1).mean(), pl=(S | ~a).all(1)[a.any(1)].mean())

print("\n# 5. Worst-decile coverage: observed and expected under independence, by minimum number of windows")
rng = np.random.default_rng(7); SV = {}; EXPECT = {}; CURVE = {}      # the last two are used by make_revision_figures.py
for name in ("full18_kl", "temporal8_kl", "full18_ce"):
    for M in ("Naive", "PW", "PL", "Mondrian"):
        obs = {m: [] for m in (1, 5, 10)}; ex = {(j, m): [] for j in (0, 1) for m in (1, 5, 10)}; X2 = [0, 0]; N2 = np.zeros((2, 1000))
        for f in range(5):
            c = np.where((fold == f) & (half == 0))[0]; t = np.where((fold == f) & te)[0]
            S = run_split(name, f, rng, c, t, methods=(M,))[1][M]; cov = [s[np.arange(len(t)), lab[t]].astype(float) for s in S]; cv = cov[0]
            SV.setdefault((name, M), {})[f] = (t, S[0]); u, i, n = np.unique(PAT[t], return_inverse=True, return_counts=True)
            for m in obs: obs[m].append(np.mean([wd(x, PAT[t], m) for x in cov]))
            by_class = np.array([cv[lab[t] == k].mean() if (lab[t] == k).any() else 0 for k in range(6)])[lab[t]]
            for j, pp in enumerate((np.full(len(t), cv.mean()), by_class)):       # j=0 common probability, j=1 given class
                sim = np.stack([np.bincount(i, weights=x, minlength=len(u)) for x in (rng.random((1000, len(t))) < pp)])
                e = np.bincount(i, weights=pp); v = np.maximum(np.bincount(i, weights=pp * (1 - pp)), 1e-9)
                X2[j] += ((np.bincount(i, weights=cv) - e) ** 2 / v).sum(); N2[j] += ((sim - e) ** 2 / v).sum(1)
                for m in (1, 5, 10): ex[j, m].append(np.quantile((sim / n)[:, n >= m], .1, axis=1))
        for m in (1, 5, 10):
            r = [np.mean(ex[j, m], 0) for j in (0, 1)]
            EXPECT[name, M, m] = (np.mean(obs[m]), r[0].mean(), *np.percentile(r[0], [2.5, 97.5]))
            print(f"{name} {M:8s} >={m:2d} windows: observed {np.mean(obs[m]):.3f} | common {r[0].mean():.3f} [{np.percentile(r[0], 2.5):.3f}, {np.percentile(r[0], 97.5):.3f}]"
                  f" | given class {r[1].mean():.3f} [{np.percentile(r[1], 2.5):.3f}, {np.percentile(r[1], 97.5):.3f}] share of simulations <= observed {(r[1] <= np.mean(obs[m])).mean():.3f}")
        print("   dispersion ratio common / given class", [round(X2[j] / N2[j].mean(), 2) for j in (0, 1)], "p", [(1 + (N2[j] >= X2[j]).sum()) / 1001 for j in (0, 1)])

print("\n# 6. 200 random calibration/test divisions, full montage")
rows = []
for r in range(200):
    for ind in (False, True):
        acc = {}
        for f in range(5):
            t, o = run_split("full18_kl", f, np.random.default_rng(1000 * r + 10 * f + ind), indep=ind, nd=5)
            for M, S in o.items(): mm = [met(s, t) for s in S]; acc.setdefault(M, []).append({k: np.mean([x[k] for x in mm]) for k in mm[0]})
        rows += [dict(r=r, ind=ind, M=M, **{k: np.mean([x[k] for x in v]) for k in v[0]}) for M, v in acc.items()]
RS = pd.DataFrame(rows); print(RS.groupby(["ind", "M"])[["cov", "wd", "size", "pl", "rater"]].agg(["mean", "std"]).round(3).to_string())
for ind in (False, True):
    w = RS[RS.ind == ind].pivot(index="r", columns="M", values="wd")
    for M in ("PW", "PL", "Mondrian"): x = w[M] - w["Naive"]; print("independent" if ind else "shared", M, "- Naive", round(x.mean(), 3), np.percentile(x, [2.5, 97.5]).round(3))

print("\n# 7. Low-coverage patients chosen on half of their windows and described on the other half")
cc = np.full(len(meta), np.nan)
for f, (t, S) in SV["full18_kl", "Naive"].items(): cc[t] = S[np.arange(len(t)), lab[t]]
cc = cc[ti]; pf = P["full18_kl"][ti]; ok = (pf.argmax(1) == lt).astype(float); conf = pf.max(1)
ent = -(np.where(Yt > 0, Yt * np.log(np.clip(Yt, 1e-12, 1)), 0)).sum(1); n_ = np.bincount(pi); el = np.where(n_ >= 4)[0]; rg = np.random.default_rng(3); out = []
start = np.r_[0, np.cumsum(n_)[:-1]]
for _ in range(500):
    o = np.lexsort((rg.random(len(pi)), pi)); pos = np.zeros(len(pi), int); pos[o] = np.arange(len(pi)) - start[pi[o]]; a = pos < n_[pi] // 2
    ma = np.bincount(pi[a], weights=cc[a], minlength=npt) / np.maximum(np.bincount(pi[a], minlength=npt), 1)
    low = np.zeros(npt, bool); low[el] = ma[el] <= np.quantile(ma[el], .1); b = ~a & np.isin(pi, el); lo, hi = b & low[pi], b & ~low[pi]; h = nt >= 10
    out.append([cc[lo].mean(), cc[hi].mean(), ok[lo].mean(), ok[hi].mean(), conf[lo].mean(), conf[hi].mean(), ent[lo & h].mean(), ent[hi & h].mean()])
print(dict(zip(["cov low", "cov rest", "acc low", "acc rest", "conf low", "conf rest", "entropy>=10 low", "rest"], np.nanmean(out, 0).round(3))))

print("\n# 8. Logistic model of a missed majority label (standard errors clustered by patient) and intraclass correlation")
Xd = np.column_stack([np.ones(len(cc)), ent, np.log(nt), conf] + [(lt == k).astype(float) for k in range(5)]); yb = 1 - cc; b = np.zeros(Xd.shape[1])
for _ in range(50):
    mu = 1 / (1 + np.exp(-Xd @ b)); H = (Xd * (mu * (1 - mu))[:, None]).T @ Xd; st = np.linalg.solve(H, Xd.T @ (yb - mu)); b += st
    if abs(st).max() < 1e-9: break
G = np.zeros((npt, Xd.shape[1])); np.add.at(G, pi, Xd * (yb - mu)[:, None]); Hi = np.linalg.inv(H); se = np.sqrt(np.diag(Hi @ (G.T @ G) @ Hi))
for nm, bb, s in list(zip(["int", "vote entropy", "log votes", "top prob"] + CL[:5], b, se))[1:]:
    print(f"{nm:13s} OR {np.exp(bb):.2f} [{np.exp(bb - 1.96 * s):.2f}, {np.exp(bb + 1.96 * s):.2f}]")
m_ = np.bincount(pi, weights=cc) / n_; N = len(cc); MSB = (n_ * (m_ - cc.mean()) ** 2).sum() / (npt - 1); MSW = ((cc - m_[pi]) ** 2).sum() / (N - npt)
n0 = (N - (n_ ** 2).sum() / N) / (npt - 1); print("ICC", round((MSB - MSW) / (MSB + (n0 - 1) * MSW), 3))

print("\n# 9. Plausible-set coverage without empty sets, by votes, and against set size")
for tau in (.2, .25, 1 / 3, .5):
    a = Y >= tau - 1e-9; print(round(tau, 2), "empty", int((~a[te].any(1)).sum()), {M: round(np.mean([(S | ~a[t]).all(1)[a[t].any(1)].mean() for t, S in SV["full18_kl", M].values()]), 3) for M in ("Naive", "PW", "PL")})
for k, g in {"1": nv == 1, "2": nv == 2, "3-9": (nv >= 3) & (nv < 10), ">=10": nv >= 10}.items():
    print("votes", k, {M: round(np.concatenate([(S[g[t]] | ~(Y[t][g[t]] >= .25)).all(1) for t, S in SV["full18_kl", M].values()]).mean(), 3) for M in ("Naive", "PW", "PL")})
for a_ in (.02, .03, .05, .075, .1, .15, .2, .25, .3, .4):
    r_ = {}
    for f in range(5):
        c = np.where((fold == f) & (half == 0))[0]; t = np.where((fold == f) & te)[0]
        for M, S in run_split("full18_kl", f, np.random.default_rng(f), c, t, nd=10, a=a_)[1].items(): x = [met(s, t) for s in S]; r_.setdefault(M, []).append([np.mean([y[k] for y in x]) for k in ("cov", "wd", "size", "pl")])
    CURVE[a_] = {M: np.mean(v, 0) for M, v in r_.items()}
    print("alpha", a_, {M: np.mean(v, 0).round(3).tolist() for M, v in r_.items()}, "(coverage, worst decile, size, plausible)")

print("\n# 10. Coverage of a randomly drawn expert; conformal score on the label of a random expert")
rr = {}; gv = {"1-2": nv < 3, "3-9": (nv >= 3) & (nv < 10), ">=10": nv >= 10}
for r in range(20):
    for f in range(5):
        c = np.where((fold == f) & (half == 0))[0]; t = np.where((fold == f) & te)[0]
        for M, S in run_split("full18_kl", f, np.random.default_rng(100 * r + f), c, t, methods=("Naive", "PL"), nd=3, rater=True)[1].items():
            for s in S: e = (Y[t] * s).sum(1); rr.setdefault(M, []).append([e.mean(), s.sum(1).mean()] + [e[g[t]].mean() for g in gv.values()])
for M, v in rr.items(): print("expert-label score", M, np.mean(v, 0).round(3).tolist(), "(all, set size, 1-2, 3-9, >=10 votes)")
print("majority-label score, by votes", {k: round(np.mean([(Y[t] * S).sum(1)[g[t]].mean() for t, S in SV["full18_kl", "Naive"].values()]), 3) for k, g in gv.items()})

print("\n# 11. Calibration on the pooled test halves, 2,000 patient resamples")
W = cnt[:2000][:, pi]; W1 = np.ones((1, len(pi)), np.float32)
def ece(cf, target, w, nb=15):
    b_ = np.clip(np.ceil(cf * nb).astype(int) - 1, 0, nb - 1); e = 0
    for k in range(nb):
        m = b_ == k
        if m.any(): e = e + np.abs((w[:, m] * (target[m] - cf[m])).sum(1)) / w.sum(1)
    return e
def measures(p, w):
    am = p.argmax(1); return dict(top=ece(p.max(1), (am == lt).astype(float), w), vote_share=ece(p.max(1), Yt[np.arange(len(p)), am], w),
        classwise=np.mean([ece(p[:, k], (lt == k).astype(float), w) for k in range(6)], 0), brier=(w @ ((p - np.eye(6)[lt]) ** 2).sum(1)) / w.sum(1))
M0, M0b = measures(P["full18_kl"][ti], W1), measures(P["full18_kl"][ti], W); print("full18_kl", {k: round(float(v[0]), 4) for k, v in M0.items()})
raw = measures(softmax(O["full18_kl"][0][ti]), W1); print("before temperature scaling", {k: round(float(v[0]), 4) for k, v in raw.items()})
for n in ("temporal8_kl", "parasagittal8_kl", "frontotemporal4_kl", "frontal2_kl", "learned_k10_kl"):
    e, eb = measures(P[n][ti], W1), measures(P[n][ti], W); print(n, "minus full", {k: (round(float(e[k][0] - M0[k][0]), 4), ci(eb[k] - M0b[k])) for k in e})

print("\n# 12. Further numbers quoted in the text")
mx = V.max(1, keepdims=True); pairs = {}
for i in np.where(tie)[0]: k = "-".join(CL[c] for c in np.where(V[i] == mx[i])[0]); pairs[k] = pairs.get(k, 0) + 1
print("commonest ties", sorted(pairs.items(), key=lambda x: -x[1])[:4])
x = boot_auc(P["full18_ce"][ti], nt >= 10, 2000) - boot_auc(P["full18_kl"][ti], nt >= 10, 2000); m = nt >= 10
print("macro-AUROC, >=10 votes, vote-distribution minus majority-label training", round(aucs(lt[m], P["full18_kl"][ti][m]).mean() - aucs(lt[m], P["full18_ce"][ti][m]).mean(), 4), ci(-x))
b = boot_mean(dk, nt > 0); print("all windows, 90% interval of the KL difference", np.percentile(b, [5, 95]).round(4).tolist())
print("whole cohort, >=10 votes:", (nv >= 10).sum(), "windows, high agreement", round((Y.max(1)[nv >= 10] >= .8).mean(), 3), "low", round((Y.max(1)[nv >= 10] < .5).mean(), 3))
def above(n, sp):                                    # one-vs-rest decisions at a specificity set on the calibration half
    h = np.zeros((len(meta), 6), bool)
    for f in range(5):
        c = (fold == f) & (half == 0); t = (fold == f) & te
        for k in range(6): h[t, k] = P[n][t, k] > np.quantile(P[n][c & (lab != k), k], sp)
    return h[ti]
for sp in (.90, .95):
    a, b_ = above("temporal8_kl", sp), above("full18_kl", sp)
    for n, h in (("full", b_), ("temporal", a)): print("achieved specificity", sp, n, [round(1 - h[lt != k, k].mean(), 3) for k in range(6)])
    for k in range(6): d_ = a[:, k].astype(float) - b_[:, k]; print("temporal minus full, specificity", sp, CL[k], round(d_[lt == k].mean(), 3), ci(boot_mean(d_, lt == k)))
for n in ("full18_kl", "temporal8_kl"):
    am, tu = P[n].argmax(1), tuned(n); sens = lambda q: [(q[te & (lab == k)] == k).mean() for k in range(6)]
    print(n, "default rule", np.round(sens(am), 3).tolist(), "balanced accuracy", round(np.mean(sens(am)), 3), "tuned", round(np.mean(sens(tu)), 3), "LRDA precision, default", round((lab[te & (am == 3)] == 3).mean(), 3))
am = P["full18_kl"].argmax(1); L3 = te & (lab == 3); mo = L3 & (am == 5)
print("LRDA windows assigned to", {CL[k]: round((am[L3] == k).mean(), 3) for k in range(6)}, "| called other: LRDA second", round((np.argsort(-P["full18_kl"][mo], 1)[:, 1] == 3).mean(), 3),
      "median p(LRDA)", round(np.median(P["full18_kl"][mo, 3]), 3), "share of 'other' votes", round(Y[mo, 5].mean(), 3), "vs recognized", round(Y[L3 & (am == 3), 5].mean(), 3))
print("vote shares in LRDA windows with >=10 votes", dict(zip(CL, Y[(lab == 3) & (nv >= 10)].mean(0).round(3).tolist())))
hit, den = np.zeros(6), np.zeros(6)                  # one expert against the majority of the remaining experts
for v in V[ti][nt >= 10]:
    for c in range(6):
        if v[c] > 0: o = v.copy(); o[c] -= 1; j = o.argmax(); hit[j] += v[c] * (j == c); den[j] += v[c]
print("single expert against the majority of the others, >=10 votes", dict(zip(CL, (hit / den).round(3).tolist())))
for k, m in {"all": nt > 0, ">=5": nt >= 5, ">=10": nt >= 10, "no ties": ~tie[ti]}.items():
    p = P["full18_kl"][ti][m]; l = lt[m]; print(k, "windows per class", np.bincount(l, minlength=6).tolist(), "AUROC", aucs(l, p).round(3).tolist(), "sensitivity", [round((p.argmax(1)[l == c] == c).mean(), 3) for c in range(6)],
        "naive coverage", round(cc[m].mean(), 3), "LRDA", round(cc[m & (lt == 3)].mean(), 3), "temporal loss", round(aucs(l, P["temporal8_kl"][ti][m]).mean() - aucs(l, p).mean(), 4))
print("KL, >=10 votes, full montage", round(kl_i(Yt, pf)[nt >= 10].mean(), 3))

print("\n# 13. Analyses of the first revision")
for n in ("full18_kl", "temporal8_kl"):              # five classes, windows with majority label "other" left out
    r = []
    for f in range(5):
        m = te & (fold == f) & (lab != 5); p = P[n][m][:, :5]; p = p / p.sum(1, keepdims=True); l = lab[m]
        r.append([np.mean([auc1(l == c, p[:, c]) for c in range(5)]), np.mean([(p.argmax(1)[l == c] == c).mean() for c in range(5)])])
    print(n, "five-class macro-AUROC and balanced accuracy", np.mean(r, 0).round(3).tolist(), "SD", np.std(r, axis=0, ddof=1).round(3).tolist())
from scipy.stats import spearmanr
ea = -(np.where(Y > 0, Y * np.log(np.clip(Y, 1e-12, 1)), 0)).sum(1); da = Y.max(1); parts = list(SV["full18_kl", "Naive"].values())
for k in range(6):
    r = [(S[lab[t] == k, k].mean(), S[lab[t] == k].sum(1).mean(), spearmanr(S[lab[t] == k].sum(1), ea[t][lab[t] == k]).correlation) for t, S in parts]; print(CL[k], "coverage, set size, rho", np.mean(r, 0).round(3).tolist())
for k, g in {"high": da >= .8, "moderate": (da < .8) & (da >= .5), "low": da < .5}.items():
    r = []
    for t, S in parts:
        g_ = g[t] & (nv[t] >= 3); s = S[g_]; r.append((s.sum(1).mean(), s[np.arange(len(s)), lab[t][g_]].mean(), (s | ~(Y[t][g_] >= .25)).all(1).mean()))
    print("agreement", k, "set size, coverage, plausible-set coverage", np.mean(r, 0).round(3).tolist())

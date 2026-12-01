"""verify_heldout8.py -- independent recomputation of test 8's ten verdicts from the raw CSV (pandas and numpy only;
imports nothing from the project). Refuses verdicts on an incomplete run.

usage: python verify_heldout8.py RESULTS_CSV [PREDICTIONS_CSV]
"""
import sys, math
import numpy as np, pandas as pd

res = sys.argv[1]; pred = sys.argv[2] if len(sys.argv) > 2 else "heldout8_predictions.csv"
keys = ["layout", "M", "Emax", "seed"]
r = pd.read_csv(res); P = pd.read_csv(pred)
assert set(r.planner) == {"gzz_rev"} and set(r.sim_version) == {"v2.2"} and set(r.seed) <= set(range(151, 156))
assert not r.duplicated(keys + ["K"]).any(), "duplicate run keys"


def cset(c, c2):
    S = {q for q in (c - 1, c, c + 1) if q >= 1}
    if c2 == c2 and c2 not in ("", None):
        c2 = int(c2); S |= {q for q in (c2 - 1, c2, c2 + 1) if q >= 1}
    return S


def unfinished(J):          # sweep must still grow: optimum near the top, slow rise at the top, or optimum at the bottom
    Ks = sorted(J); o = min(J, key=J.get)
    return o >= Ks[-1] - 1 or not all(J[K] > 1.5 * J[o] for K in Ks[-3:]) or (o == Ks[0] and Ks[0] > 1)


def p90(x):
    x = np.sort(np.asarray(x)); return float(x[max(0, math.ceil(0.9 * len(x)) - 1)])


rows, bad = [], []
for pr in P.itertuples():
    g = r[(r.layout == pr.layout) & (r.M == pr.M) & (r.Emax == pr.Emax) & (r.seed == pr.seed)]
    J = dict(zip(g.K.astype(int), g.J.astype(float)))
    if not J or unfinished(J): bad.append((pr.layout, pr.M, pr.Emax, pr.seed, "missing or unfinished")); continue
    o = min(J, key=J.get)
    need = {pr.old, pr.v36, pr.v37} | cset(pr.v36, pr.v36c2) | cset(pr.v37, pr.v37c2)
    if need - set(J): bad.append((pr.layout, pr.M, pr.Emax, pr.seed, sorted(need - set(J)))); continue
    rg = lambda K: J[K] / J[o] - 1
    rows.append(dict(fam=pr.layout, E=pr.Emax, old=rg(pr.old), v36=rg(pr.v36), v37=rg(pr.v37),
                     w_old=abs(pr.old - o) <= 1, w36=abs(pr.v36 - o) <= 1, w37=abs(pr.v37 - o) <= 1,
                     c36=min(rg(q) for q in cset(pr.v36, pr.v36c2)), c37=min(rg(q) for q in cset(pr.v37, pr.v37c2))))
if bad:
    print("INCOMPLETE RUN - no verdicts:"); [print("  ", b) for b in bad]; sys.exit(1)
t = pd.DataFrame(rows); s = t[(t.E == 3e6) & t.fam.isin(["paper", "ring"])]
V = {"K1": t.v37.mean() < t.v36.mean(), "K2": t.w37.mean() >= t.w36.mean(), "K3": p90(t.v37) < p90(t.v36),
     "K4": t.v37.max() < t.v36.max(), "K5": t.v37.mean() < t.old.mean(), "K6": t.c37.mean() < t.c36.mean(),
     "K7": t.c37.mean() < 0.01 and t.c37.max() <= 0.25, "K8": s.v37.mean() < s.v36.mean(),
     "K9": all(g.v37.mean() <= g.v36.mean() for _, g in t.groupby("fam")), "K10": t.w37.mean() >= 0.85}
for nm, g in [("all", t)] + list(t.groupby("fam")):
    print(f"{nm:5s} n={len(g)} | w1 old {g.w_old.mean():.3f} v3.6 {g.w36.mean():.3f} v3.7 {g.w37.mean():.3f} | mean old {g.old.mean():.2%} "
          f"v3.6 {g.v36.mean():.2%} v3.7 {g.v37.mean():.2%} | p90 v3.6 {p90(g.v36):.1%} v3.7 {p90(g.v37):.1%} | max v3.6 {g.v36.max():.1%} "
          f"v3.7 {g.v37.max():.1%} | check v3.6 {g.c36.mean():.2%}/{g.c36.max():.1%} v3.7 {g.c37.mean():.2%}/{g.c37.max():.1%}")
print(f"TEST 8: {sum(V.values())} of {len(V)} hold; failing: {[k for k, v in V.items() if not v]}")

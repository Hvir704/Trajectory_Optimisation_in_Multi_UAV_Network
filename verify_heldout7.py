"""verify_heldout7.py -- independent recompute of the test 7 verdicts from the raw CSV (pandas only, no project code).
usage: python verify_heldout7.py RESULTS_CSV [PREDICTIONS_CSV]"""
import sys, math, numpy as np, pandas as pd
res = sys.argv[1]; pred = sys.argv[2] if len(sys.argv) > 2 else "heldout7_predictions.csv"
def p90(x): x = np.sort(np.asarray(x, float)); return x[max(0, math.ceil(0.9 * len(x)) - 1)]
def cset(a, b):
    S = set()
    for c in (a, b):
        if c is not None and not (isinstance(c, float) and np.isnan(c)): S |= {int(c) + d for d in (-1, 0, 1) if int(c) + d >= 1}
    return S
keys = ["layout", "M", "Emax", "seed"]
r = pd.read_csv(res); P = pd.read_csv(pred).set_index(keys)
def open_edge(J):  # the sweep still has to grow: optimum near the top, slow rise at the top, or optimum at the bottom (K > 1)
    Ks = sorted(J); o = min(J, key=J.get)
    return o >= Ks[-1] - 1 or not all(J[K] > 1.5 * J[o] for K in Ks[-3:]) or (o == Ks[0] and Ks[0] > 1)
bad = []
for pl in ("gzz_rev", "liu_mpga"):
    G = {k: dict(zip(g.K.astype(int), g.J.astype(float))) for k, g in r[r.planner == pl].groupby(keys)}
    bad += [f"{pl}: {len(P) - len(set(G) & set(P.index))} of {len(P)} cells have no rows"] if set(P.index) - set(G) else []
    bad += [f"{pl}: {sum(open_edge(J) for J in G.values())} sweeps not finished"] if any(open_edge(J) for J in G.values()) else []
    for k, J in G.items():
        pr = P.loc[k]; need = {int(pr["old"]), int(pr["v33"]), int(pr[f"v36_{pl}"])} | cset(int(pr[f"v36_{pl}"]), pr[f"v36c2_{pl}"]) | cset(int(pr["v33"]), pr["v33_c2"])
        if need - set(J): bad.append(f"{pl} {k}: sizes {sorted(need - set(J))} not flown"); break
if bad:
    print("INCOMPLETE RUN - no verdicts:"); [print("  ", b) for b in bad]; sys.exit(1)
v = {}
for pl in ("gzz_rev", "liu_mpga"):
    rows = []
    for k, g in r[r.planner == pl].groupby(keys):
        J = dict(zip(g.K.astype(int), g.J.astype(float))); o = min(J, key=J.get); pr = P.loc[k]
        rg = lambda K: J[K] / J[o] - 1 if K in J else np.nan
        def chk(a, b):
            S = cset(a, b); return min(J[q] for q in S if q in J) / J[o] - 1, sum(q not in J for q in S)
        c36, m36 = chk(int(pr[f"v36_{pl}"]), pr[f"v36c2_{pl}"]); creg, mreg = chk(int(pr["v33"]), pr["v33_c2"])
        rows.append(dict(fam=k[0], w36=abs(int(pr[f"v36_{pl}"]) - o) <= 1, wo=abs(int(pr["old"]) - o) <= 1,
                         g36=rg(int(pr[f"v36_{pl}"])), g33=rg(int(pr["v33"])), go=rg(int(pr["old"])), c36=c36, creg=creg, miss=m36 + mreg))
    t = pd.DataFrame(rows)
    v.update({f"G1 {pl}": t.g36.mean() < t.go.mean(), f"G2 {pl}": t.g36.mean() < t.g33.mean(), f"G3 {pl}": p90(t.g36) < p90(t.go),
              f"G4 {pl}": t.g36.max() < t.go.max(), f"G5 {pl}": t.w36.mean() >= t.wo.mean(), f"G6 {pl}": t.c36.mean() < t.creg.mean()})
    if pl == "liu_mpga": v[f"G7 {pl}"] = t.c36.mean() < .005 and t.c36.max() <= .25
    if pl == "gzz_rev": v[f"G8 {pl}"] = t.w36.mean() >= .75
    print(f"{pl}: n={len(t)} | v3.6 w1 {t.w36.mean():.3f} mean {t.g36.mean():.2%} p90 {p90(t.g36):.1%} max {t.g36.max():.1%} | "
          f"old w1 {t.wo.mean():.3f} mean {t.go.mean():.2%} p90 {p90(t.go):.1%} max {t.go.max():.1%} | v3.3 mean {t.g33.mean():.2%} | "
          f"check v3.6 {t.c36.mean():.2%} (max {t.c36.max():.1%}, exact {(t.c36<1e-12).mean():.3f}) vs registered {t.creg.mean():.2%} | "
          f"NaN {int(t.g36.isna().sum() + t.go.isna().sum() + t.g33.isna().sum())} unswept check sizes {int(t.miss.sum())}")
    for fam, s in t.groupby("fam"):
        print(f"   {fam}: v3.6 w1 {s.w36.mean():.2f} mean {s.g36.mean():.1%} max {s.g36.max():.1%} | old w1 {s.wo.mean():.2f} mean {s.go.mean():.1%} max {s.go.max():.1%}")
print("TEST 7:", sum(v.values()), "of", len(v), "hold;", [k for k, x in v.items() if not x])

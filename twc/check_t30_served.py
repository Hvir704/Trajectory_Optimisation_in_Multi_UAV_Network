"""Test 30 on ns-3: is the gain of the reach margin inflated by reference designs that leave a sensor unserved? (26 Dec 2026, post hoc; heldout30_runs.csv)   python twc/check_t30_served.py"""
import csv, os, sys, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import heldout29_final as h
D = {}
for r in csv.DictReader(open(os.path.join(HERE, "heldout30_runs.csv"))): D.setdefault(tuple(r[c] for c in ("layout", "seed", "G", "W")), {})[r["sim"], (r["method"] + " " + r["runs"]).strip()] = (float(r["J"]), int(r["served"]))
ks = sorted(D); M = sorted({m for k in ks for _, m in D[k]}); print(__doc__); print("designs:", M); s = "ns3_1"; se = lambda x: x.std(ddof=1) / len(x) ** .5
nm = lambda L: [m for m in M if m in L or m.split()[0] in [l.split()[0] for l in L]]
O, N = nm(h.OLD), nm(h.NEW); best = lambda k, L: min((D[k][s, m] for m in L), key=lambda z: z[0]); print("aligned:", O, "full:", N)
for l, L in (("aligned", O), ("full", N)): print(f"{l} reference (best on the scoring draws): all sensors served on ns-3 in {sum(best(k, L)[1] for k in ks)} of {len(ks)}")
P = [m for m in M if m not in N]
for l, L in (("full", N), ("aligned", O)):
    q = [k for k in ks if best(k, L)[1]]
    for m in P:
        x = np.array([100 * np.log(D[k][s, m][0] / best(k, L)[0]) for k in ks]); y = np.array([100 * np.log(D[k][s, m][0] / best(k, L)[0]) for k in q]); t = [k for k in q if D[k][s, m][1]]; z = np.array([100 * np.log(D[k][s, m][0] / best(k, L)[0]) for k in t])
        print(f"{m:10s} against {l:8s}: all {x.mean():+.1f} (median {np.median(x):+.1f}, se {se(x):.1f}); reference served, n {len(q)}: {y.mean():+.1f} ({np.median(y):+.1f}, se {se(y):.1f}); both served, n {len(z)}: {z.mean():+.1f} ({np.median(z):+.1f}); own served {sum(D[k][s, m][1] for k in ks)}")
for sim in ("network", "cluster_patrol", "cyc", s):
    x = np.array([100 * np.log(D[k][sim, "margin 40"][0] / D[k][sim, "plain 40"][0]) for k in ks]); f = np.array([100 * np.log(D[k][sim, "margin 40"][0] / min(D[k][sim, m][0] for m in N)) for k in ks]); print(f"{sim:15s} margin 40 against plain 40: {x.mean():+.1f} ({np.median(x):+.1f}, se {se(x):.1f}); against full: {f.mean():+.1f} ({np.median(f):+.1f}, se {se(f):.1f})")
for k in ks: print(k, " ".join(f"{m}: {100*np.log(D[k][s, m][0]/best(k, N)[0]):+.1f}{'' if D[k][s, m][1] else ' UNSERVED'}" for m in P), "| full reference served", best(k, N)[1])
for sim in ("network", "cluster_patrol", "cyc", s):
    for l, L in (("aligned", O), ("full", N)): x = np.sort([100 * np.log(D[k][sim, "margin 40"][0] / min(D[k][sim, m][0] for m in L)) for k in ks]); print(f"TABLE {sim:15s} margin 40 against {l:8s}: mean {x.mean():+.1f} median {np.median(x):+.1f} se {se(x):.1f}; without the largest gain ({x[0]:.1f}): {x[1:].mean():+.1f}; better in {int((x < 0).sum())}")

"""Every number of Table II and of Sections VII-A to VII-C that comes from test 29, with paired standard errors over settings, from heldout29_runs.csv alone.
Gains are 100 ln(age ratio); references are the best of their designs on the scoring draws.   python twc/paper/stations/results_numbers.py > twc/paper/stations/results_numbers.txt"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [os.path.join(T, "dyn"), T, os.path.dirname(T)]
import heldout29_final as h
S = h.load(os.path.join(T, "heldout29_runs.csv")); R = {"aligned": h.OLD, "full": h.NEW}
def val(s, m, q): return np.array([min(S[k][s, x][0] for x in R.get(m, (m,))) for k in q])
def line(t, x): print(f"{t:58s} n {len(x):2d}  mean {x.mean():+6.1f}  median {np.median(x):+6.1f}  se {x.std(ddof=1)/len(x)**.5:4.2f}  better in {int((x < 0).sum())}")
A = [k for k in sorted(S) if k[0] in "abc"]; N = [k for k in sorted(S) if k[0] == "n"]; X = [k for k in A if ("ns3_1", "ours 40") in S[k]]
print(__doc__); print("settings:", len(A), "own simulator,", len(X), "scored elsewhere,", len(N), "designed on ns-3\n")
for s, q, ms in (("network", A, [f"ours {i}" for i in (4, 10, 20, 40, 80, 160)] + [f"sg {i}" for i in (10, 20, 40, 80, 160)]), ("network", X, ["ours 40"]), ("cluster_patrol", X, ["ours 40", "ours 160"]), ("cyc", X, ["ours 40", "ours 160"]), ("ns3_1", X, ["ours 10", "ours 40", "ours 160"]), ("ns3_1", N, [f"ours {i}" for i in (4, 10, 20, 40)] + [f"sg {i}" for i in (10, 20, 40)])):
    o, f = val(s, "aligned", q), val(s, "full", q); print(f"-- {s}, {len(q)} settings"); line("full reference against aligned", f - o)
    for m in ms: line(m + " against aligned", val(s, m, q) - o); line(m + " against full", val(s, m, q) - f)
    for m in ms:
        b = m.replace("ours", "sg")
        if m.startswith("ours") and b in ms: line(m + " against " + b, val(s, m, q) - val(s, b, q))
B = [k for k in A if ("network", "bt 40") in S[k]]; print(f"-- BoTorch, {len(B)} settings")
for i in (40, 80): line(f"bt {i} against ours {i}", val("network", f"bt {i}", B) - val("network", f"ours {i}", B))

"""Recompute of test 26 from the stored designs: rebuilds every network, simulates each stored design again on tour starts 1-7 and recomputes the 24 verdicts with its own code (does not import heldout26_stations or check_log_*).
  python twc/verify_heldout26.py [runs.csv]"""
import csv, json, os, sys, collections; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "heldout26_runs.csv"); T = collections.defaultdict(dict); nets = {}; worst = 0.; ns = bad = 0
for r in csv.DictReader(open(f)):
    key = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"]))
    if key not in nets: nets.clear(); nets[key] = nw.Net(*key)
    n = nets[key]; use, u, K = json.loads(r["design"]); use, u, K = np.array(use, np.int32), np.array(u), np.array(K, np.int32)
    assert abs(u.sum() - 1) < 1e-6 and (u > 0).all() and (K >= 1).all() and use.shape == (n.G, 12) and set(use.ravel()) <= {0, 1, 2}
    a = [n.run((use, u, K), k)[0] for k in range(1, 8)]; J = sum(x[:, 0].sum() for x in a) / 7; sv = int(not any(x[:, 12].any() for x in a)); worst = max(worst, abs(J / float(r["J"]) - 1)); bad += sv != int(r["served"]); ns += 1
    assert (r["method"], r["runs"]) not in T[(r["part"],) + key]; T[(r["part"],) + key][r["method"], r["runs"]] = (100 * np.log(J), sv)
print(f"{ns} designs simulated again in {len(T)} settings; largest relative difference of the age {worst:.1e}; service flags that differ {bad}"); npass = nv = 0
for p in sorted({k[0] for k in T}):
    q = [v for k, v in T.items() if k[0] == p]; g = lambda m, c: np.array([v[m, str(c)][0] for v in q]); e = lambda c: .5 * (g("evo0", c) + g("evo1", c)); ref = np.minimum(g("C", 0), g("C2", 0)); m = g("mid", 40)
    V = {"P1": (np.mean(m - ref), -4), "P2": (np.mean(m > ref + 1), .25), "P3": (np.mean(m - e(40)), -4), "P4": (np.mean(m - e(320)), 0), "P5": (np.mean(g("light", 10) - e(80)), 0), "P6": (sum(1 - v["mid", "40"][1] for v in q), 0)}
    print(p, len(q), {k: (round(float(a), 2), "pass" if a <= b + 1e-9 else "FAIL") for k, (a, b) in V.items()}); npass += sum(a <= b + 1e-9 for a, b in V.values()); nv += 6
print(f"verdicts {npass} of {nv}")

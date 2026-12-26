"""Recompute of test 31: every network design again, every 5th ns-3 row, every 5th C4 row, the margin of every design of ours and of Bayesian optimisation, and the 14 verdicts with separate code.   python twc/verify_heldout31.py [csv]"""
import collections, csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network_f as nf, event_stations_f as es, stations_ns3 as sn
T = collections.defaultdict(dict); big = collections.Counter(); cnt = collections.Counter(); seen = collections.Counter(); bad = low = 0; nets = {}
for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "heldout31_runs.csv"))):
    k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])); m = r["method"] + r["runs"]; J = float(r["J"]); s = r["sim"]; assert (s, m) not in T[k]; T[k][s, m] = (100 * np.log(J), int(r["served"])); d = json.loads(r["design"]); d = (np.array(d[0], np.int32), np.array(d[1]), np.array(d[2], np.int32)); n = nets.setdefault(k, nf.NetF(*k)); seen[s] += 1
    if s != "network" and seen[s] % 5: continue
    if s == "cyc": o = es.simulate(n, d, s); v, ok = o[0].sum(), o[3] == 0
    else: z = [n.run(d, q)[0] for q in range(1, 8)] if s == "network" else [sn.NetNS(*k, chan=1).run(d, q)[0] for q in (1, 2, 3)]; v, ok = np.mean([x[:, 0].sum() for x in z]), not any(x[:, 12].any() for x in z)
    cnt[s] += 1; big[s] = max(big[s], abs(v / J - 1)); bad += int(ok) != int(r["served"])
    if s == "network" and r["method"] in ("ours", "bo"):
        o = n.run(d, 0)[0]; p = n.p
        for g in range(n.G): far = max(np.hypot(*(x - n.c[g])) for x in n.X[n.a == g]); low += n.U * d[1][g] / d[2][g] < (2 * far * p.Pf / p.v + 1.4 * p.Ph * p.B_bits / o[g, 8]) * (1 - 1e-6)
print(f"{len(T)} settings;", ", ".join(f"{c}: {cnt[c]} rows again, largest relative difference {big[c]:.1e}" for c in cnt), f"; service flags that differ {bad}; stations of ours or Bayesian optimisation without the margin {low}")
O = ["C0", "C20", "rule0", "T0", "X0"]; A = O + ["Cm0", "C2m0", "rulem0", "Tm0", "Xm0"]; a = lambda s, *m: np.array([min(t[s, x][0] for x in m) for t in T.values()]); un = lambda m: sum(1 - t["ns3_1", m][1] for t in T.values()); d = lambda s, m, *r: (a(s, m) - a(s, *r)).mean()
V = [un("ours40") <= 1, un("ours160") <= 1, d("network", "ours10", *A) <= 0, d("network", "ours40", *A) <= -2.5, d("network", "ours160", *A) <= -5, d("network", "ours10", "bo10") <= -4, d("network", "ours40", "bo40") <= -2, d("network", "ours160", "bo160") <= -.5, d("ns3_1", "ours40", *A) <= -1, d("ns3_1", "ours160", *A) <= -2, d("ns3_1", "ours40", "bo40") <= -1, d("cyc", "ours40", *O) <= -.5, d("cyc", "ours160", *O) <= -1, d("cyc", "ours160", "bo160") <= .5]
print("verdicts", " ".join(f"{i+1}:{'pass' if v else 'FAIL'}" for i, v in enumerate(V)), f"-> {sum(map(bool, V))} of {len(V)}")

"""Recompute of test 28 (fading): simulates every stored network design again (tour starts 1-7), a sample of the event-simulator rows (every 8th) again, and recomputes the 15 verdicts with its own code.   python twc/verify_heldout28.py [runs.csv]"""
import collections, csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw, network_f as nf, event_stations_f as es
f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "heldout28_runs.csv"); R = list(csv.DictReader(open(f))); T = collections.defaultdict(dict); des = {}; dn = de = 0.; nn = ne = bad = 0; nets = {}
for i, r in enumerate(R):
    k = (r["part"], r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])); m = r["method"] + r["runs"]; J = float(r["J"]); assert (r["sim"], m) not in T[k]; T[k][r["sim"], m] = (100 * np.log(J), int(r["served"]))
    if k not in nets: nets.clear(); nets[k] = nf.NetF(*k[1:])
    n = nets[k]
    if r["sim"] == "network": a, u, K = json.loads(r["design"]); des[k, m] = d = (np.array(a, np.int32), np.array(u), np.array(K, np.int32)); z = [n.run(d, q)[0] for q in range(1, 8)]; dn = max(dn, abs(sum(x[:, 0].sum() for x in z) / 7 / J - 1)); bad += int(not any(x[:, 12].any() for x in z)) != int(r["served"]); nn += 1
    elif i % 8 == 0: o = es.simulate(n, des[k, m], r["sim"]); de = max(de, abs(o[0].sum() / J - 1)); bad += int(o[3] == 0) != int(r["served"]); ne += 1
print(f"{len(T)} settings; {nn} network designs, largest relative difference {dn:.1e}; {ne} event-simulator rows, largest {de:.1e}; service flags that differ {bad}")
a = lambda s, m: np.array([t[s, m][0] for t in T.values() if (s, m) in t]); r = lambda s: np.minimum(np.minimum(a(s, "C0"), a(s, "C20")), a(s, "rule0")); w = np.array([k[6] for k in T]); o = a("network", "one40"); d = o - r("network")
V = [d.mean() <= -5, np.mean(d > 1) <= .15, d[w == 2e5].mean() <= -9, np.mean(a("network", "light10") - r("network")) <= -3] + [np.mean(o - a("network", m)) <= b for m, b in {"mid40": 1, "noP40": -4, "grey40": -2, "grey160": 1.5, "tpe160": -5, "smac160": -4}.items()]
for s, b in (("cluster_patrol", -5), ("cyc", -3.5)): x = a(s, "one40") - r(s); V += [x.mean() <= b, np.mean(x > 1) <= .25]
V.append(all(q[1] for t in T.values() for (s, m), q in t.items() if m == "one40")); print("verdicts", " ".join("pass" if v else "FAIL" for v in V), f"-> {sum(map(bool, V))} of {len(V)}")

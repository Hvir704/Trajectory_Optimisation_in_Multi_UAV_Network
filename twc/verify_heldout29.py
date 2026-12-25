"""Recompute of test 29: every network design again (draws 1-7), every 6th event-simulator row, every 8th ns-3 row, and the 23 verdicts with separate code.   python twc/verify_heldout29.py [runs.csv]"""
import collections, csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network_f as nf, event_stations_f as es, stations_ns3 as sn
R = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "heldout29_runs.csv")))); T = collections.defaultdict(dict); des = {}; big = collections.Counter(); cnt = collections.Counter(); bad = 0; nets = {}
for i, r in enumerate(R):
    k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])); m = r["method"] + r["runs"]; J = float(r["J"]); s = r["sim"]; t = T[r["part"], k]; assert (s, m) not in t; t[s, m] = (100 * np.log(J), int(r["served"])); d = json.loads(r["design"])
    if len(d) == 3: d = (np.array(d[0], np.int32), np.array(d[1]), np.array(d[2], np.int32))
    if s == "network": n = nets.setdefault(k, nf.NetF(*k)); des[k, m] = d; z = [n.run(d, q)[0] for q in range(1, 8)]
    elif s == "ns3_1" and i % 8 == 0: z = [sn.NetNS(*k, chan=1).run(d, q)[0] for q in (1, 2, 3)]
    elif s in ("cyc", "cluster_patrol") and i % 6 == 0: o = es.simulate(nets[k], des[k, m], s); z = None; v, ok = o[0].sum(), o[3] == 0
    else: continue
    if z: v = np.mean([x[:, 0].sum() for x in z]); ok = not any(x[:, 12].any() for x in z)
    c = s if s in ("network", "ns3_1") else "event"; cnt[c] += 1; big[c] = max(big[c], abs(v / J - 1)); bad += int(ok) != int(r["served"])
print(f"{len(T)} settings;", ", ".join(f"{c}: {cnt[c]} rows again, largest relative difference {big[c]:.1e}" for c in cnt), f"; service flags that differ {bad}")
O = ["C0", "C20", "rule0"]; N = O + ["T0", "X0"]; V = []
def val(s, pt, m): return np.array([min(t[s, x][0] for x in (O if m == "O" else N if m == "N" else [m])) for (p, _), t in T.items() if p in pt])
for s, pt, a, b, bar in [("network", "abc", *z) for z in (("N", "O", -4), ("ours4", "N", 5), ("ours10", "N", -1), ("ours40", "N", -2), ("ours160", "N", -3), ("ours10", "sg10", -2), ("ours40", "sg40", -1), ("ours160", "sg160", .5))] + [("network", "a", "ours40", "bt40", -2), ("network", "a", "ours80", "bt80", -2), ("ns3_1", "ac", "N", "O", -3), ("ns3_1", "ac", "ours40", "O", -5), ("ns3_1", "ac", "ours40", "N", 0),
    ("cluster_patrol", "ac", "ours40", "N", -2), ("cyc", "ac", "N", "O", -2), ("cyc", "ac", "ours40", "O", -3), ("cyc", "ac", "ours40", "N", 0), ("ns3_1", "n", "ours40", "O", -8), ("ns3_1", "n", "ours40", "N", 1), ("ns3_1", "n", "ours10", "sg10", 0)]: V.append(np.mean(val(s, pt, a) - val(s, pt, b)) <= bar)
x = val("network", "abc", "ours40") - val("network", "abc", "N"); V += [np.mean(x > 1) <= .2, np.mean(val("network", "abc", "N") >= val("network", "abc", "O")) <= .2, all(t["network", "ours40"][1] for (p, _), t in T.items() if p in "abc")]
print("verdicts", " ".join(f"{i+1}:{'pass' if v else 'FAIL'}" for i, v in enumerate(V)), f"-> {sum(map(bool, V))} of {len(V)}")

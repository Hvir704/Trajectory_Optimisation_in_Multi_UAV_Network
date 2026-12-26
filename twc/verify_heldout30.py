"""Recompute of test 30: every network design again, every 5th ns-3 row, every 5th event-simulator row, and the 8 verdicts with separate code.   python twc/verify_heldout30.py"""
import collections, csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network_f as nf, event_stations_f as es, stations_ns3 as sn
T = collections.defaultdict(dict); big = collections.Counter(); cnt = collections.Counter(); bad = 0; nets = {}
for i, r in enumerate(csv.DictReader(open(os.path.join(HERE, "heldout30_runs.csv")))):
    k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"])); m = r["method"] + r["runs"]; J = float(r["J"]); s = r["sim"]; assert (s, m) not in T[k]; T[k][s, m] = (100 * np.log(J), int(r["served"])); d = json.loads(r["design"]); d = (np.array(d[0], np.int32), np.array(d[1]), np.array(d[2], np.int32)); n = nets.setdefault(k, nf.NetF(*k)); c = s if s in ("network", "ns3_1") else "event"
    if c != "network" and (i // 4) % 5: continue
    if c == "event": o = es.simulate(n, d, s); v, ok = o[0].sum(), o[3] == 0
    else: z = [n.run(d, q)[0] for q in range(1, 8)] if c == "network" else [sn.NetNS(*k, chan=1).run(d, q)[0] for q in (1, 2, 3)]; v, ok = np.mean([x[:, 0].sum() for x in z]), not any(x[:, 12].any() for x in z)
    cnt[c] += 1; big[c] = max(big[c], abs(v / J - 1)); bad += int(ok) != int(r["served"])
print(f"{len(T)} settings;", ", ".join(f"{c}: {cnt[c]} rows again, largest relative difference {big[c]:.1e}" for c in cnt), f"; service flags that differ {bad}")
O = ["C0", "C20", "rule0"]; N = O + ["T0", "X0"]; a = lambda s, *m: np.array([min(t[s, x][0] for x in m) for t in T.values()]); u = lambda s: a(s, "margin40") - a(s, *N)
V = [sum(1 - t["ns3_1", "margin40"][1] for t in T.values()) <= 1, u("ns3_1").mean() <= -1, (a("ns3_1", "margin40") - a("ns3_1", *O)).mean() <= -6, u("cyc").mean() <= 0, u("cluster_patrol").mean() <= -1, u("network").mean() <= -1.5, (a("network", "margin40") - a("network", "plain40")).mean() <= 2.5, np.mean(u("ns3_1") > 1) <= .35]
print("verdicts", " ".join(f"{i+1}:{'pass' if v else 'FAIL'}" for i, v in enumerate(V)), f"-> {sum(map(bool, V))} of {len(V)}")

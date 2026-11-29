"""Probe 7 analysis: optimal fleet size under age at collection (TVT) vs age at the ground station.
Usage: python twc/analyse_probe7.py twc/probe7_runs.csv"""
import csv, sys
from collections import defaultdict
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
cur = defaultdict(dict)        # (inst, cfg) -> {K: J}
for r in rows:
    inst = (r["layout"], r["M"], r["Emax"], r["seed"], r["C1"])
    cfg = r["mode"] if r["mode"] != "relay" else f"relay W{float(r['Wb']) / 1e3:.0f}k S{float(r['snr1km_db']):.0f}dB {r['env']}"
    cur[(inst, cfg)][int(r["K"])] = float(r["J_del"])
insts = sorted({k[0] for k in cur}); cfgs = sorted({k[1] for k in cur}, key=lambda c: (c != "collect", c != "carry", c))
am = lambda c: min(c, key=lambda k: (c[k], k))
print(f"{len(rows)} rows, {len(insts)} instances")
for cfg in cfgs:
    if cfg == "collect": continue
    dk, jr, cost, edge, per = [], [], [], 0, defaultdict(list)
    for i in insts:
        c0, c = cur[(i, "collect")], cur.get((i, cfg))
        if not c: continue
        k0, k1 = am(c0), am(c)
        if k1 == max(c) and k1 > 2: edge += 1
        dk.append(k1 - k0); jr.append(c[k1] / c0[k0]); cost.append(c[k0] / c[k1] - 1)
        per[i[0] + i[1]].append(k1 - k0)
    dk = np.array(dk); cost = np.array(cost)
    print(f"\n{cfg}: n {len(dk)}; J*_del / J*_collect median {np.median(jr):.3f} ({min(jr):.3f}-{max(jr):.3f}); "
          f"K* moved {np.mean(dk != 0) * 100:.0f}% (|dK|>1 {np.mean(np.abs(dk) > 1) * 100:.0f}%, median {np.median(dk):+.0f}, "
          f"range {dk.min():+d}..{dk.max():+d}); cost of the collection-age K*: mean {cost.mean() * 100:+.1f}%, "
          f"max {cost.max() * 100:+.1f}%, >5% in {np.mean(cost > 0.05) * 100:.0f}%; top edge {edge}")
    print("    dK per cell: " + "  ".join(f"{c} {list(map(int, v))}" for c, v in sorted(per.items())))

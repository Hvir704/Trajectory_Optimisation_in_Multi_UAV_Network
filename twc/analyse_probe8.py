"""Analysis of probe 8 (backhaul shadowing, post hoc on probe-7 traces). Output analyse_probe8.txt."""
import csv
from collections import defaultdict
import numpy as np
cu = defaultdict(dict); col = {}
for r in csv.DictReader(open("twc/probe8_shadow.csv")):
    inst = (r["layout"], r["M"], r["seed"]); K = int(r["K"])
    if r["sigma_db"] == "collect": col[inst + (K,)] = float(r["J_del"]); continue
    cu[inst + (r["Wb"], r["snr1km_db"], r["env"], float(r["sigma_db"]))][K] = float(r["J_del"])
for cfg in sorted({k[3:6] for k in cu}):
    print(f"W_b {float(cfg[0]) / 1e3:.0f} kHz, {cfg[1]} dB at 1 km, {cfg[2]}:")
    for sig in (4.0, 8.0):
        rat, mv, cost, pen = [], [], [], []
        for k in cu:
            if k[3:6] != cfg or k[6] != 0.0: continue
            a = cu[k]; b = cu[k[:6] + (sig,)]; ka = min(a, key=a.get); kb = min(b, key=b.get)
            rat.append(b[kb] / a[ka]); mv.append(kb != ka); cost.append(b[ka] / b[kb] - 1)
            c = col[k[:3] + (ka,)]; pen.append((b[ka] - c) / max(a[ka] - c, 1e-9))
        print(f"  sigma {sig:.0f} dB ({len(rat)} instances): J*/J*_0 median {np.median(rat):.3f} ({min(rat):.3f}-{max(rat):.3f}); "
              f"K* moved {np.mean(mv) * 100:.0f}%; cost of the unshadowed K* mean {np.mean(cost) * 100:+.2f}% (max {max(cost) * 100:+.1f}%); "
              f"relay penalty ratio median {np.median(pen):.2f} ({np.percentile(pen, 10):.2f}-{np.percentile(pen, 90):.2f})")

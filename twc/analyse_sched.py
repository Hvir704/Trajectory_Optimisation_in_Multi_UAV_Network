"""Backhaul scheduler comparison on probe-7 traces (C4, C1 = 2 Mb/s, seeds 1-3): delivered J at each policy's own
optimum vs equal share, optimum shift, and the relay penalty (J_del - J_collect) ratio."""
import csv, sys
from collections import defaultdict
import numpy as np
coll = {}
for r in csv.DictReader(open("twc/probe7_runs.csv")):
    if r["mode"] == "collect": coll[(r["layout"], r["M"], r["seed"], int(r["K"]))] = float(r["J_del"])
cu = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1])):
    cu[(r["layout"], r["M"], r["seed"], r["Wb"], r["snr1km_db"], r["env"], r["policy"])][int(r["K"])] = float(r["J_del"])
for cfg in sorted({k[3:6] for k in cu}):
    out = defaultdict(list)
    for k in cu:
        if k[3:6] != cfg or k[6] != "equal": continue
        e = cu[k]; ke = min(e, key=e.get)
        for pol in ("maxage", "bestrate"):
            o = cu[k[:6] + (pol,)]; ko = min(o, key=o.get)
            c = coll[k[:3] + (ke,)]
            out[pol].append((o[ko] / e[ke], ko - ke, (o[ke] - c) / max(e[ke] - c, 1e-9)))
    print(f"W_b {float(cfg[0]) / 1e3:.0f} kHz, {cfg[1]} dB at 1 km, {cfg[2]}: " + " | ".join(
        f"{p}: J*/J*_equal median {np.median([x[0] for x in v]):.3f} ({min(x[0] for x in v):.3f}-{max(x[0] for x in v):.3f}), "
        f"K* moved {np.mean([x[1] != 0 for x in v]) * 100:.0f}%, relay penalty ratio median {np.median([x[2] for x in v]):.2f}"
        for p, v in out.items()))

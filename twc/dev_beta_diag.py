"""Development: ratio J_collect_hat / J_collect_sim at each beta (at the simulated collection optimum K of that beta),
per planner and layout, tests 3-4. A ratio that drifts with beta biases beta_hat."""
import csv, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4
rat = defaultdict(lambda: defaultdict(list))
for test, mod in ((3, h3), (4, h4)):
    sim, col = mod.load_runs()
    Jc = {}
    for r in csv.DictReader(open(mod.SURF)):
        pl = r.get("planner", "cyc")
        Jc[(pl, r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["beta"]), int(r["K"]))] = float(r["J_collect_hat"])
    for key, c in col.items():
        if test == 3: pl, lay, M, s, Wt = ("cyc",) + key
        else: pl, lay, M, s, Wt = key
        for b in h3.BETAS:
            ks = [k for bb, k in c if bb == b]
            if not ks: continue
            k = min(ks, key=lambda k: c[(b, k)])
            h = Jc.get((pl, lay, M, s, Wt, b, k))
            if h: rat[(pl, lay, Wt)][b].append(h / c[(b, k)])
print("J_collect_hat / J_collect_sim (median) by beta")
for k in sorted(rat):
    print(f"  {k[0]:14s} {k[1]:5s} Wt {k[2] / 1e3:5.0f}k: " + "  ".join(f"{b}:{np.median(v):.2f}" for b, v in sorted(rat[k].items())))

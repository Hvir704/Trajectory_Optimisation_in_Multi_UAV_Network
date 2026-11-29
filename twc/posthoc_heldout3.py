"""Post hoc on test 3 (NOT a registered verdict): beta from the surrogate, K by simulated collection age at that beta
(what a TVT-law / local-check sizing would do once the split is set). Uses heldout3_delivery.load_runs."""
import csv, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import heldout3_delivery as h
sim, col = h.load_runs()
pred = {(r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"])): (float(r["beta_hat"]), int(r["K_hat"]))
        for r in csv.DictReader(open(h.PRED))}
reg = []; per = {}
for key, cu in sim.items():
    b = pred[key][0]; c = col[key[:4]]
    k = min((k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    reg.append(cu[(b, k)] / min(cu.values()) - 1); per.setdefault(key[0] + str(key[1]), []).append(reg[-1])
reg = np.array(reg)
print(f"post hoc, beta_hat + K by simulated collection age: mean {reg.mean() * 100:+.1f}% median {np.median(reg) * 100:+.1f}% "
      f"p90 {np.percentile(reg, 90) * 100:+.1f}% max {reg.max() * 100:+.1f}% (n {len(reg)})")
print("  per cell mean: " + "  ".join(f"{c} {np.mean(v) * 100:+.1f}%" for c, v in sorted(per.items())))

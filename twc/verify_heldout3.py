"""Independent recompute of TWC held-out test 3 verdicts P1-P5 from the raw run CSV and the predictions CSV.
Written separately from heldout3_delivery.score (no import from it); uses only csv and math.
Usage: python twc/verify_heldout3.py twc/heldout3_delivery_runs.csv twc/heldout3_delivery_predictions.csv"""
import csv, math, sys

GA = 1e9
BETAS = (0.1, 0.2, 0.35, 0.5, 0.7, 0.9)
runs, preds = sys.argv[1], sys.argv[2]
rel = {}; col = {}
for r in csv.DictReader(open(runs)):
    C1 = float(r["C1"]); K = int(r["K"]); inst = (r["layout"], int(r["M"]), int(r["seed"]))
    for Wt in (2e5, 1e6):
        for b in BETAS:
            if abs(b * Wt * math.log2(1 + GA / (b * Wt)) - C1) > 1e-6 * C1: continue
            if r["mode"] == "collect":
                col.setdefault(inst + (Wt,), {})[(b, K)] = float(r["J_del"])
            elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                gb = float(r["snr1km_db"]); gb = round(10 ** (gb / 10) * float(r["Wb"]) / 1e7) * 1e7
                rel.setdefault(inst + (Wt, gb), {})[(b, K)] = float(r["J_del"])
P = {}
for r in csv.DictReader(open(preds)):
    P[(r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))] = (float(r["beta_hat"]), int(r["K_hat"]))
tvt = []; inter = []; sur = []; sep = []; skipped = 0
for key, cu in rel.items():
    if len({b for b, _ in cu}) != 6 or key not in P or P[key] not in cu: skipped += 1; continue
    best = min(cu.values()); bstar = min(cu, key=lambda q: (cu[q], q))[0]
    c = col[key[:4]]
    k9 = min(sorted(k for b, k in c if b == 0.9), key=lambda k: c[(0.9, k)])
    ks = min(sorted(k for b, k in c if b == bstar), key=lambda k: c[(bstar, k)])
    tvt.append(cu[(0.9, k9)] / best - 1); sep.append(cu[(bstar, ks)] / best - 1)
    sur.append(cu[P[key]] / best - 1); inter.append(0.1 < bstar < 0.9)
m = lambda x: sum(x) / len(x)
print(f"n {len(tvt)} (skipped {skipped})")
print(f"P1 TVT-style mean {m(tvt) * 100:.2f}%  -> {'PASS' if m(tvt) >= 0.10 else 'FAIL'}")
print(f"P2 interior {m(inter) * 100:.1f}%  -> {'PASS' if m(inter) >= 0.75 else 'FAIL'}")
print(f"P3 surrogate mean {m(sur) * 100:.2f}%  -> {'PASS' if m(sur) <= 0.08 else 'FAIL'}")
print(f"P4 {m(sur) * 100:.2f}% <= 0.5 x {m(tvt) * 100:.2f}%  -> {'PASS' if m(sur) <= 0.5 * m(tvt) else 'FAIL'}")
print(f"P5 separability mean {m(sep) * 100:.2f}%  -> {'PASS' if m(sep) <= 0.02 else 'FAIL'}")

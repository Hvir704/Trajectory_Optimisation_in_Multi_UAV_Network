"""Independent recompute of TWC held-out test 4 verdicts Q1-Q5 (csv + math only; no import from heldout*_delivery).
Usage: python twc/verify_heldout4.py twc/heldout4_delivery_runs.csv twc/heldout4_delivery_predictions.csv"""
import csv, math, sys
GA = 1e9; B = (0.1, 0.2, 0.35, 0.5, 0.7, 0.9)
rel, col = {}, {}
rows = 0; seeds = set(); planners = set()
for r in csv.DictReader(open(sys.argv[1])):
    rows += 1; seeds.add(r["seed"]); planners.add(r["planner"])
    C1 = float(r["C1"]); K = int(r["K"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"]))
    for Wt in (2e5, 1e6):
        for b in B:
            if abs(b * Wt * math.log2(1 + GA / (b * Wt)) - C1) > 1e-6 * C1: continue
            if r["mode"] == "collect": col.setdefault(inst + (Wt,), {})[(b, K)] = float(r["J_del"])
            elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                gb = round(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]) / 1e7) * 1e7
                rel.setdefault(inst + (Wt, gb), {})[(b, K)] = float(r["J_del"])
P = {(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"])):
     (float(r["beta_hat"]), int(r["K_hat"])) for r in csv.DictReader(open(sys.argv[2]))}
print(f"rows {rows}, seeds {sorted(seeds)}, planners {sorted(planners)}")
argk = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
for pl in sorted(planners):
    v = {"tvt": [], "int": [], "d2": [], "d3": [], "sep": []}; skip = 0
    for key, cu in rel.items():
        if key[0] != pl: continue
        if len({b for b, _ in cu}) != 6 or key not in P or P[key] not in cu: skip += 1; continue
        best = min(cu.values()); bs = min(cu, key=lambda q: (cu[q], q))[0]; c = col[key[:5]]; bh = P[key][0]
        v["tvt"].append(cu[(0.9, argk(c, 0.9))] / best - 1); v["int"].append(0.1 < bs < 0.9)
        v["d2"].append(cu[(bh, argk(c, bh))] / best - 1); v["d3"].append(cu[P[key]] / best - 1)
        v["sep"].append(cu[(bs, argk(c, bs))] / best - 1)
    m = {k: sum(x) / len(x) for k, x in v.items()}
    print(f"{pl}: n {len(v['tvt'])} (skipped {skip}) | Q1 {m['tvt'] * 100:.2f}% {'PASS' if m['tvt'] >= .10 else 'FAIL'} | "
          f"Q2 {m['int'] * 100:.1f}% {'PASS' if m['int'] >= .75 else 'FAIL'} | Q3 {m['d2'] * 100:.2f}% {'PASS' if m['d2'] <= .04 else 'FAIL'} | "
          f"Q4 {m['d3'] * 100:.2f}% {'PASS' if m['d3'] <= .08 else 'FAIL'} | Q5 {m['sep'] * 100:.2f}% {'PASS' if m['sep'] <= .02 else 'FAIL'}")

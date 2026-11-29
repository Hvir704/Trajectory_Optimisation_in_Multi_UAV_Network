"""Probe 7c: score the ex-ante delivery surrogate against the simulated delivered-age surfaces (probe 7b).
Usage: python twc/score_delivery.py twc/probe7b_runs.csv SUR.csv WT"""
import csv, math, sys
from collections import defaultdict
import numpy as np

GA = 1e9
runs, sur, Wt = sys.argv[1], sys.argv[2], float(sys.argv[3])
sim = defaultdict(dict); simc = defaultdict(dict)
for r in csv.DictReader(open(runs)):
    if r["mode"] not in ("relay", "collect"): continue
    C1 = float(r["C1"]); Wa = None
    # beta from C1 (C1 = beta Wt log2(1 + GA/(beta Wt)))
    for b in (0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
        if abs(b * Wt * math.log2(1 + GA / (b * Wt)) - C1) / C1 < 1e-3: Wa = b
    if Wa is None: continue
    inst = (r["layout"], r["M"], r["seed"]); K = int(r["K"])
    if r["mode"] == "collect": simc[inst][(Wa, K)] = float(r["J_del"]); continue
    if abs(float(r["Wb"]) - (1 - Wa) * Wt) > 1: continue          # backhaul must belong to this total band
    gb = round(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]), -5)
    sim[(inst, gb)][(Wa, K)] = float(r["J_del"])
hat = defaultdict(dict)
for r in csv.DictReader(open(sur)):
    if abs(float(r["Wt"]) - Wt) > 1: continue
    inst = (r["layout"], r["M"], r["seed"]); gb = float(r["gb"])
    hat[(inst, gb)][(float(r["beta"]), int(r["K"]))] = float(r["J_hat"])
for gb in sorted({k[1] for k in sim}):
    regs, regc, bh, bs, rows = [], [], [], [], []
    for (inst, g), cu in sorted(sim.items()):
        if g != gb or len({b for b, _ in cu}) < 6: continue
        h = {q: v for q, v in hat.get((inst, gb), {}).items() if q in cu}
        if not h: continue
        qs = min(cu, key=cu.get); qh = min(h, key=h.get)
        cc = simc[inst]; qc = min(cc, key=cc.get)                 # collection-age design
        regs.append(cu[qh] / cu[qs] - 1); regc.append(cu[qc] / cu[qs] - 1); bh.append(qh[0]); bs.append(qs[0])
        rows.append(f"      {inst}: sim (beta {qs[0]}, K {qs[1]}) | surrogate (beta {qh[0]}, K {qh[1]}) regret "
                    f"{regs[-1] * 100:+.1f}% | collection design (beta {qc[0]}, K {qc[1]}) {regc[-1] * 100:+.1f}%")
    if not regs: continue
    regs = np.array(regs); regc = np.array(regc)
    print(f"== Wt {Wt / 1e3:.0f} kHz, gb {gb:.0e}: n {len(regs)}; surrogate design regret mean {regs.mean() * 100:+.1f}% "
          f"median {np.median(regs) * 100:+.1f}% max {regs.max() * 100:+.1f}%; collection-age design mean "
          f"{regc.mean() * 100:+.1f}% max {regc.max() * 100:+.1f}%; beta_hat = beta* in {np.mean(np.array(bh) == np.array(bs)) * 100:.0f}%")
    print("\n".join(rows))

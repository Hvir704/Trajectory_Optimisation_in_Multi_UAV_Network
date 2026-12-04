"""Seen-data diagnosis (test 11 runs; development only): which modelled term biases the split toward access at strong
backhaul -- the collection-age scaling J_c ~ J0 f(0.9)/f(beta) or the corrected delay penalty (delay_rbm2)?
At the reference fleet K0 the split is chosen four ways: model J_c + model R (= rule v4's split step), simulated J_c +
model R, model J_c + simulated R, simulated J_c + simulated R (oracle at K0). Each choice is scored by the simulated
optimum over K at that split (split error only), and by beta - beta*. Also reports the anchor's error as a function
of beta: median of model/sim collection age at K0.
Usage: python twc/diag_anchor.py RUNS.csv STEP [CURVES.csv]   (optional per-config curves at K0)"""
import csv, math, os, sys, statistics as st
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm2 import relay_term_rbm2
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WT = [2e5, 1e6]; GAS = [1e8, 1e9]; GB = [1e4, 1e6, 1e8, 1e10]
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
col = defaultdict(dict); dl = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    if r["mode"] not in ("collect", "relay"): continue
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"])
    for ga in GAS:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2: dl[inst + (ga, Wt, gb)][(b, K)] = float(r["J_del"])
STEP = int(sys.argv[2]); fc = {}
res = defaultdict(list); anc = defaultdict(list); curves = []
for i, (k, cu) in enumerate(sorted(dl.items())):
    if i % STEP: continue
    pl, lay, M, s, ga, Wt, gb = k; c = col[k[:6]]
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]
    K0 = min((K for b, K in c if b == 0.9), key=lambda K: (c[(0.9, K)], K)); J0 = c[(0.9, K0)]
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    Jm = {b: J0 * f(0.9) / f(b) for b in B}; Js = {b: c[(b, K0)] for b in B}
    Rm = {b: relay_term_rbm2(p, F, K0, c1(Wt, b, ga), 1.0, Jm[b], (1 - b) * Wt, gb, "fs", "split", True, True) for b in B}
    Rs = {b: cu[(b, K0)] - c[(b, K0)] for b in B}
    best = min(cu.values()); bstar = min(cu, key=cu.get)[0]
    split_reg = lambda b: min(v for (bb, K), v in cu.items() if bb == b) / best - 1
    side = "strong" if gb >= 1e8 else "weak"
    for b in B: curves.append([pl, lay, M, s, ga, Wt, gb, K0, b, Jm[b], Js[b], Rm[b], Rs[b], cu[(b, K0)], min(v for (bb, K), v in cu.items() if bb == b), best])
    for name, Jc, R in (("mJ+mR", Jm, Rm), ("sJ+mR", Js, Rm), ("mJ+sR", Jm, Rs), ("sJ+sR", Js, Rs)):
        b = min(B, key=lambda b: Jc[b] + R[b])
        res[(side, name)].append((split_reg(b), b - bstar, lay))
    for b in B: anc[(side, b)].append(Jm[b] / Js[b]); anc[("Rratio", side, b)].append(Rm[b] / max(Rs[b], 1e-9) if Rs[b] > 0.01 * cu[(b, K0)] else float("nan"))
for side in ("weak", "strong"):
    print(f"== {side} backhaul ({len(res[(side, 'mJ+mR')])} configs, every {STEP}th): split choice at K0, split-only regret (beta - beta*)")
    for name in ("mJ+mR", "sJ+mR", "mJ+sR", "sJ+sR"):
        v = res[(side, name)]
        by = {lay: st.mean(x[0] for x in v if x[2] == lay) * 100 for lay in ("core", "paper", "ring")}
        print(f"  {name}: {st.mean(x[0] for x in v) * 100:+.2f}% ({st.mean(x[1] for x in v):+.3f}) | core {by['core']:+.2f} paper {by['paper']:+.2f} ring {by['ring']:+.2f}")
    print("  anchor model/sim J_c at K0 by beta (median): " + " ".join(f"{b}:{st.median(anc[(side, b)]):.3f}" for b in B))
    print("  penalty model/sim at K0 by beta (median, penalty > 1%): " + " ".join(
        f"{b}:{np.nanmedian(anc[('Rratio', side, b)]):.2f}" for b in B))
if len(sys.argv) > 3:
    with open(sys.argv[3], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "seed", "ga", "Wt", "gb", "K0", "beta", "Jc_model", "Jc_sim", "R_model", "R_sim", "J_sim_K0", "J_sim_bestK", "J_best"]); w.writerows(curves)

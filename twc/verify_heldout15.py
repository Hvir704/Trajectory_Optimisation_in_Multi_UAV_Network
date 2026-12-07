"""Independent recompute of TWC held-out test 15 (rule v6 vs v5 and v2; Chicago; free-space and urban backhaul; 10-point grid) from the raw runs
CSV: own loader (g_b recovered by matching the link SNR) and scorer (not heldout13_delivery's); the basic rule (v2)
re-implemented from its formula with delay_rbm.relay_term_rbm, rules v4 / v5 re-implemented from the protocol text with
delay_rbm3.relay_term_rbm3 (ncond False / True; ncond False == delay_rbm2, checked) -- not split_rule_v2/v4/v5.py.
Rule v6 re-implemented from the protocol text (argmin over (beta, K) of collection age + the v5 penalty), not split_rule_v6.py.
Integrity checks. Usage: python twc/verify_heldout15.py RUNS.csv [planner]"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm import relay_term_rbm
from delay_rbm3 import relay_term_rbm3
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):   # exact memo, speed only
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; WT = [2e5, 1e6]; GA = [1e7, 1e8, 1e9]; GB = [1e6, 1e7, 1e8, 1e10]
SEEDS = {231, 232, 233, 234, 235}
import json
L = float(json.load(open(os.path.join(os.path.dirname(HERE), 'layouts', 'chicago_aot.json')))['L'])
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
key = lambda r: (r["planner"], r["layout"], r["M"], r["Emax"], r["K"], r["seed"], r["C1"], r["mode"], r["Wb"], r["snr1km_db"], r["env"])
cnt = defaultdict(int)
for r in rows: cnt[key(r)] += 1
print("rows", len(rows), "| seeds", sorted({int(r["seed"]) for r in rows}), "registered only:", {int(r["seed"]) for r in rows} == SEEDS,
      "| non-finite", sum(not math.isfinite(float(r["J_del"])) for r in rows), "| repeated keys", sum(v > 1 for v in cnt.values()),
      "| simulations", sum(r["mode"] == "collect" for r in rows), "| access rates", len({r["C1"] for r in rows}))
col = defaultdict(dict); dl = defaultdict(dict)
for r in rows:
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])); K = int(r["K"])
    for ga in GA:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2:
                            dl[inst + (ga, Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
fc = {}


def fcurve(p, F, Wt, ga, K0):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    return f


def rule2(p, F, Wt, ga, gb, env, K0, J0):
    f = fcurve(p, F, Wt, ga, K0)
    v = {b: J0 * f(0.9) / f(b) + relay_term_rbm(p, F, K0, c1(Wt, b, ga), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, env) for b in B}
    return min(v, key=v.get)


def rule45(nc, p, F, Wt, ga, gb, env, K0, J0, c, cu):
    f = fcurve(p, F, Wt, ga, K0)
    pen = lambda K, b, J: relay_term_rbm3(p, F, K, c1(Wt, b, ga), J, (1 - b) * Wt, gb, env, ncond=nc)
    v = {b: J0 * f(0.9) / f(b) + pen(K0, b, J0 * f(0.9) / f(b)) for b in B}
    bA = min(v, key=v.get)
    tot = {K: c[(bA, K)] + pen(K, bA, c[(bA, K)]) for K in sorted(K for bb, K in c if bb == bA and (bA, K) in cu)}
    return bA, min(tot, key=tot.get)


for pl in ([sys.argv[2]] if len(sys.argv) > 2 else ["cyc", "cluster_patrol"]):
    R = []; ex = 0
    for k, cu in sorted(dl.items()):
        if k[0] != pl: continue
        _, lay, M, E, s, ga, Wt, gb, env = k; c = col[k[:7]]
        if {b for b, _ in cu} != set(B): ex += 1; continue
        best = min(cu.values())
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        if (E, s) not in fc: fc[(E, s)] = field(lay, M, E, L, s)
        p, F = fc[(E, s)]; K0 = kc(0.9); J0 = c[(0.9, K0)]
        b5, k5 = rule45(True, p, F, Wt, ga, gb, env, K0, J0, c, cu)
        t6 = {(b, K): c[(b, K)] + relay_term_rbm3(p, F, K, c1(Wt, b, ga), c[(b, K)], (1 - b) * Wt, gb, env, ncond=True) for (b, K) in c if (b, K) in cu}
        b4, k4 = min(sorted(t6), key=t6.get)   # column 3 now holds rule v6
        b2 = rule2(p, F, Wt, ga, gb, env, K0, J0)
        fx = [cu[(b, kc(b))] / best - 1 for b in B]
        R.append([gb, env == "urban", cu[(b5, k5)] / best - 1, cu[(b4, k4)] / best - 1, cu[(b2, kc(b2))] / best - 1, cu[(0.9, K0)] / best - 1] + fx)
    R = np.array(R, dtype=float); u = R[:, 1] == 1; fxm = R[:, 6:].mean(axis=0); jb = int(np.argmin(fxm))
    w7 = R[:, 0] <= 1e7
    print(f"{pl}: n {len(R)} excluded {ex} | V1 v6 {R[:, 3].mean() * 100:+.2f}% | V2 v5-v6 {(R[:, 2] - R[:, 3]).mean() * 100:+.2f} pts | "
          f"V3 urban {(R[u, 2] - R[u, 3]).mean() * 100:+.2f} pts | V4 g_b<=1e7 {(R[w7, 2] - R[w7, 3]).mean() * 100:+.2f} pts | "
          f"V5 max v6 {R[:, 3].max() * 100:+.1f}% vs v5 {R[:, 2].max() * 100:+.1f}% | V6 TVT {R[:, 5].mean() * 100:+.1f}% | "
          f"v5 {R[:, 2].mean() * 100:+.2f}% v2 {R[:, 4].mean() * 100:+.2f}% (max {R[:, 4].max() * 100:.1f}) best fixed {B[jb]} {fxm[jb] * 100:+.2f}%")
    for urb in (0, 1):
        for g in GB:
            m = (R[:, 0] == g) & (R[:, 1] == urb)
            print(f"   {'urban' if urb else 'fs'} g_b {g:.0e} ({m.sum()}): v5 {R[m, 2].mean() * 100:+.2f}% v6 {R[m, 3].mean() * 100:+.2f}% "
                  f"v2 {R[m, 4].mean() * 100:+.2f}% TVT {R[m, 5].mean() * 100:+.1f}%")
    print(f"   share with regret <= 1% / <= 5%: v6 {(R[:, 3] <= 0.01).mean() * 100:.0f}% / {(R[:, 3] <= 0.05).mean() * 100:.0f}%, "
          f"v5 {(R[:, 2] <= 0.01).mean() * 100:.0f}% / {(R[:, 2] <= 0.05).mean() * 100:.0f}%; v6 better than v5 in "
          f"{np.mean(R[:, 3] < R[:, 2] - 1e-12) * 100:.0f}%, worse in {np.mean(R[:, 3] > R[:, 2] + 1e-12) * 100:.0f}%")

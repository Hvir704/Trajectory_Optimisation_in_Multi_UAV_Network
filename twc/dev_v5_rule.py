"""Development on seen data: rule v4 (corrected delay model, delay_rbm3 with ncond=False == delay_rbm2 split/dwell/tour)
against rule v5 (the same rule with ncond=True: each territory's rate shared with the other territories transmitting
at that moment). Both steps as split_rule_v4: anchored split at K0, then K by simulated collection age + modelled
penalty at the chosen split. Usage: python twc/dev_v5_rule.py RUNS.csv TEST STEP   (TEST in 9, 10, 11)"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm3 import relay_term_rbm3
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
TEST = int(sys.argv[2]); STEP = int(sys.argv[3])
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] if TEST == 11 else [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
GAS = [1e9] if TEST == 9 else [1e8, 1e9]; WT = [2e5, 1e6]
GB = [1e4, 1e5, 1e6, 1e7] if TEST == 9 else [1e4, 1e6, 1e8, 1e10]
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
col = defaultdict(dict); dl = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    if r["mode"] not in ("collect", "relay") or (r.get("env") or "fs") != "fs": continue
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"])
    for ga in GAS:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2: dl[inst + (ga, Wt, gb)][(b, K)] = float(r["J_del"])
fc = {}; R = defaultdict(list)


def rule(p, F, Wt, ga, gb, K0, J0, c, cu, nc):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    pen = lambda K, b, J: relay_term_rbm3(p, F, K, c1(Wt, b, ga), J, (1 - b) * Wt, gb, "fs", ncond=nc)
    v = {b: J0 * f(0.9) / f(b) + pen(K0, b, J0 * f(0.9) / f(b)) for b in B}
    bA = min(v, key=v.get)
    tot = {K: c[(bA, K)] + pen(K, bA, c[(bA, K)]) for K in sorted(K for bb, K in c if bb == bA and (bA, K) in cu)}
    return bA, min(tot, key=tot.get)


for i, (k, cu) in enumerate(sorted(dl.items())):
    if (i // len(GB)) % STEP: continue                       # keep every g_b of the sampled (instance, g_a, W_t)
    pl, lay, M, s, ga, Wt, gb = k; c = col[k[:6]]
    if {b for b, _ in cu} != set(B): continue
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]; best = min(cu.values())
    K0 = min((K for b, K in c if b == 0.9), key=lambda K: (c[(0.9, K)], K)); J0 = c[(0.9, K0)]
    out = [gb, lay]
    for nc in (False, True):
        b, K = rule(p, F, Wt, ga, gb, K0, J0, c, cu, nc); out += [cu[(b, K)] / best - 1, b]
    R[pl].append(out)
print(f"test {TEST}, every {STEP}th (instance, g_a, W_t) with all its g_b; regret against the simulated grid optimum")
for pl, rows in R.items():
    a = np.array([[x[0], x[2], x[4]] for x in rows])
    print(f"{pl}: n {len(a)} | v4 {a[:, 1].mean() * 100:+.2f}% (max {a[:, 1].max() * 100:.1f}) | v5 {a[:, 2].mean() * 100:+.2f}% (max {a[:, 2].max() * 100:.1f})")
    for g in sorted(set(a[:, 0])):
        m = a[:, 0] == g
        print(f"   g_b {g:.0e} ({m.sum()}): v4 {a[m, 1].mean() * 100:+.2f}% v5 {a[m, 2].mean() * 100:+.2f}%")
    for lay in ("core", "paper", "ring"):
        m = np.array([x[1] == lay for x in rows])
        print(f"   {lay} ({m.sum()}): v4 {a[m, 1].mean() * 100:+.2f}% v5 {a[m, 2].mean() * 100:+.2f}%")

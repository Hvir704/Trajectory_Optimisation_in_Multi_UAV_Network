"""Development on seen data (tests 11-13): rule v5 (Algorithm 1: anchored collection-age model J0 f(0.9)/f(beta) at K0
in the split step) against rule v6, whose split step uses the collection age itself at every split: for each beta,
K_c(beta) = collection-age optimum at beta and
    beta_A = argmin_beta  J_c(beta, K_c(beta)) + R_hat(beta, K_c(beta)),
then the same delivery-aware fleet step as v5 at beta_A. R_hat = delay_rbm3 with ncond=True (Algorithm 1's model).
v6 needs the collection-age optimum at each candidate split (the fleet-size procedure of the TVT paper run once per
split) instead of once. Motivation: diag_jc_monotone.txt (the planner's collection age is not monotone in beta on
the paper and ring layouts; the 1/f model cannot follow it).
Usage: python twc/dev_v6_rule.py RUNS.csv TEST STEP [joint]   (TEST in 11, 12, 13; joint adds v6j: argmin over (beta, K))"""
import csv, json, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from theory_v3 import field
import theory_v35 as v35
from delay_rbm3 import relay_term_rbm3
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
TEST = int(sys.argv[2]); STEP = int(sys.argv[3]); JOINT = len(sys.argv) > 4 and sys.argv[4] == "joint"
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; WT = [2e5, 1e6]
GAS = [1e7, 1e8, 1e9] if TEST == 13 else [1e8, 1e9]
GB = [1e6, 1e7, 1e8, 1e10] if TEST == 13 else [1e4, 1e6, 1e8, 1e10]
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
L = float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"]) if TEST == 13 else 12600.0
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
col = defaultdict(dict); dl = defaultdict(dict)
for r in csv.DictReader(open(sys.argv[1], newline="")):
    if r["mode"] not in ("collect", "relay"): continue
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])); K = int(r["K"])
    env = r.get("env") or "fs"
    for ga in GAS:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2: dl[inst + (ga, Wt, gb, env)][(b, K)] = float(r["J_del"])
fc = {}; R = defaultdict(list)


def rules(p, F, Wt, ga, gb, env, c, cu):
    kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
    K0 = kc(0.9); J0 = c[(0.9, K0)]
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    pen = lambda K, b, J: relay_term_rbm3(p, F, K, c1(Wt, b, ga), J, (1 - b) * Wt, gb, env, ncond=True)
    def fleet(bA):
        tot = {K: c[(bA, K)] + pen(K, bA, c[(bA, K)]) for K in sorted(K for bb, K in c if bb == bA and (bA, K) in cu)}
        return min(tot, key=tot.get)
    v5 = {b: J0 * f(0.9) / f(b) + pen(K0, b, J0 * f(0.9) / f(b)) for b in B}; b5 = min(v5, key=v5.get)
    v6 = {b: c[(b, kc(b))] + pen(kc(b), b, c[(b, kc(b))]) for b in B}; b6 = min(v6, key=v6.get)
    if JOINT:   # v6j: joint search over (beta, K) of J_c(beta, K) + R_hat(beta, K)
        tot = {(b, K): c[(b, K)] + pen(K, b, c[(b, K)]) for (b, K) in c if (b, K) in cu}
        bj, kj = min(tot, key=tot.get)
        return (b5, fleet(b5)), (b6, fleet(b6)), (bj, kj)
    return (b5, fleet(b5)), (b6, fleet(b6) if b6 != b5 else None)


keys = sorted(dl.items())
for i, (k, cu) in enumerate(keys):
    if (i // len(GB) // (2 if TEST == 13 else 1)) % STEP: continue   # keep every g_b (and env) of the sampled cases
    pl, lay, M, E, s, ga, Wt, gb, env = k; c = col[k[:7]]
    if {b for b, _ in cu} != set(B): continue
    fk = (lay, M, E, s)
    if fk not in fc: fc[fk] = field(lay, M, E if TEST == 13 else EM[(lay, M)], L, s)
    p, F = fc[fk]; best = min(cu.values())
    res = rules(p, F, Wt, ga, gb, env, c, cu)
    (b5, k5), (b6, k6) = res[0], res[1]
    if k6 is None: k6 = k5
    bs = min(cu, key=cu.get)[0]
    row = [gb, lay, env, cu[(b5, k5)] / best - 1, cu[(b6, k6)] / best - 1, b5 - bs, b6 - bs]
    if JOINT: row.append(cu[res[2]] / best - 1)
    R[pl].append(row)
print(f"test {TEST}, every {STEP}th case with all its g_b; regret against the 10-point grid optimum")
for pl, rows in R.items():
    a = np.array([[x[0], x[3], x[4], x[5], x[6]] for x in rows])
    print(f"{pl}: n {len(a)} | v5 {a[:, 1].mean() * 100:+.2f}% (max {a[:, 1].max() * 100:.1f}) | v6 {a[:, 2].mean() * 100:+.2f}% (max {a[:, 2].max() * 100:.1f}) | "
          f"beta-beta* v5 {a[:, 3].mean():+.3f} v6 {a[:, 4].mean():+.3f} | v6 better in {np.mean(a[:, 2] < a[:, 1] - 1e-12) * 100:.0f}%, worse in {np.mean(a[:, 2] > a[:, 1] + 1e-12) * 100:.0f}%")
    if JOINT:
        aj = np.array([x[7] for x in rows]); print(f"   v6j (joint beta, K): {aj.mean() * 100:+.2f}% (max {aj.max() * 100:.1f})")
    for g in GB:
        m = a[:, 0] == g
        print(f"   g_b {g:.0e} ({m.sum()}): v5 {a[m, 1].mean() * 100:+.2f}% v6 {a[m, 2].mean() * 100:+.2f}%" + (f" v6j {aj[m].mean() * 100:+.2f}%" if JOINT else ""))
    for lay in sorted({x[1] for x in rows}):
        m = np.array([x[1] == lay for x in rows])
        print(f"   {lay} ({m.sum()}): v5 {a[m, 1].mean() * 100:+.2f}% v6 {a[m, 2].mean() * 100:+.2f}%")

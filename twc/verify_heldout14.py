"""Independent recompute of TWC held-out test 14 (rule v6 vs v5 and v2, 10-point split grid, half duplex) from the raw runs CSV.
Own loader (g_b recovered by matching the link SNR at 1 km, not by rounding), own scorer; rule v2 re-implemented from the
protocol formula with delay_rbm.relay_term_rbm (not split_rule_v2.py); rule v4 re-implemented from the protocol text with
delay_rbm2.relay_term_rbm2(rate="split", dwell, tour) (not split_rule_v4.py); rule v5 likewise with delay_rbm3.relay_term_rbm3(ncond=True) (not split_rule_v5.py); rule v6
re-implemented from the protocol text: argmin over (beta, K) of collection age + the same penalty (not split_rule_v6.py).
Usage: python twc/verify_heldout14.py RUNS.csv [planner]"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm import relay_term_rbm
from delay_rbm2 import relay_term_rbm2
from delay_rbm3 import relay_term_rbm3
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):   # exact memo (k-means seed fixed); speed only
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; B6 = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
WT = [2e5, 1e6]; GAS = [1e8, 1e9]; GB = [1e4, 1e6, 1e8, 1e10]; SEEDS = {226, 227, 228, 229, 230}
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
key = lambda r: (r["planner"], r["layout"], r["M"], r["Emax"], r["K"], r["seed"], r["C1"], r["mode"], r["Wb"], r["snr1km_db"], r["env"])
cnt = defaultdict(int)
for r in rows: cnt[key(r)] += 1
nc = sum(r["mode"] == "collect" for r in rows)
print("rows", len(rows), "| seeds", sorted({int(r["seed"]) for r in rows}), "registered only:", {int(r["seed"]) for r in rows} == SEEDS,
      "| non-finite", sum(not math.isfinite(float(r["J_del"])) for r in rows), "| repeated keys", sum(v > 1 for v in cnt.values()),
      "| simulations", nc, "| relay rows", sum(r["mode"] == "relay" for r in rows), "| relay_hd rows", sum(r["mode"] == "relay_hd" for r in rows),
      "| access rates", len({r["C1"] for r in rows}), "| envs", sorted({r["env"] for r in rows if r["env"]}))
# half duplex can only delay delivery: J_del(relay_hd) >= J_del(relay) for the same run and link
pair = {}
for r in rows:
    if r["mode"] in ("relay", "relay_hd"):
        pair.setdefault(key(r)[:7] + key(r)[8:], {})[r["mode"]] = float(r["J_del"])
neg = [v["relay_hd"] / v["relay"] - 1 for v in pair.values() if len(v) == 2 and v["relay_hd"] < v["relay"] * (1 - 1e-9)]
print("relay/relay_hd pairs", sum(len(v) == 2 for v in pair.values()), "| half duplex below full duplex:", len(neg),
      f"(most {min(neg) * 100:.3f}%)" if neg else "")
col = defaultdict(dict); dl = defaultdict(dict); dh = defaultdict(dict)
for r in rows:
    C1 = float(r["C1"]); inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"])
    for ga in GAS:
        for Wt in WT:
            for b in B:
                if abs(c1(Wt, b, ga) - C1) > 1e-6 * C1: continue
                if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif r["mode"] in ("relay", "relay_hd") and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    for gb in GB:
                        if abs(10 * math.log10(gb / ((1 - b) * Wt)) - float(r["snr1km_db"])) < 1e-2:
                            (dl if r["mode"] == "relay" else dh)[inst + (ga, Wt, gb)][(b, K)] = float(r["J_del"])
fc = {}


def f_of(p, F, Wt, ga, K0):
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    terr = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
    tc = 2 * np.mean([np.hypot(*(F.pos[o].mean(axis=0) - p.home)) for o in terr]) / p.v
    def f(b):
        h = min(Lam / (K0 * c1(Wt, b, ga)), 0.95); return max(1 - h - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h) / U, 0.02)
    return f


def pen4(p, F, K, Wt, b, ga, gb, J):
    return relay_term_rbm2(p, F, K, c1(Wt, b, ga), 1.0, J, (1 - b) * Wt, gb, "fs", "split", True, True)


def rule2(p, F, Wt, ga, gb, K0, J0):
    f = f_of(p, F, Wt, ga, K0)
    v = {b: J0 * f(0.9) / f(b) + relay_term_rbm(p, F, K0, c1(Wt, b, ga), 1.0, J0 * f(0.9) / f(b), (1 - b) * Wt, gb, "fs") for b in B}
    return min(v, key=v.get)


def pen5(p, F, K, Wt, b, ga, gb, J):
    return relay_term_rbm3(p, F, K, c1(Wt, b, ga), J, (1 - b) * Wt, gb, "fs", ncond=True)


def rule45(pen, p, F, Wt, ga, gb, K0, J0, c, cu):
    f = f_of(p, F, Wt, ga, K0)
    v = {b: J0 * f(0.9) / f(b) + pen(p, F, K0, Wt, b, ga, gb, J0 * f(0.9) / f(b)) for b in B}
    bA = min(v, key=v.get)
    tot = {K: c[(bA, K)] + pen(p, F, K, Wt, bA, ga, gb, c[(bA, K)]) for K in sorted(K for bb, K in c if bb == bA and (bA, K) in cu)}
    return bA, min(tot, key=tot.get)


S = {}
for pl in ([sys.argv[2]] if len(sys.argv) > 2 else ["cyc", "cluster_patrol"]):   # optional planner filter (to run planners in parallel)
    R = []; ex = 0
    for k, cu in sorted(dl.items()):
        if k[0] != pl: continue
        _, lay, M, s, ga, Wt, gb = k; c = col[k[:6]]; ch = dh.get(k, {})
        if {b for b, _ in cu} != set(B) or set(ch) != set(cu): ex += 1; continue
        best = min(cu.values()); bestH = min(ch.values()); best6 = min(v for (b, K), v in cu.items() if b in B6)
        kc = lambda b: min((K for bb, K in c if bb == b), key=lambda K: (c[(b, K)], K))
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]; K0 = kc(0.9); J0 = c[(0.9, K0)]
        b5, k5 = rule45(pen5, p, F, Wt, ga, gb, K0, J0, c, cu)
        t6 = {(b, K): c[(b, K)] + pen5(p, F, K, Wt, b, ga, gb, c[(b, K)]) for (b, K) in c if (b, K) in cu}
        b6, k6 = min(sorted(t6), key=t6.get)
        b2 = rule2(p, F, Wt, ga, gb, K0, J0); k2 = kc(b2)
        R.append((gb, cu[(b6, k6)] / best - 1, cu[(b2, k2)] / best - 1, cu[(0.9, K0)] / best - 1, best6 / best - 1,
                  ch[(b6, k6)] / bestH - 1, ch[(0.9, K0)] / bestH - 1, lay == "core", cu[(b5, k5)] / best - 1))
    R = np.array(R, dtype=float); w = R[:, 0] <= 1e6; S[pl] = R
    print(f"{pl}: n {len(R)} excluded {ex} | U1 v6 {R[:, 1].mean() * 100:+.2f}% | U2 v5-v6 {(R[:, 8] - R[:, 1]).mean() * 100:+.2f} pts | "
          f"U3 v5-v6 weak {(R[w, 8] - R[w, 1]).mean() * 100:+.2f} pts | U4 max v6 {R[:, 1].max() * 100:+.1f}% vs v5 {R[:, 8].max() * 100:+.1f}% | "
          f"U5 HD v6 {R[:, 5].mean() * 100:+.2f}% | U6 TVT {R[:, 3].mean() * 100:+.1f}% | v5 {R[:, 8].mean() * 100:+.2f}% v2 {R[:, 2].mean() * 100:+.2f}% "
          f"(max {R[:, 2].max() * 100:.1f}) HD TVT {R[:, 6].mean() * 100:+.1f}% 6-grid {R[:, 4].mean() * 100:+.2f}%")
    for g in GB:
        m = R[:, 0] == g
        print(f"   g_b {g:.0e} ({m.sum()}): v6 {R[m, 1].mean() * 100:+.2f}% v5 {R[m, 8].mean() * 100:+.2f}% v2 {R[m, 2].mean() * 100:+.2f}% "
              f"TVT {R[m, 3].mean() * 100:+.1f}% HD v6 {R[m, 5].mean() * 100:+.2f}%")
    print(f"   share with regret <= 1% / <= 5%: v6 {(R[:, 1] <= 0.01).mean() * 100:.0f}% / {(R[:, 1] <= 0.05).mean() * 100:.0f}%, "
          f"v5 {(R[:, 8] <= 0.01).mean() * 100:.0f}% / {(R[:, 8] <= 0.05).mean() * 100:.0f}%; v6 better than v5 in "
          f"{np.mean(R[:, 1] < R[:, 8] - 1e-12) * 100:.0f}%, worse in {np.mean(R[:, 1] > R[:, 8] + 1e-12) * 100:.0f}%")

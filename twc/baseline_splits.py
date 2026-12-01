"""Literature-style split rules vs ours, post hoc on the held-out data of tests 3-6 (now seen).
Every rule picks beta on the registered grid; K is then the simulated collection-age optimum at that beta (the
same K procedure for every rule), so only the split rule differs. Regret = J_del / min over the grid - 1.
  fixed0.5   equal band split
  rate_eq    two-hop rate balance (classic relay / IAB split): C1(beta) = W_b log2(1 + SNR_b(d_mean)),
             d_mean = mean sensor distance to the depot (closest grid point in log ratio)
  thr_bal    fleet throughput balance: maximise min(K0 C1(beta), mean_i W_b log2(1 + K0 SNR_b(d_i))) (sum rate of
             K0 equal shares, averaged over where the UAVs are), K0 = collection-age optimum at 0.9
  load_bal   largest beta whose backhaul sum rate (as in thr_bal) carries the offered load M lambda
  analytic   our closed-form rule (split_rule.py)
  D2         our surrogate rule (registered predictions)
Output baseline_splits.txt."""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4, heldout5_delivery as h5, heldout6_delivery as h6
import split_rule as sr, delivery as dv
from theory_v3 import field
B = h3.BETAS; EM = {(l, M): e for l, M, e in h3.CELLS}
c1 = lambda Wt, b: b * Wt * math.log2(1 + 1e9 / (b * Wt))


def tests():
    k3 = lambda r: ("cyc", r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]), "fs")
    k45 = lambda r, env: (r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]), env)
    out = []
    s, c = h3.load_runs(); pr = {k3(r): float(r["beta_hat"]) for r in csv.DictReader(open(h3.PRED))}
    out.append(("test3", {("cyc",) + k + ("fs",): v for k, v in s.items()}, {("cyc",) + k: v for k, v in c.items()}, pr))
    s, c = h4.load_runs(); pr = {k45(r, "fs"): float(r["beta_hat"]) for r in csv.DictReader(open(h4.PRED))}
    out.append(("test4", {k + ("fs",): v for k, v in s.items()}, c, pr))
    s, c = h5.load_runs(); pr = {k45(r, "urban"): float(r["beta_hat"]) for r in csv.DictReader(open(h5.PRED))}
    out.append(("test5", {k + ("urban",): v for k, v in s.items()}, c, pr))
    s, c = h6.load_runs(); pr = {k45(r, r["env"]): float(r["beta_hat"]) for r in csv.DictReader(open(h6.PRED))}
    out.append(("test6", s, c, pr))
    return out


def main():
    fc = {}; res = defaultdict(lambda: defaultdict(list)); lines = []
    for name, sim, col, pred in tests():
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(B): continue
            pl, lay, M, s, Wt, gb, env = key; c = col[key[:5]]; best = min(cu.values())
            kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
            if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
            p, F = fc[(lay, M, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
            snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
            cb_link = lambda b: (1 - b) * Wt * math.log2(1 + float(snr(b, d.mean())))
            cb_sum = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d))))
            ch = {"fixed0.5": 0.5,
                  "rate_eq": min(B, key=lambda b: abs(math.log(c1(Wt, b) / cb_link(b)))),
                  "thr_bal": max(B, key=lambda b: (min(K0 * c1(Wt, b), cb_sum(b)), b)),
                  "load_bal": max([b for b in B if cb_sum(b) >= M * p.lam_bits] or [B[0]]),
                  "analytic": sr.beta_analytic(p, F, Wt, gb, env, K0, c[(0.9, K0)], B)[0],
                  "D2": pred[key], "TVT (0.9)": 0.9}
            for r, b in ch.items(): res[(name, pl)][r].append(cu[(b, kc(b))] / best - 1)
    rules = ["analytic", "D2", "thr_bal", "rate_eq", "load_bal", "fixed0.5", "TVT (0.9)"]
    lines.append("mean regret % (max) per test and planner; K = collection-age optimum at each rule's beta")
    lines.append("test   planner          n   " + "  ".join(f"{r:>16}" for r in rules))
    pool = defaultdict(list)
    for (name, pl), d in res.items():
        lines.append(f"{name}  {pl:15s} {len(d['D2']):4d}  " + "  ".join(
            f"{np.mean(d[r]) * 100:+6.1f} ({np.max(d[r]) * 100:+5.0f})" for r in rules))
        for r in rules: pool[r] += d[r]
    lines.append("pooled                  %4d  " % len(pool["D2"]) + "  ".join(
        f"{np.mean(pool[r]) * 100:+6.1f} ({np.max(pool[r]) * 100:+5.0f})" for r in rules))
    open(os.path.join(HERE, "baseline_splits.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Split rules from the IEEE journal literature, post hoc on tests 14, 15 and 16 (test 16 was scored before these rules
were written down; no rule has a parameter fitted to any test). Each rule picks a split on the grid; the fleet size is
the simulated collection-age optimum at that split (the procedure of the companion paper), as for the literature
rules of tests 7-8. Regret = GS-side age / grid optimum - 1.
  aoi_line   two-hop line network of preemptive memoryless servers: average age 1/lambda + 1/mu_1 + 1/mu_2
             (Yates, IEEE Trans. Inf. Theory 2020); minimising the per-update service times over the split is also the
             peak-age service-time allocation of a UAV relay (Abd-Elmagid and Dhillon, IEEE TVT 2019). mu_1 = C_1(beta)/b,
             mu_2 = c(beta)/b with c the per-UAV backhaul rate when the K0 UAVs share W_b equally, averaged over the
             sensor positions: argmin_beta 1/C_1 + 1/c.
  aoi_line1  the same with the whole backhaul band for one UAV (c = mean_i W_b log2(1 + SNR_b(d_i))), as for the single
             relay of Abd-Elmagid and Dhillon; a sensitivity check of the choice above.
  iab_load   load-based (integrated) access/backhaul partition of mmWave IAB (Saha, Afshang and Dhillon, IEEE TWC 2018;
             Saha and Dhillon, IEEE JSAC 2019): backhaul share = backhaul load / total load. Every collected bit uses
             the access link once and the backhaul once, so the share is 1/2: beta = 0.5.
  rate_eq    two-hop decode-and-forward rate balance C_1(beta) = W_b log2(1 + SNR_b(d_mean)) (as in tests 7-8).
  thr_bal    fleet throughput balance max_beta min(K0 C_1, mean_i W_b log2(1 + K0 SNR_b(d_i))) (as in tests 7-8).
  load_bal   largest split whose backhaul sum rate carries M lambda (as in tests 7-8).
  tvt        beta = 0.9.
For reference: Algorithm 1 (and, in test 16, screen-10 and coordinate descent) from the registered choices files.
K0 = collection-age optimum at 0.9. Usage: python twc/lit_baselines.py"""
import csv, json, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import delivery as dv
from theory_v3 import field
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
RULES = ["aoi_line", "aoi_line1", "iab_load", "rate_eq", "thr_bal", "load_bal", "tvt"]


def L_of(lay):
    return float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"]) if lay.startswith("real:") else 12600.0


def datasets():
    import heldout14_delivery as h14, heldout15_delivery as h15, heldout16_baselines as h16
    s, c = h14.load_runs("relay"); E14 = {(l, M): e for l, M, e in h14.CELLS}
    sim = {(k[0], k[1], k[2], E14[(k[1], k[2])]) + k[3:]: v for k, v in s.items()}
    col = {(k[0], k[1], k[2], E14[(k[1], k[2])]) + k[3:]: v for k, v in c.items()}
    ref = {}
    for r in csv.DictReader(open(h14.RULE, newline="")):
        ref[(r["planner"], r["layout"], int(r["M"]), E14[(r["layout"], int(r["M"]))], int(r["seed"]), float(r["ga"]),
             float(r["Wt"]), float(r["gb"]), r["env"])] = {"alg1": (float(r["beta_v6"]), int(r["K_v6"]))}
    yield "test14", sim, col, ref
    s, c = h15.load_runs(); ref = {}
    for r in csv.DictReader(open(h15.RULE, newline="")):
        ref[(r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]),
             float(r["gb"]), r["env"])] = {"alg1": (float(r["beta_v6"]), int(r["K_v6"]))}
    yield "test15", s, c, ref
    for part in ("a", "b"):
        P = h16.PART[part]; runs, _, cho = h16.files(part); s, c = h16.load_runs(P, runs); ref = {}
        for r in csv.DictReader(open(cho, newline="")):
            k = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]),
                 float(r["gb"]), r["env"])
            ref[k] = {m: (float(r[f"beta_{m}"]), int(r[f"K_{m}"])) for m in ("alg1", "screen10", "coord")}
        yield f"test16{part}", s, c, ref


def main():
    fc = {}; res = defaultdict(lambda: defaultdict(list)); chosen = defaultdict(lambda: defaultdict(list))
    for name, sim, col, ref in datasets():
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(B) or key not in ref: continue
            pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]; best = min(cu.values())
            kc = lambda b: min(sorted(k for bb, k in c if bb == b and (bb, k) in cu), key=lambda k: (c[(b, k)], k))
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L_of(lay), s)
            p, F = fc[(lay, M, E, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
            snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
            cb_link = lambda b: (1 - b) * Wt * math.log2(1 + float(snr(b, np.array([d.mean()]))[0]))
            cb_sum = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d))))
            per_uav = lambda b: cb_sum(b) / K0
            ch = {"aoi_line": min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / per_uav(b), b)),
                  "aoi_line1": min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / float(np.mean((1 - b) * Wt * np.log2(1 + snr(b, d)))), b)),
                  "iab_load": 0.5,
                  "rate_eq": min(B, key=lambda b: (abs(math.log(c1(Wt, b, ga) / cb_link(b))), b)),
                  "thr_bal": max(B, key=lambda b: (min(K0 * c1(Wt, b, ga), cb_sum(b)), b)),
                  "load_bal": max([b for b in B if cb_sum(b) >= M * p.lam_bits] or [B[0]]),
                  "tvt": 0.9}
            for r, b in ch.items():
                res[(name, pl)][r].append(cu[(b, kc(b))] / best - 1); chosen[(name, pl)][r].append(b)
            for m, q in ref[key].items():
                res[(name, pl)][m].append(cu[q] / best - 1); chosen[(name, pl)][m].append(q[0])
            res[(name, pl)]["beta_star"].append(min(cu, key=cu.get)[0])
    cols = RULES + ["alg1", "screen10", "coord"]
    L = ["Literature split rules (fleet by collection age at the chosen split), post hoc. Mean regret % (max); "
         "last line per block: mean chosen split (optimal split beta* for reference)."]
    for (name, pl), d in sorted(res.items()):
        L.append(f"== {name} {pl}: {len(d['tvt'])} configurations; mean beta* {np.mean(d['beta_star']):.2f}")
        for r in cols:
            if not d[r]: continue
            v = np.array(d[r]); bs = np.array(chosen[(name, pl)][r]); low = np.mean(bs < np.array(d['beta_star']))
            L.append(f"   {r:9s} mean {100*v.mean():7.2f}%  max {100*v.max():6.1f}%  >2% {100*np.mean(v > 0.02):5.1f}%  "
                     f"mean split {bs.mean():.2f}  below beta* {100*low:5.1f}%")
    open(os.path.join(HERE, "lit_baselines.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()

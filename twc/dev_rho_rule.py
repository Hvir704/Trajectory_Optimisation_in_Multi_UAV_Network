"""Development (seen data: tests 3, 4, 5-C4/cluster): a saturation-boundary split rule with no collection-age model.
For a design fleet size K0 (the simulated collection-age optimum at beta = 0.9, i.e. what the TVT procedure gives
without a backhaul), compute per k-means territory the backhaul load factor rho_k(beta) = a_k / c_k with the n_eff
fixed point (as surrogate_delivery.relay_term). Rule: beta_rho(q) = the largest beta on the grid whose statistic
S(rho) <= 1, S in {max, load-weighted mean, q90}; if none, the smallest beta. Then K = simulated collection-age
optimum at beta_rho (the TVT procedure at the chosen split). Regret on the simulated delivered-age surfaces.
Compared with D2 (surrogate beta_hat) from each test."""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4, heldout5_delivery as h5
import theory_v35 as v35
import delivery as dv
from theory_v3 import field

BETAS = h3.BETAS; GA = 1e9


def rho_stats(p, F, K, Wt, beta, gb, env):
    lam = p.lam_bits; Wb = (1 - beta) * Wt; s1 = 10 * math.log10(gb / Wb)
    parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
    terr = [(lam * len(o), np.linalg.norm(F.pos[o] - p.home, axis=1)) for o in parts]
    rates = lambda n: [1 / np.mean(1 / ((Wb / n) * np.log2(1 + n * dv.snr_b(d, s1, env)))) for _, d in terr]
    n = 1.0
    for _ in range(60):
        c = rates(n); nn = max(1.0, sum(min(1, a / ci) for (a, _), ci in zip(terr, c)))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    rho = np.array([a / ci for (a, _), ci in zip(terr, rates(n))]); a = np.array([t[0] for t in terr])
    return {"max": rho.max(), "wmean": float((a * rho).sum() / a.sum()), "q90": float(np.percentile(rho, 90))}


def evaluate(name, mod, env, keyfun, Mcell):
    sim, col = mod.load_runs()
    pred = {}
    for r in csv.DictReader(open(mod.PRED)):
        pred[keyfun(r)] = float(r["beta_hat"])
    res = defaultdict(lambda: defaultdict(list)); cache = {}
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < 6: continue
        pl, lay, M, s, Wt, gb = key if len(key) == 6 else ("cyc",) + key
        c = col[key[:-1]]; best = min(cu.values())
        argk = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        K0 = argk(0.9)
        if (lay, M, s) not in cache: cache[(lay, M, s)] = field(lay, M, Mcell[(lay, M)], 12600.0, s)
        p, F = cache[(lay, M, s)]
        st = {b: rho_stats(p, F, K0, Wt, b, gb, env) for b in BETAS}
        for stat in ("max", "wmean", "q90"):
            ok = [b for b in BETAS if st[b][stat] <= 1.0]
            b = max(ok) if ok else min(BETAS)
            res[pl][f"rho-{stat}"].append(cu[(b, argk(b))] / best - 1)
        bh = pred.get(key if len(key) == 6 else ("cyc",) + key)
        if bh is not None: res[pl]["D2 (surrogate beta)"].append(cu[(bh, argk(bh))] / best - 1)
        res[pl]["TVT-style"].append(cu[(0.9, K0)] / best - 1)
    for pl, d in res.items():
        print(f"{name} {pl}: " + "  ".join(f"{k} {np.mean(v) * 100:+.1f}% (max {np.max(v) * 100:+.1f}%)" for k, v in d.items()), flush=True)


if __name__ == "__main__":
    Mcell = {(l, M): E for l, M, E in h3.CELLS}
    k3 = lambda r: ("cyc", r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))
    k45 = lambda r: (r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))
    evaluate("test3", h3, "fs", k3, Mcell)
    evaluate("test4", h4, "fs", k45, Mcell)
    evaluate("test5", h5, "urban", k45, Mcell)

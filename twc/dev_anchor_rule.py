"""Development (seen data, tests 3-5): anchored hover-fraction split rule.
J_c(beta) ~= J_c_inf / (1 - h(beta)), h = Lambda / (K0 C1(beta)) (hover fraction of each UAV), anchored by the
simulated collection age at beta = 0.9 and its optimum K0 (the TVT procedure): J_c_inf = J_c(0.9, K0) (1 - h(0.9)).
R(beta) = surrogate_delivery.relay_term (fluid + chunk, n_eff) at K0 with J_served = J_c(beta).
beta_anchor = argmin_beta J_c(beta) + R(beta) over the grid; K = simulated collection-age optimum at beta_anchor.
h is capped at HCAP (overflow: data per visit is capped by the buffer)."""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout3_delivery as h3, heldout4_delivery as h4, heldout5_delivery as h5
from surrogate_delivery import relay_term
from theory_v3 import field
import theory_v35 as v35
MODEL = os.environ.get("JC_MODEL", "hover")
BETAS = h3.BETAS; HCAP = float(os.environ.get("HCAP", "0.95"))


def evaluate(name, mod, env, keyfun, Mcell):
    sim, col = mod.load_runs(); pred = {keyfun(r): float(r["beta_hat"]) for r in csv.DictReader(open(mod.PRED))}
    res = defaultdict(lambda: defaultdict(list)); cache = {}; chosen = defaultdict(list)
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < 6: continue
        full = key if len(key) == 6 else ("cyc",) + key
        pl, lay, M, s, Wt, gb = full
        c = col[key[:-1]]; best = min(cu.values())
        argk = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
        K0 = argk(0.9)
        if (lay, M, s) not in cache: cache[(lay, M, s)] = field(lay, M, Mcell[(lay, M)], 12600.0, s)
        p, F = cache[(lay, M, s)]; Lam = M * p.lam_bits
        h = lambda b: min(Lam / (K0 * h3.c1_of(Wt, b)), HCAP)
        if MODEL == "energy":   # TVT productive fraction (Cor. cor:pbar): 1 - h - t_c K (Pf + (Ph - Pf) h) / U
            U = (1 - p.rho) * p.Emax
            parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
            tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
            fp = lambda b: max(1 - h(b) - tc * K0 * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        else:
            fp = lambda b: 1 - h(b)
        tot = {}
        for b in BETAS:
            Jc = c[(0.9, K0)] * fp(0.9) / fp(b)
            tot[b] = Jc + relay_term(p, F, K0, h3.c1_of(Wt, b), 1.0, Jc, (1 - b) * Wt, gb, env)
        ba = min(tot, key=tot.get); chosen[pl].append((ba, min(cu, key=cu.get)[0]))
        res[pl]["anchor"].append(cu[(ba, argk(ba))] / best - 1)
        res[pl]["D2 (surrogate beta)"].append(cu[(pred[full], argk(pred[full]))] / best - 1)
    for pl, d in res.items():
        hit = np.mean([a == b for a, b in chosen[pl]])
        print(f"{name} {pl}: " + "  ".join(f"{k} {np.mean(v) * 100:+.1f}% (max {np.max(v) * 100:+.1f}%)" for k, v in d.items())
              + f"  beta_anchor = beta* {hit * 100:.0f}%", flush=True)


if __name__ == "__main__":
    Mcell = {(l, M): E for l, M, E in h3.CELLS}
    k3 = lambda r: ("cyc", r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))
    k45 = lambda r: (r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))
    evaluate("test3", h3, "fs", k3, Mcell); evaluate("test4", h4, "fs", k45, Mcell); evaluate("test5", h5, "urban", k45, Mcell)

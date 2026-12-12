"""Optimal split against the backhaul budget g_b (draft prop:gb), post hoc on tests 14, 15, 16a, 16b.
Fluid symmetric model: beta* = max(beta_1(g_b), beta_F(g_b)), beta_1 the saturation boundary (increasing in g_b),
beta_F the minimiser of the saturated branch (nonincreasing in g_b), so beta* is quasiconvex in g_b: it falls, then
rises. A series = one (planner, layout, M, Emax, seed, g_a, W_t, path-loss model) with the simulated optimal split
beta* (joint optimum over the grid) at each g_b of its test. Reported: share of series in which beta*(g_b) is
quasiconvex (nonincreasing then nondecreasing), strictly V-shaped (interior minimum with a strict fall before and a
strict rise after), monotone; the same shares with the g_b order shuffled (null; 200 shuffles per series, seed 0);
mean beta* per g_b; where the minimum lies. Usage: python twc/check_beta_gb.py"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from lit_baselines import B, datasets


def qconvex(v):
    i = int(np.argmin(v))
    return all(v[j] >= v[j + 1] for j in range(i)) and all(v[j] <= v[j + 1] for j in range(i, len(v) - 1))


def vshape(v):
    i = int(np.argmin(v))
    if i == 0 or i == len(v) - 1 or not qconvex(v): return False
    return v[0] > v[i] and v[-1] > v[i]


def main():
    ser = defaultdict(dict); agg = defaultdict(lambda: defaultdict(list))
    for name, sim, col, ref in datasets():
        for key, cu in sim.items():
            if len({b for b, _ in cu}) < len(B): continue
            pl, lay, M, E, s, ga, Wt, gb, env = key
            bs = min(cu, key=cu.get)[0]
            ser[(name, pl, lay, M, E, s, ga, Wt, env)][gb] = bs; agg[(name, pl)][gb].append(bs)
    rng = np.random.default_rng(0); L = ["Optimal split against the backhaul budget, post hoc (simulated joint optimum)."]
    per = defaultdict(lambda: defaultdict(int))
    for k, d in ser.items():
        g = sorted(d); v = [d[x] for x in g]
        if len(v) < 3: continue
        P = per[k[:2]]; P["n"] += 1; P["qc"] += qconvex(v); P["v"] += vshape(v)
        P["dec"] += all(v[j] >= v[j + 1] for j in range(len(v) - 1)); P["inc"] += all(v[j] <= v[j + 1] for j in range(len(v) - 1))
        P["const"] += len(set(v)) == 1
        if vshape(v): P[f"min_at_{g[int(np.argmin(v))]:.0e}"] += 1
        for _ in range(200):
            w = list(rng.permutation(v)); P["null_qc"] += qconvex(w); P["null_v"] += vshape(w)
    T = defaultdict(int)
    for k in sorted(per):
        P = per[k]; n = P["n"]
        L.append(f"== {k[0]} {k[1]}: {n} series; mean beta* by g_b: " +
                 " ".join(f"{g:.0e} {np.mean(v):.2f}" for g, v in sorted(agg[k].items())))
        L.append(f"   quasiconvex {P['qc']} ({100*P['qc']/n:.1f}%; shuffled {100*P['null_qc']/(200*n):.1f}%), strict V {P['v']} "
                 f"({100*P['v']/n:.1f}%; shuffled {100*P['null_v']/(200*n):.1f}%), nonincreasing {P['dec']}, nondecreasing "
                 f"{P['inc']}, constant {P['const']}; V minimum at " +
                 ", ".join(f"{x[7:]}: {P[x]}" for x in sorted(P) if x.startswith("min_at_")))
        for x in ("n", "qc", "v", "null_qc", "null_v", "const"): T[x] += P[x]
    L.append(f"== all: {T['n']} series; quasiconvex {T['qc']} ({100*T['qc']/T['n']:.1f}%; shuffled {100*T['null_qc']/(200*T['n']):.1f}%); "
             f"strict V {T['v']} ({100*T['v']/T['n']:.1f}%; shuffled {100*T['null_v']/(200*T['n']):.1f}%); constant {T['const']}")
    open(os.path.join(HERE, "check_beta_gb.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()

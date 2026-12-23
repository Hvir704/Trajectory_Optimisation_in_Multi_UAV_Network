"""Post hoc (23 Dec 2026, after scoring test 23): the fleet bought before the channel is known is an upper limit, not a commitment (DELIVERY_THEORY 10ar).
The energy inventory is the fleet's, so UAVs can stay on the ground. Loss against the channel's grid optimum, tests 19-23 (SEEN data):
  fixed   fly K_N, split chosen in the channel (the registered two-stage rule);
  up to   fly any K <= K_N, split and K chosen in the channel;         +1 the same with one spare UAV, K <= K_N + 1;
  E up to where effective-rate runs exist: K <= K_N and the split chosen from them (Jc_E + nominal penalty), no fading simulation; E+1 likewise.
  python twc/check_fleet_upto.py > twc/check_fleet_upto.txt"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, heldout22_effrate as t22
from check_rate_reading import SRC


def main():
    print(__doc__.split("\n")[0]); LA = ("real:metr_la", 151, 3.04e6); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))})
    print("mean loss % (max); mean over questions of the worst channel"); T = defaultdict(list)
    for name, part, path, seed in SRC + [("t23", "c", "heldout23_runs.csv", 262)]:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed] if seed else P["SEEDS"]
        sim, col = t22.load(part, True) if name == "t20" else t19.load_runs(P, os.path.join(HERE, path)); E = name in ("t20", "t22", "t23")
        for k in sorted(sim["N"]):
            JN = sim["N"][k]; cN = col["N"][k[:7]]; pick = lambda d: min(d, key=lambda q: (d[q], q)); KN = pick(JN)[1]; row = []
            for w in t19.FADED:
                J = sim[w][k]; best = min(J.values()); lim = lambda c: min(v for q, v in J.items() if c(q[1])) / best - 1; r = [lim(lambda K: K == KN), lim(lambda K: K <= KN), lim(lambda K: K <= KN + 1), np.nan, np.nan]
                if E:
                    e = {q: col["E:" + w][k[:7]][q] + JN[q] - cN[q] for q in JN}
                    for j, m in ((3, KN), (4, KN + 1)): r[j] = J[pick({q: v for q, v in e.items() if q[1] <= m})] / best - 1
                row.append(r)
            T[("LA (test 23)" if part == "c" else "paper (19-22)" if part == "a" else "Chicago (19-22)", k[0])].append(row)
    for k, v in sorted(T.items()):
        a = 100 * np.array(v); f = lambda j: f"{np.nanmean(a[:,:,j]):.2f} ({np.nanmax(a[:,:,j]):.1f}); {np.nanmean(np.nanmax(a[~np.isnan(a[:,0,j])][:,:,j], axis=1)):.2f}"
        print(f"   {k[0]:16s}{k[1]:15s} n {a.shape[0]*6:5d}: fixed {f(0)} | up to {f(1)} | +1 {f(2)} | E up to {f(3)} | E+1 {f(4)}")


if __name__ == "__main__": main()

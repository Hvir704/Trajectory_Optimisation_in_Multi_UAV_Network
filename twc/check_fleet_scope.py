"""Post hoc (23 Dec 2026, after scoring test 23): where does fixing the fleet before the channel is known fail? (DELIVERY_THEORY 10ar)
For each (question, faded channel) of tests 19-23: blind-fleet loss = min_b J_w(b, K_N) / min J_w - 1, against quantities known before deployment
or from the channel's statistics alone:
  h_N   hover share Lambda / (K_N C1) of the nominal channel at the nominal optimum;   h_w the same at the channel's effective rate, at the channel's
  best split for K_N;   xi = h_N (C1/C1_eff - 1), the extra hover share the channel adds;  mg the nominal fleet margin (Prop. margin).
Also the loss when the fleet is chosen from effective-rate runs (split re-chosen in the channel), test 22 and 23 only.
  python twc/check_fleet_scope.py > twc/check_fleet_scope.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp, heldout22_effrate as t22
from check_rate_reading import SRC


def main():
    t19._setup(); print(__doc__.split("\n")[0]); D = []; U = {}
    LA = ("real:metr_la", 151, 3.04e6); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))})
    for name, part, path, seed in SRC + [("t23", "c", "heldout23_runs.csv", 262)]:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed] if seed else P["SEEDS"]; sim, col = t19.load_runs(P, os.path.join(HERE, path)); E = name in ("t22", "t23")
        for k in sorted(sim["N"]):
            pl, lay, M, Em, s, ga, Wt, gb, env = k; p, F = t22.fld(lay, M, Em, s); Lam = len(F.wi_base) * p.lam_bits; JN = sim["N"][k]; pick = lambda d: min(d, key=lambda q: (d[q], q)); b, K = pick(JN)
            V = {x: min(v for q, v in JN.items() if q[1] == x) for x in {q[1] for q in JN}}; mg = min(math.log(V[x] / V[K]) for x in (K - 1, K + 1) if x in V)
            for w in t19.FADED:
                J = sim[w][k]; best = min(J.values()); at = {q: v for q, v in J.items() if q[1] == K}; bw = pick(at)[0]
                def u(c, bb):
                    kk = (c, round(bb * Wt, 1), ga, K if c == "IU" else 0, s, lay)
                    if kk not in U: U[kk] = 1 / cp.c1_model(t19.CH[c], bb * Wt, ga, p, F, K)
                    return U[kk]
                hN = Lam * u("N", b) / K; hw = Lam * u(w, bw) / K; e = np.nan
                if E: cE = col["E:" + w][k[:7]]; KE = pick({q: cE[q] + JN[q] - col["N"][k[:7]][q] for q in JN})[1]; e = min(v for q, v in J.items() if q[1] == KE) / best - 1
                D.append((name, part, pl, w, ga, Wt, gb, env, hN, hw, hN * (u(w, b) / u("N", b) - 1), mg, min(at.values()) / best - 1, float(pick(J)[1] != K), e, J[(b, K)] / best - 1, K, pick(J)[1]))
    col_ = lambda i, S: np.array([d[i] for d in S], float)
    def tab(tit, i, edges, S):
        print(tit)
        for lo, hi in zip(edges[:-1], edges[1:]):
            T = [d for d in S if lo <= d[i] < hi]
            if T: L = 100 * col_(12, T); print(f"     {lo:5.2f}-{hi:5.2f}: n {len(T):5d}; loss mean {L.mean():.2f}% max {L.max():.1f}%; fleet moves {100*col_(13,T).mean():.0f}%")
    for lab, S in (("tests 19-22", [d for d in D if d[0] != "t23"]), ("test 23", [d for d in D if d[0] == "t23"])):
        L = 100 * col_(12, S); print(f"== {lab}: {len(S)} pairs, blind-fleet loss mean {L.mean():.2f}%, moves {100*col_(13,S).mean():.0f}%, median h_N {np.median(col_(8,S)):.2f}, median extra share {np.median(col_(10,S)):.3f}, median margin {100*np.median(col_(11,S)):.1f}%")
        r = lambda a, b: np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]
        print("   rank correlation of the loss with h_N, h_w, extra share, -margin: " + " ".join(f"{r(col_(i,S)*sg, L):.2f}" for i, sg in ((8, 1), (9, 1), (10, 1), (11, -1))))
        tab("   by nominal hover share h_N", 8, [0, .05, .1, .2, .3, .5, 9], S); tab("   by extra hover share", 10, [-1, .005, .01, .02, .05, .1, 9], S)
        for g, n in ((4, "g_a"), (5, "W_t"), (6, "g_b"), (3, "channel"), (2, "planner")): print(f"   by {n}: " + "; ".join(f"{x if isinstance(x, str) else format(x, '.0e')} {100*col_(12,[d for d in S if d[g]==x]).mean():.2f}%" for x in sorted({d[g] for d in S})))
        m = defaultdict(int)
        for d in S: m[(d[16], d[17])] += 1
        print("   (nominal fleet -> channel's fleet): " + "; ".join(f"{a}->{b} {n}" for (a, b), n in sorted(m.items())))
    for n in ("t22", "t23"):
        S = [d for d in D if d[0] == n]; print(f"{n}: split re-chosen in the channel, mean loss with the nominal fleet {100*col_(12,S).mean():.2f}%, with the fleet from the effective-rate runs {100*col_(14,S).mean():.2f}% (max {100*col_(14,S).max():.1f}%); nominal design {100*col_(15,S).mean():.2f}%")


if __name__ == "__main__": main()

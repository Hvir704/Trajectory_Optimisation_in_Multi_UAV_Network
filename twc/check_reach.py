"""Post hoc (23 Dec 2026): does energy reach explain when a slower access channel makes the nominal fleet too large? (DELIVERY_THEORY 10as)
A sortie of one of K UAVs has U/K joules (U = (1-rho) E). A full buffer B uploads in B u seconds of hover (u = 1/C1), so a sensor at distance r can be
served in full only if 2 Pf r / v + Ph B u <= U/K:   r_reach(K, u) = v (U/K - Ph B u) / (2 Pf).   It shrinks with K and with u, by an amount
that does not depend on K; how many sensors that strands depends on the layout's distances.
  s(K, u) = weight share of sensors beyond r_reach(K, u).     Added stranding of the channel at K_N against K_N - 1:
  x = [s(K_N, u_w) - s(K_N, u_N)] - [s(K_N - 1, u_w) - s(K_N - 1, u_N)].
For tests 19-23 (SEEN): s, x, the simulator's count of never-visited sensors, against fleet moves and the loss of the nominal fleet.
  python twc/check_reach.py > twc/check_reach.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, channel_params as cp, heldout22_effrate as t22
from check_rate_reading import SRC
LA = ("real:metr_la", 151, 3.04e6)


def main():
    t19._setup(); print(__doc__.split("\n")[0]); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); D = []; U = {}
    for lay, M, E in (("paper", 100, 1.5e6), ("real:chicago_aot", 93, 3.46e6), LA):
        p, F = t22.fld(lay, M, E, {"paper": 250, "real:chicago_aot": 251}.get(lay, 262)); r = np.linalg.norm(F.pos - p.home, axis=1); W = F.wi_base / F.wi_base.sum(); Us = (1 - p.rho) * p.Emax
        print(f"{lay}: r quartiles {np.percentile(r,[25,50,75,100]).round(-2)/1e3} km; reach (km) and stranded weight % at K = 3, 4, 5:")
        for C in (1e9, 1e6, 5e5, 3e5, 2e5, 1.4e5):
            R = [p.v * (Us / K - p.Ph * p.B_bits / C) / (2 * p.Pf) for K in (3, 4, 5)]; print(f"    C1 {C:.1e}: " + "  ".join(f"{x/1e3:6.1f} ({100*W[r>x].sum():4.1f}%)" for x in R))
    for name, part, path, seed in SRC + [("t23", "c", "heldout23_runs.csv", 262)]:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed] if seed else P["SEEDS"]; f = os.path.join(HERE, path); sim, col = t19.load_runs(P, f); nv = {}
        for x in csv.DictReader(open(f)):
            if x["mode"] == "collect": nv[(x["world"], x["planner"], int(x["seed"]), float(x["ga"]), int(x["K"]), round(float(x["Wa"])))] = int(x["n_never"])
        for k in sorted(sim["N"]):
            pl, lay, M, Em, s, ga, Wt, gb, env = k; p, F = t22.fld(lay, M, Em, s); r = np.linalg.norm(F.pos - p.home, axis=1); wt = F.wi_base / F.wi_base.sum(); Us = (1 - p.rho) * p.Emax
            JN = sim["N"][k]; pick = lambda d: min(d, key=lambda q: (d[q], q)); b, K = pick(JN)
            def u(c, bb, KK):
                kk = (c, round(bb * Wt), ga, KK if c == "IU" else 0, s, lay)
                if kk not in U: U[kk] = 1 / cp.c1_model(t19.CH[c], bb * Wt, ga, p, F, KK)
                return U[kk]
            S = lambda KK, uu: wt[r > p.v * (Us / KK - p.Ph * p.B_bits * uu) / (2 * p.Pf)].sum()
            for w in t19.FADED:
                J = sim[w][k]; best = pick(J); loss = min(v for q, v in J.items() if q[1] == K) / J[best] - 1; bw = min((q for q in J if q[1] == K), key=lambda q: J[q])[0]
                a, c, d, e = S(K, u("N", b, K)), S(K, u(w, bw, K)), S(K - 1, u("N", b, K)) if K > 1 else 0, S(K - 1, u(w, bw, K)) if K > 1 else 0
                G = lambda c_, KK, bb: nv[(c_, pl, s, ga, KK, round(bb * Wt))]
                D.append((part, pl, w, K, best[1], loss, a, c, (c - a) - (e - d), G("N", K, b), G(w, K, bw), G(w, K - 1, bw) if K > 1 else 0, M, ga, Wt))
    lab = {"a": "paper", "b": "Chicago", "c": "LA"}
    for part in "abc":
        for pl in t19.PLANNERS:
            S = [d for d in D if d[0] == part and d[1] == pl]; A = lambda i: np.array([d[i] for d in S], float); dn, up = A(4) < A(3), A(4) > A(3); L = 100 * A(5); x = 100 * A(8)
            print(f"== {lab[part]} {pl}: {len(S)} pairs; fleet down {100*dn.mean():.0f}%, up {100*up.mean():.0f}%; loss from down-moves {L[dn].sum()/len(S):.2f}, from up-moves {L[up].sum()/len(S):.2f} (mean loss {L.mean():.2f}%)")
            print(f"   stranded weight at K_N: nominal {100*A(6).mean():.1f}%, channel {100*A(7).mean():.1f}%; never visited (of {int(S[0][12])}): nominal {A(9).mean():.1f}, channel {A(10).mean():.1f}, channel at K_N-1 {A(11).mean():.1f}")
            for lo, hi in ((-99, 0.5), (.5, 5), (5, 15), (15, 99)):
                m = (x >= lo) & (x < hi)
                if m.any(): print(f"   added stranding {'<0.5' if lo < 0 else f'{lo}-{hi}'} points: n {m.sum():4d}; down {100*dn[m].mean():.0f}%, up {100*up[m].mean():.0f}%, loss {L[m].mean():.2f}% (max {L[m].max():.1f})")


if __name__ == "__main__": main()

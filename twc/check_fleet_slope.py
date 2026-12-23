"""Post hoc (23 Dec 2026): the fleet's sensitivity to the access rate, read from nominal runs (DELIVERY_THEORY 10as).
gamma_K = slope of ln J_c(K+1, u) - ln J_c(K, u) on ln u over the nominal runs of an instance (all splits, bands, budgets).
 1. Territory model: J_c ~ sum_k W_k T_k / f_k, f_k = 1 - Lam_k u - t_k (Pf + (Ph-Pf) Lam_k u) K / U, territory k with its own commute t_k, rate Lam_k,
    weight W_k and tour constant T_k = sqrt(M_k A_k) (A_k: convex hull area); k-means territories, f_k floored at 0.05. Its gamma_K against the measured one; also with one f (mean field).
 2. Advance test. From nominal runs only, plus the channel's statistics (u_w): S_K(u) = increasing convex fit of all nominal J_c at fleet K;
    predicted loss of the nominal fleet in channel w: V(K) = min_b [S_K(u_w(b)) + nominal penalty], loss = V(K_N) / min_K V(K) - 1.
    Worst case over the six channels per question, against the simulated one; and per instance the share of questions flagged (predicted loss > 1%).
  python twc/check_fleet_slope.py > twc/check_fleet_slope.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
from scipy.spatial import ConvexHull
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, heldout22_effrate as t22, channel_params as cp, theory_v35 as v35
from check_rate_reading import convex_fit, SRC
LA = ("real:metr_la", 151, 3.04e6)


def main():
    t19._setup(); print(__doc__.split("\n")[0]); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); G = []; AD = []
    for name, part, path, seed in SRC + [("t23", "c", "heldout23_runs.csv", 262)]:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed] if seed else P["SEEDS"]; sim, col = t19.load_runs(P, os.path.join(HERE, path)); lay, M, E = P["CELLS"][0]; s = P["SEEDS"][0]; p, F = t22.fld(lay, M, E, s); Us = (1 - p.rho) * p.Emax; UU = {}
        def u(w, Wa, ga, K):
            k = (w, round(Wa), ga, K if w == "IU" else 0)
            if k not in UU: UU[k] = 1 / (Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(t19.CH[w], Wa, ga, p, F, K))
            return UU[k]
        def terr(K):
            o = [q for q in v35.partition(F.pos, p.home, K, "kmeans") if len(q)]; W = np.array([F.wi_base[q].sum() for q in o]); t = np.array([2 * np.linalg.norm(F.pos[q].mean(axis=0) - p.home) / p.v for q in o])
            A = np.array([ConvexHull(F.pos[q]).volume if len(q) > 2 else 1e4 for q in o]); m = np.array([len(q) for q in o], float); return W, t, m * p.lam_bits, np.sqrt(m * A)
        for pl in t19.PLANNERS:
            I = [i for i in col["N"] if i[0] == pl]; Y = defaultdict(dict)
            for i in I:
                for (b, K), v in col["N"][i].items(): Y[K][(round(b * i[6]), i[5])] = (u("N", b * i[6], i[5], K), v)
            SK = {K: convex_fit(*map(list, zip(*d.values()))) for K, d in Y.items()}
            for K in range(2, 6):
                if K + 1 not in Y: continue
                k = sorted(set(Y[K]) & set(Y[K + 1])); uu = np.array([Y[K][q][0] for q in k]); y = np.array([math.log(Y[K + 1][q][1] / Y[K][q][1]) for q in k]); mod = []
                for KK in (K, K + 1):
                    W, t, L, T = terr(KK); f = lambda Lk, tk: 1 - np.outer(uu, Lk) - (tk * KK / Us)[None] * (p.Pf + (p.Ph - p.Pf) * np.outer(uu, Lk)); fk = f(L, t); mod.append((np.log((W * T / np.maximum(fk, .05)).sum(1)), fk.min(1)))
                ok = np.ones(len(uu), bool); g = lambda v, m: 100 * np.polyfit(np.log(uu[m]), v[m], 1)[0]
                G.append((lay, pl, s, K, g(y, ok), g(mod[1][0] - mod[0][0], ok)))
            for k in sorted(sim["N"]):
                if k[0] != pl: continue
                JN = sim["N"][k]; cN = col["N"][k[:7]]; Ks = sorted({q[1] for q in JN}); KN = min(JN, key=lambda q: (JN[q], q))[1]; row = []
                for w in t19.FADED:
                    V = {K: min(float(SK[K]([u(w, q[0] * k[6], k[5], K)])[0]) + JN[q] - cN[q] for q in JN if q[1] == K) for K in Ks}; J = sim[w][k]; row.append((V[KN] / min(V.values()) - 1, min(v for q, v in J.items() if q[1] == KN) / min(J.values()) - 1))
                AD.append((lay, pl, s, *np.array(row).max(0), *np.array(row).mean(0)))
    print("1. gamma_K x100 (per unit of ln u), median over seeds (range): measured | territory model")
    for lay in ("paper", "real:chicago_aot", LA[0]):
        for pl in t19.PLANNERS:
            print(f"   {lay:17s}{pl:15s} " + "  ".join(f"{K}->{K+1}: {np.median(v[:,0]):+.1f} ({v[:,0].min():+.1f}..{v[:,0].max():+.1f}) | {np.median(v[:,1]):+.1f}" for K in range(2, 6) for v in [np.array([g[4:] for g in G if g[:2] == (lay, pl) and g[3] == K])]))
    a = np.array([g[4:] for g in G]); k = np.array([g[3] for g in G])
    for lab, m in (("all K", k > 0), ("3->4", k == 3)): print(f"   {lab}: n {m.sum()}, correlation {np.corrcoef(a[m].T)[0,1]:.2f}, same sign {100*np.mean(np.sign(a[m,0])==np.sign(a[m,1])):.0f}%")
    print("2. advance test (worst case over the six channels per question, % ; mean): predicted | simulated; flagged = predicted worst case > 1%")
    for key in sorted({x[:3] for x in AD}):
        v = 100 * np.array([x[3:] for x in AD if x[:3] == key]); fl = v[:, 0] > 1
        print(f"   {key[0]:17s}{key[1]:15s} s{key[2]}: {v[:,0].mean():.2f} | {v[:,1].mean():.2f}; flagged {100*fl.mean():.0f}% of {len(v)}, simulated worst case if flagged {v[fl,1].mean() if fl.any() else float('nan'):.2f}, if not {v[~fl,1].mean() if (~fl).any() else float('nan'):.2f}")
    v = 100 * np.array([x[3:] for x in AD]); fl = v[:, 0] > 1; bad = v[:, 1] > 1
    print(f"   all {len(v)} questions: correlation {np.corrcoef(v[:,0],v[:,1])[0,1]:.2f}; simulated loss > 1% in {100*bad.mean():.0f}%; flagged {100*fl.mean():.0f}%; of the bad ones flagged {100*fl[bad].mean():.0f}%, of the flagged ones bad {100*bad[fl].mean():.0f}%; mean simulated worst case flagged {v[fl,1].mean():.2f}%, not flagged {v[~fl,1].mean():.2f}%")
    z = defaultdict(list)
    for x in AD: z[x[:3]].append(x[3:5])
    q = np.array([np.mean(i, 0) for i in z.values()]); print(f"   per instance (layout, planner, seed), n {len(q)}: correlation of mean predicted and mean simulated worst case {np.corrcoef(q.T)[0,1]:.2f}")


if __name__ == "__main__": main()

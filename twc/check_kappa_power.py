"""Post hoc (20 Dec 2026): how kappa0 (the collection age at f = 1) scales with the fleet size K.
Proposition 14 (prop:fleetel) assumes kappa0 ~ K^(-p). Draft 20 motivated p = 1/2 by "a tour through M/K sensors grows as
sqrt(M/K)"; that is wrong for territory planners, whose territories also shrink: by the Beardwood-Halton-Hammersley law a
tour through n = M/K points in area A/K has length ~ sqrt(n A/K) = sqrt(M A)/K, which gives p = 1 (the TVT surrogate's
visit rate, proportional to the productive fleet, gives p = 1 too). This script measures:
 (1) geometry: the slope of ln(mean territory tour length) on ln K, from the planners' own partitions (k-means for the
     cluster patrol, sectors for C4), per layout and seed;
 (2) data: the fitted p from ln(J_c f) on ln K at fixed split in the nominal world of tests 19, 20 and 21, by planner,
     layout and sensors per UAV (M/K at the collection optimum).
  python twc/check_kappa_power.py > twc/check_kappa_power.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import channel_params as cp
from check_fleet_robust import model_terms


def tour_len(pos, home, idx, with_home):
    """closed tour in the planner's order; with_home adds the depot legs (the commute), which the model puts in f"""
    if len(idx) == 0: return 0.0
    P = np.vstack([home, pos[idx], home]) if with_home else np.vstack([pos[idx], pos[idx[:1]]])
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def main():
    t19._setup()
    import theory_v35 as v35
    from theory_v3 import field
    print(__doc__.split("\n")[0])
    sources = [("t19", "a", "heldout19a_runs.csv", None), ("t19", "b", "heldout19b_runs.csv", None),
               ("t20", "a", "heldout20a_runs.csv", 252), ("t20", "b", "heldout20b_runs.csv", 253)]
    sources += [("t21", "a", f"heldout21a_s{s}_runs.csv", s) for s in (254, 255, 256)]
    sources += [("t21", "b", f"heldout21b_s{s}_runs.csv", s) for s in (257, 258, 259)]
    geo = defaultdict(list); fits = defaultdict(list); FC = {}
    for name, part, path, seed in sources:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        _, col = t19.load_runs(P, os.path.join(HERE, path))
        done_geo = set()
        for inst in sorted(col["N"]):
            pl, lay, M, E, s, ga, Wt = inst
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            kind = "kmeans" if pl == "cluster_patrol" else "sector"
            cN = col["N"][inst]; Ks = sorted({k for _, k in cN})
            if (lay, M, s, kind) not in done_geo and len(Ks) >= 3:
                done_geo.add((lay, M, s, kind))
                for wh in (False, True):
                    L = [np.mean([tour_len(F.pos, p.home, o, wh) for o in v35.partition(F.pos, p.home, K, kind) if len(o)]) for K in Ks]
                    geo[(pl, lay, wh)].append(-np.polyfit(np.log(Ks), np.log(L), 1)[0])
            for b in t19.BETAS:
                Kb = sorted(k for bb, k in cN if bb == b)
                if len(Kb) < 3: continue
                fK = {K: model_terms(p, F, K, cp.c1_model(None, b * Wt, ga, p, F, K))[3] for K in Kb}
                ok = [K for K in Kb if fK[K] > 0.05]
                if len(ok) < 3: continue
                pfit = -np.polyfit(np.log(ok), [math.log(cN[(b, K)] * fK[K]) for K in ok], 1)[0]
                Kc = min(Kb, key=lambda K: cN[(b, K)]); n = M / Kc
                h, dd, eta, f = model_terms(p, F, Kc, cp.c1_model(None, b * Wt, ga, p, F, Kc))
                pe = min(max(pfit, 0.05), 1.0)
                e = (h * (1 - pe) - pe * eta) / (2 * h + pe * (1 + pe) * f) if f > 0.05 else float("nan")
                D = max(abs(math.log(cp.c1_model(None, b * Wt, ga, p, F, Kc) / cp.c1_model(t19.CH[w], b * Wt, ga, p, F, Kc)))
                        for w in t19.FADED)
                cost = (D ** 2 * (h * (1 - pe) - pe * eta) ** 2 / (2 * f * (2 * h + pe * (1 + pe) * f))) if f > 0.05 else float("nan")
                moved = [min(Kb, key=lambda K: col[w][inst][(b, K)]) != Kc for w in t19.FADED if all((b, K) in col[w][inst] for K in Kb)]
                so2 = 2 * h + pfit * (1 + pfit) * f                    # second-order term at the unclipped fit
                e_raw = (h * (1 - pfit) - pfit * eta) / so2 if (f > 0.05 and so2 > 0) else float("nan")
                fits[(pl, lay)].append((pfit, n, e, D, e * D, cost, np.mean(moved) if moved else float("nan"), e_raw, so2))
    print("\n(1) geometry: slope of ln(mean territory tour length) on ln K (BHH predicts 1 for large territories)")
    for k, v in sorted(geo.items()):
        print(f"   {k[0]:15s} {k[1]:17s} {'with depot legs' if k[2] else 'territory only '} {len(v):3d} fields: median {np.median(v):.2f}, range {min(v):.2f}-{max(v):.2f}")
    print("\n(2) data: fitted p from ln(J_c f) on ln K (nominal world, fixed split), by sensors per UAV at the optimum")
    for k, v in sorted(fits.items()):
        a = np.array(v)
        line = f"   {k[0]:15s} {k[1]:8s} {len(a):4d} fits: median {np.median(a[:,0]):.2f} (quartiles {np.percentile(a[:,0],25):.2f}-{np.percentile(a[:,0],75):.2f})"
        for lo, hi in ((0, 8), (8, 15), (15, 1e9)):
            m = (a[:, 1] >= lo) & (a[:, 1] < hi)
            if m.sum() >= 5: line += f"; M/K in [{lo},{hi if hi < 1e9 else 'inf'}): {np.median(a[m,0]):.2f} (n={m.sum()})"
        e = a[:, 2][~np.isnan(a[:, 2])]
        line += f"; elasticity e at the fitted p (clipped to [0.05, 1]): median {np.median(e):.3f}, 95th pct {np.percentile(e, 95):.3f}"
        print(line)
        g = lambda j: a[:, j][~np.isnan(a[:, j])]
        print(f"      largest effective-rate change D over the six fading worlds: median {np.median(g(3)):.3f}, max {g(3).max():.3f}; "
              f"predicted |d ln K_c| = e D: median {np.median(g(4)):.3f}, 95th pct {np.percentile(g(4), 95):.3f}, max {g(4).max():.3f}; "
              f"Corollary-4 cost: median {np.median(g(5))*100:.3f}%, max {g(5).max()*100:.2f}%; "
              f"simulated collection-optimal fleet moves in {np.mean(g(6))*100:.0f}% of (fit, world) pairs")
    print("\n(3) without clipping (added 20 Dec after the independent check, finding F2): share of fits with p <= 0;"
          " Proposition 14's range 0 < p <= 1; the second-order term 2h + p(1+p)f at the fitted p")
    for k, v in sorted(fits.items()):
        a = np.array(v); P = a[:, 0]; ok = (P > 0) & (P <= 1)
        er = a[:, 7]; so2 = a[:, 8]
        e_in = a[ok, 2]; e_in = e_in[~np.isnan(e_in)]; eD = a[ok, 4]; eD = eD[~np.isnan(eD)]; cst = a[ok, 5]; cst = cst[~np.isnan(cst)]
        ern = er[~np.isnan(er)]
        print(f"   {k[0]:15s} {k[1]:17s} {len(a)} fits: p <= 0 in {100*np.mean(P <= 0):.1f}%, 0 < p <= 1 in {100*np.mean(ok):.1f}%, "
              f"p > 1 in {100*np.mean(P > 1):.1f}%; second-order term <= 0 in {int((so2 <= 0).sum())}")
        print(f"      fits with 0 < p <= 1 ({ok.sum()}): elasticity median {np.median(e_in):.3f}, 95th pct {np.percentile(e_in, 95):.3f}; "
              f"predicted |d ln K_c| max {eD.max():.3f}; Cor-4 cost median {np.median(cst)*100:.3f}%, max {cst.max()*100:.2f}%")
        pn = P <= 0; ern_p = er[pn & ~np.isnan(er)]
        print(f"      unclipped elasticity at the fitted p (where the second-order term > 0): median {np.median(ern):.3f}, "
              f"90th pct {np.percentile(ern, 90):.3f}, max {ern.max():.2f}; among p <= 0 fits median "
              f"{(np.median(ern_p) if len(ern_p) else float('nan')):.3f}")


if __name__ == "__main__":
    main()

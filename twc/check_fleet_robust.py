"""Post hoc (19 Dec 2026): why the fleet size survives a change of channel and the split does not.
Not a registered test; uses the collection runs of test 19 (every (beta, K) simulated in every world).

Model (paper, Section on the collection model): J_c(K) = kappa0(K)/f(K) with
  f = 1 - h - (t_c/U)(P_f K + (P_h - P_f) K h),  h = Lambda/(K C1)  (hover fraction),  kappa0 ~ K^(-p).
With u = 1/C1, t_c fixed in K, the collection-optimal fleet K_c has the elasticity (Proposition F, DELIVERY_THEORY 10aa)
  e = d ln K_c / d ln u = (h (1 - p) - p eta) / (2 h + p (1 + p) f),   eta = (t_c/U)(P_h - P_f) K h,
evaluated at the optimum. This script
 (1) estimates p from the nominal-world collection runs (slope of ln(J_c f) on ln K at fixed split);
 (2) evaluates e at every (instance, split) of the nominal world and the effective-rate change ln(u_w/u_N) of each world;
 (3) compares the predicted shift of the collection-optimal fleet with the simulated one;
 (4) for the GS-side age: tunes the split on site at the nominal fleet with a golden-section search over the split grid
     (measured age = the simulated age of that world), and reports regret and number of evaluations.
  python twc/check_fleet_robust.py > twc/check_fleet_robust.txt
"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import channel_params as cp


def model_terms(p, F, K, C1):
    import theory_v35 as v35
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
    h = Lam / (K * C1); delta = tc * p.Pf * K / U; eta = tc * (p.Ph - p.Pf) * K * h / U
    return h, delta, eta, 1 - h - delta - eta


def golden(seq_keys, val):
    """Golden-section (Fibonacci) search for the minimum over an ordered list; returns (key, evaluations)."""
    lo, hi = 0, len(seq_keys) - 1; seen = {}
    f = lambda i: seen.setdefault(i, val(seq_keys[i]))
    while hi - lo > 2:
        m1 = lo + int(round((hi - lo) * 0.382)); m2 = lo + int(round((hi - lo) * 0.618))
        if m1 == m2: m2 = m1 + 1
        if f(m1) <= f(m2): hi = m2
        else: lo = m1
    best = min(range(lo, hi + 1), key=lambda i: (f(i), i))
    return seq_keys[best], len(seen)


def main():
    t19._setup()
    from theory_v3 import field
    print(__doc__.split("\n")[0])
    pest = []; pred = []; obs = []; same = defaultdict(lambda: [0, 0]); econ = []
    tune = defaultdict(list)
    for part in ("a", "b"):
        P = t19.PART[part]; sim, col = t19.load_runs(P, os.path.join(HERE, f"heldout19{part}_runs.csv"))
        FC = {}
        for inst in sorted(col["N"]):
            pl, lay, M, E, s, ga, Wt = inst
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            cN = col["N"][inst]
            for b in t19.BETAS:
                Ks = sorted(k for bb, k in cN if bb == b)
                if len(Ks) < 3: continue
                # (1) p from ln(J_c f) = ln kappa0 on ln K (nominal world)
                terms = {K: model_terms(p, F, K, cp.c1_model(None, b * Wt, ga, p, F, K)) for K in Ks}
                ok = [K for K in Ks if terms[K][3] > 0.05]
                if len(ok) >= 3:
                    y = [math.log(cN[(b, K)] * terms[K][3]) for K in ok]; x = [math.log(K) for K in ok]
                    pest.append(-np.polyfit(x, y, 1)[0])
                KN = min(Ks, key=lambda K: (cN[(b, K)], K))
                h, d, eta, f = terms[KN]
                if f <= 0.05: continue
                for w in t19.FADED:
                    cw = col[w][inst]
                    if not all((b, K) in cw for K in Ks): continue
                    Kw = min(Ks, key=lambda K: (cw[(b, K)], K))
                    same[w][0] += Kw == KN; same[w][1] += 1
                    if KN in (Ks[0], Ks[-1]): continue          # edge optimum: no interior prediction
                    uN = 1 / cp.c1_model(None, b * Wt, ga, p, F, KN); uw = 1 / cp.c1_model(t19.CH[w], b * Wt, ga, p, F, KN)
                    for pp in (0.5,):
                        e = (h * (1 - pp) - pp * eta) / (2 * h + pp * (1 + pp) * f)
                    econ.append((e, h, f)); pred.append(e * math.log(uw / uN)); obs.append(math.log(Kw / KN))
        # (4) on-site split tuning at the nominal fleet (GS-side age)
        for key in sorted(sim["N"]):
            if not all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in t19.WORLDS): continue
            JN = sim["N"][key]; xN = min(sorted(JN), key=lambda x: (JN[x], x)); KN = xN[1]
            for w in t19.WORLDS:
                Jw = sim[w][key]; best = min(Jw.values())
                bs = sorted(b for b, k in Jw if k == KN)
                bg, n = golden(bs, lambda b: Jw[(b, KN)])
                bx = min(bs, key=lambda b: Jw[(b, KN)])
                tune["golden"].append(Jw[(bg, KN)] / best - 1); tune["exact"].append(Jw[(bx, KN)] / best - 1)
                tune["none"].append(Jw[xN] / best - 1); tune["n"].append(n); tune["w"].append(w); tune["pl"].append(key[0])
    pest = np.array(pest)
    print(f"(1) exponent p of kappa0 ~ K^(-p), nominal world, {len(pest)} (instance, split) fits: median {np.median(pest):.2f}, "
          f"quartiles {np.percentile(pest, 25):.2f}-{np.percentile(pest, 75):.2f}")
    e = np.array([x[0] for x in econ]); hh = np.array([x[1] for x in econ]); ff = np.array([x[2] for x in econ])
    print(f"(2) elasticity e (p = 1/2) at the nominal collection optimum, {len(e)} cases: median {np.median(e):.3f}, "
          f"90th percentile {np.percentile(e, 90):.3f}, max {e.max():.3f}; hover fraction h median {np.median(hh):.3f}, "
          f"f median {np.median(ff):.3f}")
    pred = np.array(pred); obs = np.array(obs)
    print(f"(3) predicted |d ln K_c| over all faded worlds: median {np.median(abs(pred)):.3f}, 95th percentile "
          f"{np.percentile(abs(pred), 95):.3f}, max {abs(pred).max():.3f} (an integer change from K = 5 needs about 0.18)")
    print(f"    simulated collection-optimal fleet unchanged from the nominal world:")
    for w in t19.FADED: print(f"      {w:4s} {same[w][0]}/{same[w][1]} ({same[w][0]/same[w][1]*100:.0f}%)")
    sg = np.sign(np.round(obs, 9)); big = abs(pred) > 0.05
    print(f"    where |predicted| > 0.05 ({big.sum()} cases): simulated fleet moved in {np.mean(sg[big] != 0)*100:.0f}%, "
          f"and in the predicted direction in {np.mean(sg[big] == np.sign(pred[big]))*100:.0f}%; where |predicted| <= 0.05 "
          f"({(~big).sum()}): moved in {np.mean(sg[~big] != 0)*100:.0f}%")
    import heldout18_fading as t18
    nm = [0, 0]
    for part in ("a", "b"):
        P = t18.PART[part]
        _, c1 = t18.load_runs(P, os.path.join(HERE, f"heldout18{part}_runs.csv"))
        _, c2 = t18.load_runs(P, os.path.join(HERE, f"heldout18{part}_runs_Frep2.csv"))
        for inst in sorted(c2["F"]):
            a, bb = c1["F"].get(inst), c2["F"][inst]
            if not a: continue
            for b in t18.BETAS:
                Ks = sorted(k for x, k in bb if x == b and (x, k) in a)
                if len(Ks) < 3: continue
                nm[0] += min(Ks, key=lambda K: (a[(b, K)], K)) == min(Ks, key=lambda K: (bb[(b, K)], K)); nm[1] += 1
    print(f"    noise control (test 18 world F, two shadowing realisations of the same channel): collection-optimal fleet "
          f"unchanged in {nm[0]}/{nm[1]} ({nm[0]/nm[1]*100:.0f}%)")
    print("(4) GS-side age, fleet fixed at the nominal optimum, split tuned on site in the actual world:")
    T = {k: np.array(v) for k, v in tune.items()}
    for pl in ("cyc", "cluster_patrol", None):
        m = np.ones(len(T["w"]), bool) if pl is None else T["pl"] == pl
        m &= T["w"] != "N"
        print(f"    {pl or 'all':14s} {m.sum()} (question, faded world) pairs: regret with no tuning mean {T['none'][m].mean()*100:.2f}% "
              f"(max {T['none'][m].max()*100:.1f}%); exact tuning mean {T['exact'][m].mean()*100:.2f}% (max "
              f"{T['exact'][m].max()*100:.1f}%); golden-section mean {T['golden'][m].mean()*100:.2f}% (max {T['golden'][m].max()*100:.1f}%, "
              f"<= 0.5% in {np.mean(T['golden'][m] <= 0.005)*100:.0f}%) with {T['n'][m].mean():.1f} evaluations on average")


if __name__ == "__main__":
    main()

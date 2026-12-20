"""Check round TWC: Prop. 15 data and the kappa0-exponent numbers after Prop. 14, recomputed from the runs of tests
19-21 with the own loader (ck_load.py). Model quantities (h, f) are computed here from the paper's definitions
(Sec. structure of the split): h = Lambda/(K C1), a = t_c K P_f / U, b'h = t_c (P_h - P_f) Lambda/(U C1), t_c = 2 x mean
depot distance of the K k-means centroids / v (as in Algorithm 2), f = 1 - a - (1 + b') h.
  python twc/checks_twc/ck_prop15_kappa.py > twc/checks_twc/ck_prop15_kappa.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from ck_load import load_worlds, argmin, regret, BETAS10, c1

WORLDS = ["N", "F3", "F6", "F10", "R0", "U6", "IU"]; FADED = WORLDS[1:]
SRC = ([("t19", "a", "heldout19a_runs.csv"), ("t19", "b", "heldout19b_runs.csv"), ("t20", "a", "heldout20a_runs.csv"),
        ("t20", "b", "heldout20b_runs.csv")] + [("t21", "a", f"heldout21a_s{s}_runs.csv") for s in (254, 255, 256)]
       + [("t21", "b", f"heldout21b_s{s}_runs.csv") for s in (257, 258, 259)])


def main():
    st = defaultdict(lambda: defaultdict(list)); fits = defaultdict(list); FC = {}
    import theory_v35 as v35
    from theory_v3 import field
    import heldout19_channels as t19m
    for name, part, path in SRC:
        J, Jc, _ = load_worlds(os.path.join(TWC, path))
        for q in sorted(J["N"]):
            if not all(q in J[w] and len(J[w][q]) == len(J["N"][q]) for w in WORLDS): continue
            bN, KN = argmin(J["N"][q])
            for w in FADED:
                Jw = J[w][q]; R1 = regret(Jw, (bN, KN))
                RF = min(regret(Jw, x) for x in Jw if x[1] == KN); RS = min(regret(Jw, x) for x in Jw if x[0] == bN)
                moved = argmin(Jw)[1] != KN
                g = st[(part, q[0])]
                g["moved"].append(moved)
                if R1 >= 0.01:
                    g["R1big"].append(1)
                    if moved: g["ratio"].append((RF + RS) / R1)
                    else: g["RF_when_not_moved"].append(RF)
        # kappa0 exponent: ln(J_c f) on ln K at fixed split, nominal world, instance = q[:7]
        inst = {}
        for q, d in Jc["N"].items(): inst.setdefault(q[:7], {}).update(d)
        for i, cN in sorted(inst.items()):
            pl, lay, M, E, s, ga, Wt = i
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19m.side(lay), s)
            p, F = FC[(lay, M, E, s)]
            U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
            for b in BETAS10:
                Kb = sorted(k for bb, k in cN if bb == b)
                if len(Kb) < 3: continue
                C = c1(b * Wt, ga); fK = {}
                for K in Kb:
                    parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
                    tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
                    h = Lam / (K * C); fK[K] = 1 - h - tc * K * p.Pf / U - tc * (p.Ph - p.Pf) * Lam / (U * C)
                ok = [K for K in Kb if fK[K] > 0.05]
                if len(ok) < 3: continue
                pf = -np.polyfit(np.log(ok), [math.log(cN[(b, K)] * fK[K]) for K in ok], 1)[0]
                Kc = min(Kb, key=lambda K: (cN[(b, K)], K))
                parts = [o for o in v35.partition(F.pos, p.home, Kc, "kmeans") if len(o)]
                tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
                h = Lam / (Kc * C); bh = tc * (p.Ph - p.Pf) * Lam / (U * C); f = fK[Kc]
                e = lambda pp: (h * (1 - pp) - pp * bh) / (2 * h + pp * (1 + pp) * f)
                den = 2 * h + pf * (1 + pf) * f
                fits[(pl, lay)].append((pf, e(min(max(pf, 0.05), 1.0)), e(pf) if den > 0 else float('inf'), den, h / f))
    print("Prop. 15 data (per (question, faded world); tests 19-21):")
    for k, g in sorted(st.items()):
        mv = np.mean(g["moved"]); r = np.array(g["ratio"])
        print(f"  part {k[0]} {k[1]:14s}: {len(g['moved'])} pairs; GS-optimal fleet differs from nominal in {100*mv:.1f}%; "
              f"among R1 >= 1% and fleet moved ({len(r)}): (R_F + R_S)/R1 median {np.median(r):.2f}; "
              f"R_F where the fleet did not move: max {max(g['RF_when_not_moved'] or [0]):.2e} (zero by definition)")
    print("\nkappa0 exponent fits (ln(J_c f) on ln K, nominal world, fixed split):")
    for k, v in sorted(fits.items()):
        A = np.array(v); a = A[:, 0]
        print(f"  {k[0]:14s} {k[1]:17s}: {len(a)} fits; median p {np.median(a):.3f}, quartiles {np.percentile(a,25):.2f} / "
              f"{np.percentile(a,75):.2f}; share p <= 0: {100*np.mean(a <= 0):.0f}%; share p > 1: {100*np.mean(a > 1):.0f}%")
        ec, eu = A[:, 1], A[:, 2]
        print(f"      elasticity e: p clipped to [0.05,1] median {np.median(ec):.3f} (95th {np.percentile(ec,95):.3f}); at the unclipped fitted p "
              f"median {np.median(eu[np.isfinite(eu)]):.3f}, 90th pct {np.percentile(eu[np.isfinite(eu)],90):.3f}, max {eu[np.isfinite(eu)].max():.2f}; "
              f"second-order term 2h + p(1+p)f <= 0 in {int((A[:,3] <= 0).sum())}; among p <= 0 fits: median e {np.median(eu[(a<=0)&np.isfinite(eu)]) if ((a<=0)&np.isfinite(eu)).any() else float('nan'):.3f}; median h/f {np.median(A[:,4]):.3f}")
    print(f"  total fits {sum(len(v) for v in fits.values())}")


if __name__ == "__main__":
    main()

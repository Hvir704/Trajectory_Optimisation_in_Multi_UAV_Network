"""Test 18, part P: registered held-out checks of Propositions prop:line (9) and prop:gb (6), which were so far
checked only post hoc (check_line_rule.py on tests 14-16; check_beta_gb.py on tests 14-16). Same computations, applied
to the nominal world (N) of the test-18 runs files, whose seeds no earlier check has seen.
P9  line rule: beta_L = argmin 1/C_1 + 1/c at K0 (the collection-age optimum at split 0.9); A = access amplification,
    q = delivery amplification from the capped delay model (eq. dk, central difference). Prediction: where q < A, the
    best split at the fixed fleet K0 lies above beta_L.
P6  backhaul budget: per series (planner, layout, M, Emax, seed, g_a, W_t, path-loss model) the simulated optimal split
    beta*(g_b) over the g_b grid is quasiconvex (nonincreasing, then nondecreasing).
Usage: python twc/heldout18_props.py a|b|dev    (reads the runs file of that part; writes heldout18<part>_props.txt)"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import delivery as dv
import theory_v35 as v35
from theory_v3 import field
from delay_rbm3 import _delay
import heldout18_fading as h18
from check_beta_gb import qconvex, vshape

B = h18.BETAS


def c1(Wt, b, ga): Wa = b * Wt; return Wa * math.log2(1 + ga / Wa)


def p9(sim, col):
    fc = {}; tcc = {}; out = []
    for key, cu in sorted(sim.items()):
        pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
        k09 = sorted(k for bb, k in c if bb == 0.9)
        K0 = min(k09, key=lambda k: (c[(0.9, k)], k))
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, h18.side(lay), s)
        p, F = fc[(lay, M, E, s)]; d = np.linalg.norm(F.pos - p.home, axis=1)
        U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; W = float(F.wi_base.sum())
        snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
        per_uav = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d)))) / K0
        bL = min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / per_uav(b), b))
        if (lay, M, E, s, K0) not in tcc:
            parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
            tcc[(lay, M, E, s, K0)] = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        tc = tcc[(lay, M, E, s, K0)]
        C1 = c1(Wt, bL, ga); h = min(Lam / (K0 * C1), 0.95)
        a0 = tc * K0 * p.Pf / U; bp = tc * K0 * (p.Ph - p.Pf) / U; f = 1 - a0 - (1 + bp) * h
        ks = sorted(k for bb, k in c if bb == bL); kn = min(ks, key=lambda k: (abs(k - K0), k))
        Jc = c[(bL, kn)]; bch = 2 * p.lam_bits * Jc / W
        A = (1 + bp) * Lam * Jc / (K0 * f * W * bch) if f > 0 else float("inf")
        a = Lam / K0; T = U / (K0 * (p.Pf + (p.Ph - p.Pf) * h))
        cL = per_uav(bL); dc = 1e-3 * cL
        ED = lambda cc: _delay(a, cc, cc, bch, bch, T)
        q = cL ** 2 * (ED(cL - dc) - ED(cL + dc)) / (2 * dc) / bch
        fixed = {b: cu[(b, K0)] for b in B if (b, K0) in cu}
        if len(fixed) < len(B): continue
        bk = min(fixed, key=lambda b: (fixed[b], b))
        out.append((pl, q < A, bk > bL, bk == bL, bk < bL, q / A))
    return out


def p6(sim):
    ser = defaultdict(dict)
    for key, cu in sim.items():
        pl, lay, M, E, s, ga, Wt, gb, env = key
        ser[(pl, lay, M, E, s, ga, Wt, env)][gb] = min(cu, key=lambda x: (cu[x], x))[0]
    rng = np.random.default_rng(0); out = []
    for k, d in sorted(ser.items()):
        v = [d[g] for g in sorted(d)]
        if len(v) < 3: continue
        null = np.mean([qconvex(list(rng.permutation(v))) for _ in range(200)])
        out.append((k[0], qconvex(v), vshape(v), null))
    return out


def main(part):
    P = h18.PART[part]
    path = h18.files(part)[0] if part != "dev" else os.path.join(HERE, "dev_t18_runs.csv")
    sim, col = h18.load_runs(P, path)
    L = [f"Test 18{part}, part P: held-out checks of prop:line (P9) and prop:gb (P6) in the nominal world."]
    for W in ("N", "F", "FI"):
        S = {k: v for k, v in sim[W].items() if len({b for b, _ in v}) == len(B)}
        r9 = p9(S, col[W]); r6 = p6(S)
        for pl in h18.PLANNERS:
            X = np.array([x[1:5] for x in r9 if x[0] == pl], bool); qa = np.array([x[5] for x in r9 if x[0] == pl])
            Y = np.array([x[1:3] for x in r6 if x[0] == pl], bool); nul = np.array([x[3] for x in r6 if x[0] == pl])
            if not len(X): continue
            pu = X[:, 0]
            up = X[pu, 1].mean() if pu.any() else float("nan"); dn = X[pu, 3].mean() if pu.any() else float("nan")
            tag = "" if W == "N" else " (reported, no verdict)"
            L.append(f"== world {W}, planner {pl}{tag}: {len(X)} configurations; predicted up (q < A) {int(pu.sum())}; "
                     f"q/A median {np.median(qa):.3f}")
            L.append(f"   P9 among predicted up: beta*(K0) > beta_L {100 * up:.1f}% (pass >= 95%), < beta_L {100 * dn:.1f}% "
                     f"(pass <= 2%): " + ("PASS" if up >= 0.95 and dn <= 0.02 else "FAIL") + tag)
            L.append(f"   P6 {len(Y)} series: quasiconvex {100 * Y[:, 0].mean():.1f}% (pass >= 95%; shuffled {100 * nul.mean():.1f}%), "
                     f"strict V {100 * Y[:, 1].mean():.1f}%: " + ("PASS" if Y[:, 0].mean() >= 0.95 else "FAIL") + tag)
    out = os.path.join(HERE, f"heldout18{part}_props.txt" if part != "dev" else "dev_t18_props.txt")
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])

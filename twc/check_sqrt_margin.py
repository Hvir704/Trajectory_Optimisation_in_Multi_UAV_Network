"""Square-root margin of the backhaul load at the optimal split (DELIVERY_THEORY 10o; corollary of prop:below).
Symmetric territories, stationary RBM backlog (variance rate a b), no landing cap, a, b, T fixed in beta:
    R_b = (W b/c) (2 - rho)/(2 (1 - rho)),  rho = a/c,
    R_b'(beta) = (W b/c) eps_c [1/2 + 1/(2 (1 - rho)^2)],  eps_c = |d ln c/d beta|,
and the first-order condition R_b' = -J_c' gives
    1 - rho* = (2 Gamma - 1)^(-1/2),   Gamma = c |J_c'| / (W b eps_c)   (Gamma > 1).
Part A: the identity on a symmetric example by brute force over beta (stationary delay, then the finite-horizon capped
RBM delay of delay_rbm.py to see how far the stationary form is off).
Part B (post hoc, tests 14 and 15): at the simulated optimum, where the corrected model finds no saturated territory and
beta* is interior, Gamma from the binding territory (largest rho_k) with J_c' from (14) of the paper, chunk b as in
delay_rbm3, eps_c by differences; predicted against observed 1 - rho.
Usage: python twc/check_sqrt_margin.py A | B 14 | B 15"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)


def part_a():
    from delay_rbm import delay_rbm
    rng = np.random.default_rng(5); gaps = []; gaps_fh = []
    for _ in range(300):
        Wt = 10 ** rng.uniform(5, 6.3); Lam = 10 ** rng.uniform(5, 6.3); K = int(rng.integers(2, 20)); a = Lam / K
        kap = 10 ** rng.uniform(0.5, 1.5)                 # backhaul spectral efficiency (b/s/Hz), fixed n
        b = a * 10 ** rng.uniform(-0.5, 1.5); W = 10 ** rng.uniform(1, 3); T = 10 ** rng.uniform(3, 4)
        ga = 10 ** rng.uniform(7, 10); Jc0 = 10 ** rng.uniform(4, 6); hb = rng.uniform(0.0, 0.6)
        C1 = lambda be: be * Wt * np.log2(1 + ga / (be * Wt))
        Jc = lambda be: Jc0 / np.maximum(1 - (1 + hb) * Lam / (K * C1(be)), 1e-3)
        c = lambda be: (1 - be) * Wt * kap
        Rst = lambda be: np.where(a < c(be), W * (b / c(be)) * (2 - a / c(be)) / (2 * (1 - a / c(be))), np.inf)
        be = np.linspace(0.01, 0.99, 98001); J = Jc(be) + Rst(be); i = int(np.argmin(J))
        if i in (0, len(be) - 1) or not np.isfinite(J[i]): continue
        bs = be[i]; d = 1e-6
        jcp = (Jc(bs + d) - Jc(bs - d)) / (2 * d); epsc = 1 / (1 - bs)
        G = c(bs) * abs(jcp) / (W * b * epsc)
        if G <= 1: continue
        pred = (2 * G - 1) ** -0.5; obs = 1 - a / c(bs); gaps.append(abs(pred - obs) / obs)
        # finite-horizon capped delay
        bg = np.linspace(max(0.01, bs - 0.2), min(0.99, bs + 0.2), 161)
        Jf = [Jc(x) + W * delay_rbm(a, c(x), b, T) for x in bg]; bf = bg[int(np.argmin(Jf))]
        gaps_fh.append((1 - a / c(bf)) / obs)
    g = np.array(gaps); f = np.array(gaps_fh)
    print(f"Part A: {len(g)} random symmetric cases with an interior optimum and Gamma > 1")
    print(f"  stationary delay: |predicted - observed| / observed (1 - rho*) max {g.max():.1e}")
    print(f"  finite-horizon capped RBM delay: (1 - rho) at its optimum / stationary prediction median {np.median(f):.2f}, "
          f"quartiles {np.quantile(f, .25):.2f} / {np.quantile(f, .75):.2f} (grid 0.0025 in beta)")


SIMSLOPE = False


def part_b(T):
    import check_joint_optimum as C
    from theory_v3 import field
    import theory_v35 as v35, delivery as dv
    H = C.H
    sim, col = H.load_runs("relay") if T == "14" else H.load_runs()
    L = 12600.0
    if T == "15":
        import json; L = float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"])
    B = H.BETAS; fc = {}; out = defaultdict(list); PC = {}
    for key, cu in sorted(sim.items()):
        if T == "15": pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
        else: pl, lay, M, s, ga, Wt, gb, env = key; c = col[key[:6]]; E = {(l, m): e for l, m, e in H.CELLS}[(lay, M)]
        if len({b for b, _ in cu}) < len(B): continue
        bs, ks = min(cu, key=lambda q: (cu[q], q[1]))
        if bs in (B[0], B[-1]): continue
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
        p, F = fc[(lay, M, E, s)]
        if (lay, M, E, s, ks) not in PC: PC[(lay, M, E, s, ks)] = [o for o in v35.partition(F.pos, p.home, ks, "kmeans") if len(o)]
        terr = PC[(lay, M, E, s, ks)]; a = np.array([p.lam_bits * len(o) for o in terr]); wk = np.array([F.wi_base[o].sum() for o in terr])
        dd = [np.linalg.norm(F.pos[o] - p.home, axis=1) for o in terr]

        def rates(be, nk=None):
            Wb = (1 - be) * Wt; snr = 10 * math.log10(gb / Wb)
            if nk is None:
                nk = np.ones(len(terr))
                for _ in range(80):
                    r = np.array([float(np.mean((Wb / x) * np.log2(1 + x * dv.snr_b(d, snr, env)))) for d, x in zip(dd, nk)])
                    rho = np.minimum(1.0, a / r); new = 1.0 + rho.sum() - rho
                    if np.max(np.abs(new - nk)) < 1e-3: break
                    nk = 0.5 * (new + nk)
            return np.array([float(np.mean((Wb / x) * np.log2(1 + x * dv.snr_b(d, snr, env)))) for d, x in zip(dd, nk)]), nk
        cs, nk = rates(bs); rho = a / cs
        if rho.max() >= 1: continue
        j = int(np.argmax(rho)); h = 1e-4
        epsc = abs((math.log(rates(bs + h, nk)[0][j]) - math.log(rates(bs - h, nk)[0][j])) / (2 * h))
        U = (1 - p.rho) * p.Emax; C1 = H.c1_of(Wt, bs, ga); Lam = len(F.wi_base) * p.lam_bits
        hh = Lam / (ks * C1); x = ga / (bs * Wt); eps = (1 - x / ((1 + x) * math.log1p(x))) / bs
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in terr]) / p.v
        bp = tc * ks * (p.Ph - p.Pf) / U; f = 1 - tc * ks * p.Pf / U - (1 + bp) * hh
        if f <= 0.02: continue
        Jc = c[(bs, ks)]; jcp = Jc * (1 + bp) * hh * eps / f
        ib = B.index(bs)
        if SIMSLOPE:
            if (B[ib - 1], ks) not in c or (B[ib + 1], ks) not in c: continue
            jcp = (c[(B[ib - 1], ks)] - c[(B[ib + 1], ks)]) / (B[ib + 1] - B[ib - 1])
            if jcp <= 0: continue
        bbar = max(min(p.lam_bits * 2 * Jc / max(F.wi_base.sum(), 1e-9), p.B_bits), 1.0)
        G = cs[j] * jcp / (wk.sum() * bbar * epsc)
        pred = (2 * G - 1) ** -0.5 if G > 1 else 1.0
        i = B.index(bs); lo = 1 - max(a / rates(B[i - 1])[0]); hi = 1 - max(a / rates(B[i + 1])[0])
        out[pl].append(dict(gb=gb, G=G, pred=pred, obs=1 - rho[j], inb=(min(lo, hi) <= pred <= max(lo, hi)),
                            above=pred > max(lo, hi), below=pred < min(lo, hi)))
    from scipy.stats import spearmanr
    print(f"Part B, test {T} (post hoc): interior beta*, no saturated territory at (beta*, K*)")
    for pl, R in out.items():
        pr = np.array([r["pred"] for r in R]); ob = np.array([r["obs"] for r in R]); G = np.array([r["G"] for r in R])
        rr = ob / pr
        print(f"== {pl}: {len(R)} configurations; Gamma median {np.median(G):.2f} (<= 1 in {np.sum(G <= 1)})")
        print(f"   1 - rho observed median {np.median(ob):.2f}, predicted median {np.median(pr):.2f}; Spearman {spearmanr(pr, ob)[0]:.2f}; "
              f"observed/predicted median {np.median(rr):.2f}, quartiles {np.quantile(rr, .25):.2f} / {np.quantile(rr, .75):.2f}")
        n = len(R); print(f"   predicted 1 - rho* inside the bracket of the two neighbouring grid splits: {sum(r['inb'] for r in R)} "
              f"({100*np.mean([r['inb'] for r in R]):.0f}%); predicts a lighter load than both: {sum(r['above'] for r in R)}; "
              f"heavier than both: {sum(r['below'] for r in R)}")


if __name__ == "__main__":
    if sys.argv[1] == "A": part_a()
    else:
        SIMSLOPE = "sim" in sys.argv[3:]
        if SIMSLOPE: print("(J_c' from the simulated collection curve at K*, central difference over the neighbouring splits)")
        sys.argv = [sys.argv[0], sys.argv[2]]; part_b(sys.argv[1])

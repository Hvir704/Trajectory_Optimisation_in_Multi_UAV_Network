"""Proposition prop:line (draft), post hoc on tests 14, 15, 16a, 16b.
The AoI two-hop line-network rule picks beta_L = argmin 1/C_1 + 1/c (lit_baselines.py, rule aoi_line; c = per-UAV
backhaul rate with K0 UAVs sharing W_b). At beta_L the marginals of 1/C_1 and 1/c cancel, so for J = J_c + R
   J'(beta_L) = (W b |c'| / c^2) (q - A),
   A = (1 + b') Lambda J_c / (K f W b)          (= (1 + b') M / (2 K f) with the model's chunk b = 2 lambda J_c / W)
   q = c^2 R' / (W b |c'|)                       (M/D/1: 1 + rho (2 - rho) / (2 (1 - rho)^2); fluid, rho > 1: T a / (2 b rho^2))
so for quasiconvex J: beta* > beta_L if q < A, beta* < beta_L if q > A. For M/D/1, q < A iff rho < 1 - (2A - 1)^(-1/2).
This script evaluates A and q at beta_L for every configuration (K = K0, the collection-age optimum at 0.9, as the
rule uses; J_c from the simulated collection run at beta_L and the K nearest K0) and compares the predicted side with
the simulated optimum beta*. No parameter is fitted. Usage: python twc/check_line_rule.py"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import delivery as dv
import theory_v35 as v35
from theory_v3 import field
from delay_rbm3 import _delay
from lit_baselines import B, c1, L_of, datasets


def q_md1(r):
    return 1 + r * (2 - r) / (2 * (1 - r) ** 2)


def main():
    fc = {}; res = defaultdict(lambda: defaultdict(list)); tc_cache = {}
    for name, sim, col, ref in datasets():
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(B) or key not in ref: continue
            pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
            kc = lambda b: min(sorted(k for bb, k in c if bb == b and (bb, k) in cu), key=lambda k: (c[(b, k)], k))
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L_of(lay), s)
            p, F = fc[(lay, M, E, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
            U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; W = float(F.wi_base.sum())
            snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
            per_uav = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d)))) / K0
            bL = min(B, key=lambda b: (1 / c1(Wt, b, ga) + 1 / per_uav(b), b))
            if (lay, M, E, s, K0) not in tc_cache:
                parts = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
                tc_cache[(lay, M, E, s, K0)] = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
            tc = tc_cache[(lay, M, E, s, K0)]
            C1 = c1(Wt, bL, ga); h = min(Lam / (K0 * C1), 0.95)
            a0 = tc * K0 * p.Pf / U; bp = tc * K0 * (p.Ph - p.Pf) / U; f = 1 - a0 - (1 + bp) * h
            ks = sorted(k for bb, k in c if bb == bL); kn = min(ks, key=lambda k: (abs(k - K0), k))
            Jc = c[(bL, kn)]; bchunk = 2 * p.lam_bits * Jc / W
            A = (1 + bp) * Lam * Jc / (K0 * f * W * bchunk) if f > 0 else float("inf")
            a = Lam / K0; rho = a / per_uav(bL)
            T = U / (K0 * (p.Pf + (p.Ph - p.Pf) * h))
            q = q_md1(rho) if rho < 1 else T * a / (2 * bchunk * rho ** 2)
            cL = per_uav(bL); dc = 1e-3 * cL
            ED = lambda cc: _delay(a, cc, cc, bchunk, bchunk, T)
            qr = cL ** 2 * (ED(cL - dc) - ED(cL + dc)) / (2 * dc) / bchunk
            R_ = res[(name, pl)]; R_["pred_up_rbm"].append(qr < A); R_["qr"].append(qr); R_["qcf"].append(q)
            R_["bcT"].append(bchunk / (cL * T))
            bs = min(cu, key=cu.get)[0]
            R = res[(name, pl)]
            fixed = {b: cu[(b, K0)] for b in B if (b, K0) in cu}
            if bL in fixed and len(fixed) == len(B):
                bk = min(fixed, key=lambda b: (fixed[b], b)); R["fk_ok"].append(True)
                R["fk_above"].append(bk > bL); R["fk_below"].append(bk < bL)
            else:
                R["fk_ok"].append(False); R["fk_above"].append(False); R["fk_below"].append(False)
            R["A"].append(A); R["rho"].append(rho); R["pred_up"].append(q < A); R["above"].append(bs > bL)
            R["equal"].append(bs == bL); R["below"].append(bs < bL); R["bL"].append(bL); R["sat"].append(rho >= 1)
            R["simple"].append(rho < 1 and rho < 1 - (M / K0 - 1) ** -0.5 if M / K0 > 1 else False)
    L = ["Line-network split rule against the optimal split (prop:line), post hoc. A = access amplification at beta_L, "
         "q = delivery amplification; predicted beta* > beta_L when q < A."]
    tot = defaultdict(int)
    for (name, pl), R in sorted(res.items()):
        X = {k: np.array(v) for k, v in R.items()}; n = len(X["A"])
        pu, ab, eq, be = X["pred_up"], X["above"], X["equal"], X["below"]
        L.append(f"== {name} {pl}: {n} configurations; mean beta_L {X['bL'].mean():.2f}")
        L.append(f"   A: median {np.median(X['A']):.1f} (min {X['A'].min():.1f}); rho at beta_L: median {np.median(X['rho']):.2f}, "
                 f"saturated (rho >= 1) {100*X['sat'].mean():.1f}%")
        L.append(f"   predicted beta* > beta_L (q < A): {100*pu.mean():.1f}%; simple sufficient condition "
                 f"rho < 1 - (M/K0 - 1)^(-1/2): {100*X['simple'].mean():.1f}%")
        L.append(f"   simulated: beta* > beta_L {100*ab.mean():.1f}%, = {100*eq.mean():.1f}%, < {100*be.mean():.1f}%")
        L.append(f"   predicted up: beta* > beta_L in {100*ab[pu].mean() if pu.any() else float('nan'):.1f}% of {int(pu.sum())}, "
                 f"beta* < beta_L in {100*be[pu].mean() if pu.any() else float('nan'):.1f}%; predicted down ({int((~pu).sum())}): "
                 f"beta* < beta_L in {100*be[~pu].mean() if (~pu).any() else float('nan'):.1f}%, > in "
                 f"{100*ab[~pu].mean() if (~pu).any() else float('nan'):.1f}%")
        ok = X["fk_ok"]; fa, fb = X["fk_above"], X["fk_below"]
        pr = X["pred_up_rbm"]
        L.append(f"   stochastic delay (eq. dk) for q: predicted up {int(pr.sum())}: beta*(K0) > beta_L {int((pr & ok & fa).sum())}, "
                 f"< {int((pr & ok & fb).sum())}; predicted down {int((~pr).sum())}: beta*(K0) < beta_L {int((~pr & ok & fb).sum())}, "
                 f"> {int((~pr & ok & fa).sum())}; q_rbm / A median {np.median(X['qr'] / X['A']):.3f}, max {np.max(X['qr'] / X['A']):.2f}")
        fd = ~pu
        if fd.any():
            L.append(f"   closed-form q > A (M/D/1 below saturation, fluid above) ({int(fd.sum())}): rho median {np.median(X['rho'][fd]):.2f} (range {X['rho'][fd].min():.2f}-"
                     f"{X['rho'][fd].max():.2f}); b/(cT) median {np.median(X['bcT'][fd]):.3f} (range {X['bcT'][fd].min():.3f}-"
                     f"{X['bcT'][fd].max():.3f}); q_closed/A median {np.median(X['qcf'][fd] / X['A'][fd]):.2f}, q_rbm/A median "
                     f"{np.median(X['qr'][fd] / X['A'][fd]):.2f}")
        L.append(f"   b/(cT) at beta_L: median {np.median(X['bcT']):.3f}, 90th pct {np.quantile(X['bcT'], .9):.3f}")
        for k, v in (("r_pu", int(pr.sum())), ("r_pu_ab", int((pr & ok & fa).sum())), ("r_pu_be", int((pr & ok & fb).sum())),
                     ("r_pd", int((~pr).sum())), ("r_pd_be", int((~pr & ok & fb).sum())), ("r_pd_ab", int((~pr & ok & fa).sum()))):
            tot[k] += v
        L.append(f"   at the fixed fleet K0 ({int(ok.sum())} configurations with the full split line at K0): predicted up "
                 f"{int((pu & ok).sum())}: beta*(K0) > beta_L {int((pu & ok & fa).sum())}, < {int((pu & ok & fb).sum())}; "
                 f"predicted down {int((~pu & ok).sum())}: beta*(K0) < beta_L {int((~pu & ok & fb).sum())}, > {int((~pu & ok & fa).sum())}")
        for k, v in (("fk_n", int(ok.sum())), ("fk_pu", int((pu & ok).sum())), ("fk_pu_ab", int((pu & ok & fa).sum())),
                     ("fk_pu_be", int((pu & ok & fb).sum())), ("fk_pd", int((~pu & ok).sum())),
                     ("fk_pd_be", int((~pu & ok & fb).sum())), ("fk_pd_ab", int((~pu & ok & fa).sum()))):
            tot[k] += v
        for k, v in (("n", n), ("pu", int(pu.sum())), ("pu_ab", int((pu & ab).sum())), ("pu_be", int((pu & be).sum())),
                     ("pd", int((~pu).sum())), ("pd_be", int((~pu & be).sum())), ("simple", int(X["simple"].sum())),
                     ("simple_ab", int((X["simple"] & ab).sum())), ("simple_be", int((X["simple"] & be).sum()))):
            tot[k] += v
    L.append(f"== all: {tot['n']} configurations; predicted up {tot['pu']} (beta* > beta_L in {tot['pu_ab']}, < in "
             f"{tot['pu_be']}); predicted down {tot['pd']} (beta* < beta_L in {tot['pd_be']}); simple condition holds in "
             f"{tot['simple']} (beta* > beta_L in {tot['simple_ab']}, < in {tot['simple_be']})")
    L.append(f"== all, fixed fleet K0: {tot['fk_n']} configurations; predicted up {tot['fk_pu']} (beta*(K0) > beta_L in "
             f"{tot['fk_pu_ab']}, < in {tot['fk_pu_be']}); predicted down {tot['fk_pd']} (beta*(K0) < beta_L in {tot['fk_pd_be']}, "
             f"> in {tot['fk_pd_ab']})")
    L.append(f"== all, stochastic q, fixed fleet K0: predicted up {tot['r_pu']} (beta*(K0) > beta_L in {tot['r_pu_ab']}, < in "
             f"{tot['r_pu_be']}); predicted down {tot['r_pd']} (beta*(K0) < beta_L in {tot['r_pd_be']}, > in {tot['r_pd_ab']})")
    open(os.path.join(HERE, "check_line_rule.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()

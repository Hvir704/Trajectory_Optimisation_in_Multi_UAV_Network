"""Post hoc (19 Dec 2026): one design for an uncertain channel. Uses the full simulated grids of tests 18 and 19 (every
grid point is simulated in every world), so no new simulation. Not a registered test.

For a design question with worlds W (channel parameter sets) and grid X of (beta, K):
  r_w(x) = J_w(x) / min_X J_w - 1                       regret of x if the channel is w
  nominal design      x_N = argmin J_N                  (designed for the nominal channel)
  minimax design      x_R = argmin_x max_w r_w(x)       (price of robustness = max_w r_w(x_R))
  corner design       x_C = argmin_x max_{w in C} r_w(x) for a set C of two worlds, scored on all of W
  worst-world design  x_H = argmin J_h for the harshest world h, scored on all of W
Two-stage (fleet now, split after the channel is known): for a fleet size K chosen without the channel, the split is
re-optimised in the actual world: r_w^2(K) = min_beta r_w(beta, K).
  nominal fleet       K_N (from x_N), split tuned:     max_w r_w^2(K_N)
  minimax fleet       K_2 = argmin_K max_w r_w^2(K):    max_w r_w^2(K_2)   (price of two-stage robustness)
  nominal split, fleet tuned in the actual world:      max_w min_K r_w(beta_N, K)
Noise control: the same analysis with worlds {F, F rep2} (test 18 F and its second shadowing realisation, same
channel), so any "price of robustness" there is simulation noise.
Theory checks (fixed K): each beta -> J_w(beta, K) unimodal on the grid; the minimax split at K lies between the
smallest and largest per-world optimal splits at K (Proposition R in DELIVERY_THEORY section 10aa).
  python twc/check_robust_design.py > twc/check_robust_design.txt
"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import heldout18_fading as t18
import heldout19_channels as t19


def regrets(cu):
    best = min(cu.values()); return {x: cu[x] / best - 1 for x in cu}


def argmin(d): return min(sorted(d), key=lambda x: (d[x], x))


def unimodal(seq):
    i = int(np.argmin(seq)); return all(np.diff(seq[:i + 1]) <= 0) and all(np.diff(seq[i:]) >= 0)


def analyse(name, mod, parts, worlds, corners, harsh):
    print(f"=== {name}: worlds {worlds}; corner sets {corners}; harshest world {harsh}")
    rows = []; uni = [0, 0]; between = [0, 0]; pr_vs_spread = []
    for part in parts:
        P = mod.PART[part]; sim, _ = mod.load_runs(P, os.path.join(HERE, f"{name}{part}_runs.csv"))
        keys = [k for k in sorted(sim[worlds[0]]) if all(k in sim[w] and len(sim[w][k]) == len(sim[worlds[0]][k])
                                                         for w in worlds)]
        for key in keys:
            J = {w: sim[w][key] for w in worlds}; R = {w: regrets(J[w]) for w in worlds}; X = sorted(J[worlds[0]])
            worst = lambda x, S=worlds: max(R[w][x] for w in S)
            xN = argmin(J["N"]); xR = min(X, key=lambda x: (worst(x), x)); xH = argmin(J[harsh])
            mean_d = {x: np.mean([R[w][x] for w in worlds]) for x in X}; xB = argmin(mean_d)
            rec = dict(part=part, planner=key[0], key=key, nominal=worst(xN), minimax=worst(xR), harsh=worst(xH),
                       bayes=worst(xB), bayes_mean=mean_d[xB], minimax_mean=mean_d[xR], nominal_mean=mean_d[xN],
                       xN=xN, xR=xR)
            r2 = lambda K, w: min(R[w][x] for x in X if x[1] == K)
            Ks_ = sorted({k for _, k in X}); K2 = min(Ks_, key=lambda K: (max(r2(K, w) for w in worlds), K))
            rec["fleetN_splittuned"] = max(r2(xN[1], w) for w in worlds)
            rec["fleet2_splittuned"] = max(r2(K2, w) for w in worlds)
            rec["splitN_fleettuned"] = max(min(R[w][x] for x in X if x[0] == xN[0]) for w in worlds)
            rec["K2_eq_KN"] = K2 == xN[1]
            for C in corners:
                xC = min(X, key=lambda x: (worst(x, C), x)); rec["corner_" + "+".join(C)] = worst(xC)
            rows.append(rec)
            Ks = sorted({k for _, k in X})
            for K in Ks:
                bs = sorted(b for b, k in X if k == K)
                if len(bs) < 3: continue
                opt = []
                for w in worlds:
                    seq = np.array([J[w][(b, K)] for b in bs]); uni[0] += unimodal(seq); uni[1] += 1
                    opt.append(bs[int(np.argmin(seq))])
                bR = min(bs, key=lambda b: (max(J[w][(b, K)] / min(J[w][(bb, K)] for bb in bs) - 1 for w in worlds), b))
                between[0] += min(opt) <= bR <= max(opt); between[1] += 1
            # spread of the per-world optimal splits at the minimax fleet size, against the price of robustness
            K = xR[1]; bs = sorted(b for b, k in X if k == K)
            opt = [min(bs, key=lambda b: J[w][(b, K)]) for w in worlds]
            pr_vs_spread.append((max(opt) - min(opt), rec["minimax"]))
    q = lambda a: f"median {np.median(a)*100:.2f}%, mean {np.mean(a)*100:.2f}%, max {np.max(a)*100:.1f}%"
    for pl in ("cyc", "cluster_patrol", None):
        rr = [r for r in rows if pl is None or r["planner"] == pl]
        print(f"-- planner {pl or 'all'} ({len(rr)} design questions); worst-case regret over all worlds:")
        for lab in ["nominal", "harsh", "bayes"] + ["corner_" + "+".join(C) for C in corners] + ["minimax"]:
            print(f"   {lab:22s} {q([r[lab] for r in rr])}")
        for lab in ("fleetN_splittuned", "fleet2_splittuned", "splitN_fleettuned"):
            print(f"   two-stage {lab:18s} {q([r[lab] for r in rr])}")
        print(f"   minimax fleet (split tuned) = nominal fleet in {np.mean([r['K2_eq_KN'] for r in rr])*100:.0f}%")
        print(f"   mean over worlds: nominal {np.mean([r['nominal_mean'] for r in rr])*100:.2f}%, "
              f"Bayes (min mean) {np.mean([r['bayes_mean'] for r in rr])*100:.2f}%, "
              f"minimax {np.mean([r['minimax_mean'] for r in rr])*100:.2f}%")
        fr = lambda t: np.mean([r["minimax"] <= t for r in rr]) * 100
        print(f"   minimax worst-case <= 0.5% in {fr(0.005):.0f}%, <= 1% in {fr(0.01):.0f}%, <= 2% in {fr(0.02):.0f}% "
              f"of questions; nominal worst-case <= 1% in {np.mean([r['nominal'] <= 0.01 for r in rr])*100:.0f}%")
        moveK = np.mean([r["xR"][1] != r["xN"][1] for r in rr]) * 100
        moveb = np.mean([r["xR"][0] != r["xN"][0] for r in rr]) * 100
        upb = np.mean([r["xR"][0] > r["xN"][0] for r in rr]) * 100; upK = np.mean([r["xR"][1] > r["xN"][1] for r in rr]) * 100
        print(f"   minimax vs nominal design: fleet size differs in {moveK:.0f}% (larger in {upK:.0f}%), split differs in "
              f"{moveb:.0f}% (larger in {upb:.0f}%)")
    print(f"-- theory checks: beta -> J_w(beta, K) unimodal on the grid in {uni[0]}/{uni[1]} ({uni[0]/uni[1]*100:.1f}%); "
          f"minimax split at fixed K between the per-world optima in {between[0]}/{between[1]} "
          f"({between[0]/between[1]*100:.1f}%)")
    s = np.array(pr_vs_spread)
    for lo, hi in ((0, 0.001), (0.001, 0.15), (0.15, 0.35), (0.35, 1)):
        m = (s[:, 0] >= lo) & (s[:, 0] < hi)
        if m.any(): print(f"   spread of per-world optimal splits at K_R in [{lo:.2f}, {hi:.2f}): {m.sum()} questions, "
                          f"price of robustness median {np.median(s[m, 1])*100:.2f}%, max {np.max(s[m, 1])*100:.2f}%")
    return rows


class _Rep:
    """Worlds F and F rep2 of test 18 (same channel, second shadowing realisation): noise control."""
    PART = t18.PART

    @staticmethod
    def load_runs(P, path):
        sim, col = t18.load_runs(P, path)
        rep, _ = t18.load_runs(P, path.replace("_runs.csv", "_runs_Frep2.csv"))
        return {"N": sim["F"], "F": sim["F"], "Frep2": rep["F"]}, col


if __name__ == "__main__":
    analyse("heldout19", t19, ["a", "b"], t19.WORLDS, [("N", "F10"), ("F3", "F10"), ("N", "R0")], "F10")
    analyse("heldout18", t18, ["a", "b"], t18.WORLDS, [("N", "F"), ("N", "FI")], "FI")
    print("=== NOISE CONTROL: the rows below use worlds F and F rep2 of test 18 (same channel); 'nominal' = design for F")
    analyse("heldout18", _Rep, ["a", "b"], ["N", "Frep2"], [("N", "Frep2")], "Frep2")

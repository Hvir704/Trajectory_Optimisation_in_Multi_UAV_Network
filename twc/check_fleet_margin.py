"""Post hoc (22 Dec 2026): fleet stability from the nominal run's own margins, without a power law (DELIVERY_THEORY 10an).
Proposition 14 assumes kappa0 ~ K^-p with 0 < p <= 1, which 39-41% of the paper-layout fits violate. Replace it by:
  J_c(K) = kappa0(K)/f_w(K) on a finite fleet set, kappa0 > 0 ARBITRARY, f_w(K) = A(K) - u_w(K) B(K) > 0,
  A = 1 - a(K), a = t_c K P_f/U, B = Lambda (1/K + t_c (P_h - P_f)/U), u_w = 1/C1 in channel w.
  K_N = nominal optimum, margin m(K) = ln[J_N(K)/J_N(K_N)] >= 0, shift s_w(K) = ln[f_w(K) f_N(K_N) / (f_N(K) f_w(K_N))].
  (1) ln[J_w(K)/J_w(K_N)] = m(K) - s_w(K), so K_N stays optimal iff s_w <= m on the grid, and the blind fleet's loss is
      exactly max_K (s_w(K) - m(K))^+ <= max_K s_w(K), the last bound free of kappa0;
  (2) if u_w does not depend on K, s_w(K) is monotone in u_w with the sign of B(K_N)/A(K_N) - B(K)/A(K), so K_N is optimal
      exactly on an interval of u; with t_c constant, B/A falls in K while a (2 + a (P_h - P_f)/P_f) < 1, and then a slower
      access link can only move the optimum up.
Part 1 checks (1)-(2) on random kappa0. Part 2 (tests 19-21, seen data) compares the predicted moves and losses of the
collection-optimal fleet at a fixed split with the simulated ones, in every faded world, and against two baselines:
"never moves" and the margin alone (does the smallest margin rank the moves as well as s - m does?).
  python twc/check_fleet_margin.py > twc/check_fleet_margin.txt"""
import math, os, sys, csv
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import channel_params as cp
from check_fleet_robust import model_terms

SOURCES = [("t19", "a", "heldout19a_runs.csv", None), ("t19", "b", "heldout19b_runs.csv", None),
           ("t20", "a", "heldout20a_runs.csv", 252), ("t20", "b", "heldout20b_runs.csv", 253)]
SOURCES += [("t21", "a", f"heldout21a_s{s}_runs.csv", s) for s in (254, 255, 256)]
SOURCES += [("t21", "b", f"heldout21b_s{s}_runs.csv", s) for s in (257, 258, 259)]


def auc(score, label):
    from scipy.stats import rankdata
    score = np.asarray(score, float); label = np.asarray(label, bool)
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0: return float("nan")
    return (rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def part1(n=20000):
    rng = np.random.default_rng(5); err = 0; sign_bad = 0; dir_bad = 0; ndir = 0; ninterval = 0; bad_int = 0
    for _ in range(n):
        Ks = np.arange(1, 1 + rng.integers(4, 10)); a1 = rng.uniform(0.005, 0.08); r = rng.uniform(0.1, 0.6); L = rng.uniform(0.02, 0.6)
        A = 1 - a1 * Ks; B = L * (1 / Ks + a1 * r)
        us = np.sort(rng.uniform(0.3, 2.5, 6)); ok = (A[:, None] - us[None, :] * B[:, None] > 0.02).all(axis=1)
        if ok.sum() < 3: continue
        Ks, A, B = Ks[ok], A[ok], B[ok]; kap = np.exp(rng.normal(0, 0.3, len(Ks))) * Ks ** (-rng.uniform(-0.3, 1))
        J = lambda u: kap / (A - u * B)
        i = int(np.argmin(J(us[0]))); m = np.log(J(us[0]) / J(us[0])[i]); opt = []
        for u in us:
            s = np.log((A - u * B) * (A[i] - us[0] * B[i]) / ((A - us[0] * B) * (A[i] - u * B[i])))
            err = max(err, abs(math.log(J(u)[i] / J(u).min()) - max(0.0, (s - m).max())))
            if u > us[0] and np.any(np.sign(s) * np.sign(B[i] / A[i] - B / A) < 0): sign_bad += 1
            opt.append(int(np.argmin(J(u))))
        st = [o == i for o in opt]; ninterval += 1
        if any(st[k] and not st[j] for j in range(len(st)) for k in range(j + 1, len(st))): bad_int += 1
        aK = a1 * Ks
        if (aK * (2 + aK * r) < 1).all():
            ndir += 1
            if any(opt[j + 1] < opt[j] for j in range(len(opt) - 1)): dir_bad += 1
    print(f"1. random kappa0 ({ninterval} models, 6 channels each): max |exact loss - max(s - m)^+| = {err:.1e}; wrong sign of s: "
          f"{sign_bad}; optimal set of u not an interval: {bad_int}; optimum moving down as u grows under the condition of (2): "
          f"{dir_bad} of {ndir}")


def main():
    t19._setup()
    from theory_v3 import field
    print(__doc__.split("\n")[0]); part1()
    rows = []; FC = {}
    for name, part, path, seed in SOURCES:
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        _, col = t19.load_runs(P, os.path.join(HERE, path))
        for inst in sorted(col["N"]):
            pl, lay, M, E, s, ga, Wt = inst
            if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
            p, F = FC[(lay, M, E, s)]; cN = col["N"][inst]
            for b in t19.BETAS:
                Ks = sorted(k for bb, k in cN if bb == b)
                if len(Ks) < 3: continue
                tN = {K: model_terms(p, F, K, cp.c1_model(None, b * Wt, ga, p, F, K)) for K in Ks}
                KN = min(Ks, key=lambda K: (cN[(b, K)], K))
                aa = [tN[K][1] for K in Ks]; cond = all(x * (2 + x * (p.Ph - p.Pf) / p.Pf) < 1 for x in aa)
                for w in t19.FADED:
                    cw = col[w][inst]
                    if not all((b, K) in cw for K in Ks): continue
                    fw = {K: model_terms(p, F, K, cp.c1_model(t19.CH[w], b * Wt, ga, p, F, K))[3] for K in Ks}
                    ok = [K for K in Ks if fw[K] > 0.05 and tN[K][3] > 0.05]
                    if KN not in ok or len(ok) < 3: continue
                    m = {K: math.log(cN[(b, K)] / cN[(b, KN)]) for K in ok}
                    sh = {K: math.log(fw[K] * tN[KN][3] / (tN[K][3] * fw[KN])) for K in ok}
                    pred = max(0.0, max(sh[K] - m[K] for K in ok)); Kp = min(ok, key=lambda K: (m[K] - sh[K], K))
                    Kw = min(ok, key=lambda K: (cw[(b, K)], K)); loss = math.log(cw[(b, KN)] / cw[(b, Kw)])
                    d_obs = {K: math.log(cw[(b, K)] / cN[(b, K)]) - math.log(cw[(b, KN)] / cN[(b, KN)]) for K in ok if K != KN}
                    rows.append(dict(part=part, pl=pl, w=w, KN=KN, Kp=Kp, Kw=Kw, pred=pred, loss=loss, maxs=max(sh.values()),
                                     mmin=min(m[K] for K in ok if K != KN), slack=max(sh[K] - m[K] for K in ok if K != KN),
                                     cond=cond, resid=np.median([abs(d_obs[K] + sh[K]) for K in d_obs]),
                                     shift=np.median([abs(d_obs[K]) for K in d_obs]),
                                     smed=np.median([abs(sh[K]) for K in d_obs])))
    print(f"\n2. tests 19-21, collection age at fixed split: {len(rows)} (instance, split, faded world) cases with f > 0.05")
    for part in ("a", "b"):
        for pl in t19.PLANNERS:
            R = [r for r in rows if r["part"] == part and r["pl"] == pl]
            mv = np.array([r["Kw"] != r["KN"] for r in R]); pm = np.array([r["Kp"] != r["KN"] for r in R])
            loss = np.array([r["loss"] for r in R]); pred = np.array([r["pred"] for r in R]); mx = np.array([r["maxs"] for r in R])
            up = [r["Kw"] > r["KN"] for r in R if r["Kw"] != r["KN"]]
            print(f"  {part} {pl:15s} {len(R)} cases: fleet moves {100*mv.mean():.1f}%, predicted to move {100*pm.mean():.1f}%; among predicted "
                  f"moves {100*mv[pm].mean() if pm.any() else float('nan'):.0f}% move; share of moves predicted {100*pm[mv].mean():.0f}%; "
                  f"moves upward {100*np.mean(up):.0f}%; condition of (2) holds in {100*np.mean([r['cond'] for r in R]):.0f}%")
            print(f"      loss of the nominal fleet: simulated mean {100*loss.mean():.2f}%, 95th pct {100*np.percentile(loss,95):.2f}%, max "
                  f"{100*loss.max():.2f}%; predicted mean {100*pred.mean():.3f}%, max {100*pred.max():.2f}%; kappa0-free bound max_K s: median "
                  f"{100*np.median(mx):.2f}%, max {100*mx.max():.2f}%; simulated loss within it in {100*np.mean(loss <= mx + 1e-12):.0f}%")
            print(f"      ranking of moves (AUC): s - m {auc([r['slack'] for r in R], mv):.2f}, margin alone {auc([-r['mmin'] for r in R], mv):.2f}, "
                  f"shift alone {auc([r['maxs'] for r in R], mv):.2f}; median smallest margin {100*np.median([r['mmin'] for r in R]):.2f}%; "
                  f"relative change between fleets, simulated median |.| {100*np.median([r['shift'] for r in R]):.2f}%, model "
                  f"{100*np.median([r['smed'] for r in R]):.2f}%, residual {100*np.median([r['resid'] for r in R]):.2f}%")
    print("\n   by world (all parts and planners): moves %, predicted %, median smallest margin of the moved cases / of the others")
    for w in t19.FADED:
        R = [r for r in rows if r["w"] == w]; mv = np.array([r["Kw"] != r["KN"] for r in R]); mm = np.array([r["mmin"] for r in R])
        print(f"   {w:3s} {100*mv.mean():5.1f} {100*np.mean([r['Kp'] != r['KN'] for r in R]):5.1f}   {100*np.median(mm[mv]):.2f}% / {100*np.median(mm[~mv]):.2f}%")
    with open(os.path.join(HERE, "check_fleet_margin_rows.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == "__main__":
    main()

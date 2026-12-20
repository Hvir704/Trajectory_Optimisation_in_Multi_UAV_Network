"""Check round TWC: independent recompute of tests 18 (G1-G6, P6), 19 (H1-H5), 20 (T1-T5) and 21 (T1-T5, S1, four-seed
intervals) from the runs CSVs, with an own loader (ck_load.py) and own regret / optimum / stability computations.
Choices of model-based methods (screen-10, Algorithm 1, coordinate descent, DRL) are read from the choices CSVs and
their regrets recomputed from the runs; BO-20 is taken from the choices CSV (random method). For tests 20-21 the
nominal-channel Algorithm 2 fleet is re-derived from the paper's description (model modules only: theory_v3,
theory_v35, delay_fade); the result is also given with the nominal-optimal fleet in its place.
  python twc/checks_twc/ck_t18_21.py > twc/checks_twc/ck_t18_21.txt"""
import os, sys, math
from collections import defaultdict
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from ck_load import load_worlds, argmin, regret, BETAS10, c1

PL = ("cyc", "cluster_patrol")


def qkey(r):
    return (r.planner, r.layout, r.M, r.Emax, r.seed, r.ga, r.Wt, r.gb, r.env)


def qconvex(v):
    i = 0
    while i + 1 < len(v) and v[i + 1] <= v[i]: i += 1
    while i + 1 < len(v) and v[i + 1] >= v[i]: i += 1
    return i == len(v) - 1


# ---------------------------------------------------------------- test 18
def t18(part):
    J, Jc, d = load_worlds(os.path.join(TWC, f"heldout18{part}_runs.csv"))
    ch = pd.read_csv(os.path.join(TWC, f"heldout18{part}_choices.csv"))
    out = [f"test 18{part}: worlds {sorted(J)}; questions per world {[len(J[w]) for w in sorted(J)]}; choices {len(ch)}"]
    bad = defaultdict(int); R = defaultdict(list)
    for r in ch.itertuples(index=False):
        q = qkey(r)
        for W in ("N", "F", "FI"):
            Jq = J[W][q]
            if argmin(Jq) != (getattr(r, f"{W}_opt_beta"), getattr(r, f"{W}_opt_K")): bad[f"opt_{W}"] += 1
            for m in ("screen10_eff", "coord", "alg1_eff", "drl0", "drl20", "optN"):
                x = (getattr(r, f"{W}_{m}_beta"), getattr(r, f"{W}_{m}_K")); g = regret(Jq, x)
                if abs(g - getattr(r, f"reg_{W}_{m}")) > 2e-6: bad[f"reg_{W}_{m}"] += 1
                R[(r.planner, W, m)].append(g)
            # optN computed myself: the nominal-world grid optimum used in W
            R[(r.planner, W, "optN_mine")].append(regret(Jq, argmin(J["N"][q])))
            R[(r.planner, W, "bo20")].append(getattr(r, f"reg_{W}_bo20"))
    out.append("  mismatches against the choices CSV: " + (", ".join(f"{k} {v}" for k, v in bad.items()) or "none"))
    for pl in PL:
        m = lambda W, k: np.mean(R[(pl, W, k)]); mx = lambda W, k: np.max(R[(pl, W, k)])
        for W in ("F", "FI"):
            G = [m(W, "screen10_eff") <= 0.003, m(W, "screen10_eff") <= m(W, "coord"), m(W, "screen10_eff") < m(W, "bo20"),
                 m(W, "optN_mine") <= 0.005 and mx(W, "optN_mine") <= 0.03]
            out.append(f"  {pl:14s} {W:2s}: G1-G4 " + " ".join("PASS" if g else "FAIL" for g in G) +
                       f"  (screen {100*m(W,'screen10_eff'):.3f}%, coord {100*m(W,'coord'):.3f}%, bo20 {100*m(W,'bo20'):.3f}%, "
                       f"optN mean {100*m(W,'optN_mine'):.2f}% max {100*mx(W,'optN_mine'):.1f}%)")
        G5 = [m("N", "screen10_eff") <= m("N", "drl20"), m("N", "alg1_eff") < m("N", "drl0")]
        out.append(f"  {pl:14s} N : G5a G5b " + " ".join("PASS" if g else "FAIL" for g in G5) +
                   f"  (screen {100*m('N','screen10_eff'):.3f}% vs drl20 {100*m('N','drl20'):.3f}%; alg1 {100*m('N','alg1_eff'):.3f}% vs drl0 {100*m('N','drl0'):.3f}%)")
    # G6 from the delay-model file; R_sim checked against the runs
    dm = pd.read_csv(os.path.join(TWC, f"heldout18{part}_delaymodel.csv"))
    errs = 0
    for r in dm.sample(min(500, len(dm)), random_state=1).itertuples(index=False):
        q = qkey(r); x = (r.beta, int(r.K))
        if abs((J[r.world][q][x] - Jc[r.world][q][x]) - r.R_sim) > 1e-6 * r.J or abs(J[r.world][q][x] - r.J) > 1e-6 * r.J: errs += 1
    out.append(f"  G6 input: R_sim = J - J_c from the runs in {500 - errs}/500 sampled rows")
    for W in ("F", "FI"):
        s = dm[(dm.world == W) & (dm.R_sim > 0.05 * dm.J)]
        e = abs(np.log(np.median(s.R_eff / s.R_sim))); n = abs(np.log(np.median(s.R_nom / s.R_sim)))
        out.append(f"  G6 {W}: effective {e:.3f} <= nominal {n:.3f}: {'PASS' if e <= n else 'FAIL'} (n={len(s)})")
    # P6 (world N): quasiconvex beta*(g_b)
    for pl in PL:
        ser = defaultdict(dict)
        for q, Jq in J["N"].items():
            if q[0] != pl or len({b for b, _ in Jq}) < 10: continue
            ser[q[:7] + (q[8],)][q[7]] = argmin(Jq)[0]
        v = [qconvex([d_[g] for g in sorted(d_)]) for d_ in ser.values() if len(d_) >= 3]
        out.append(f"  P6 {pl:14s}: {len(v)} series, quasiconvex {100*np.mean(v):.1f}% -> {'PASS' if np.mean(v) >= 0.95 else 'FAIL'}")
    return out


# ---------------------------------------------------------------- test 19
def t19(part):
    J, Jc, d = load_worlds(os.path.join(TWC, f"heldout19{part}_runs.csv"))
    ch = pd.read_csv(os.path.join(TWC, f"heldout19{part}_choices.csv"))
    worlds = ["F3", "F6", "F10", "R0", "U6", "IU"]
    out = [f"test 19{part}: worlds {sorted(J)}; questions {[len(J[w]) for w in sorted(J)]}; choices {len(ch)}"]
    bad = defaultdict(int); R = defaultdict(list)
    for r in ch.itertuples(index=False):
        q = qkey(r)
        for W in ["N"] + worlds:
            Jq = J[W][q]
            if argmin(Jq) != (getattr(r, f"{W}_opt_beta"), getattr(r, f"{W}_opt_K")): bad[f"opt_{W}"] += 1
            for m in ("screen10", "coord", "alg1"):
                g = regret(Jq, (getattr(r, f"{W}_{m}_beta"), getattr(r, f"{W}_{m}_K")))
                if abs(g - getattr(r, f"reg_{W}_{m}")) > 2e-6: bad[f"reg_{W}_{m}"] += 1
                R[(r.planner, W, m)].append(g)
            R[(r.planner, W, "bo20")].append(getattr(r, f"reg_{W}_bo20"))
            R[(r.planner, W, "optN")].append(regret(Jq, argmin(J["N"][q])))
        R[(r.planner, "H5")].append(argmin(J["IU"][q])[1] == argmin(J["F6"][q])[1])
    out.append("  mismatches against the choices CSV: " + (", ".join(f"{k} {v}" for k, v in bad.items()) or "none"))
    for pl in PL:
        m = lambda W, k: np.mean(R[(pl, W, k)])
        line = []
        for W in worlds:
            H = [m(W, "screen10") <= 0.003, m(W, "screen10") <= m(W, "coord"), m(W, "screen10") <= m(W, "bo20")]
            line.append(f"{W}:" + "".join("P" if h else "F" for h in H) + f"({100*m(W,'screen10'):.2f}/{100*m(W,'coord'):.2f}/{100*m(W,'bo20'):.2f})")
        out.append(f"  {pl:14s} H1-H3 per world (screen/coord/bo20 %): " + " ".join(line))
        h4 = m("F3", "optN"); h5 = np.mean(R[(pl, "H5")])
        out.append(f"  {pl:14s} H4 optN under F3 {100*h4:.2f}% >= 0.50%: {'PASS' if h4 >= 0.005 else 'FAIL'}; H5 fleet IU = F6 "
                   f"{100*h5:.0f}% >= 90%: {'PASS' if h5 >= 0.9 else 'FAIL'}; optN F3/F6/F10/R0/U6/IU "
                   + "/".join(f"{100*m(W,'optN'):.2f}" for W in worlds))
        out.append(f"  {pl:14s} screen-10 max over worlds of the mean regret {100*max(m(W,'screen10') for W in worlds + ['N']):.3f}%")
    return out


# ---------------------------------------------------------------- tests 20 and 21
_FC = {}
def screen_nominal(q, J, Jc, m=10):
    """Algorithm 2 in the nominal channel, written from the paper (Sec. design procedures)."""
    import theory_v35 as v35, delay_fade as df
    from theory_v3 import field
    import heldout19_channels as t19m          # side() only (field size of a layout)
    pl, lay, M, E, s, ga, Wt, gb, env = q
    if (lay, M, E, s) not in _FC: _FC[(lay, M, E, s)] = field(lay, M, E, t19m.side(lay), s)
    p, F = _FC[(lay, M, E, s)]
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    Ks = sorted(k for b, k in J if b == 0.9); Jh = {}
    for K in Ks:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        h = lambda b: min(Lam / (K * c1(b * Wt, ga)), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in BETAS10:
            if (b, K) not in J or b == 0.9: continue
            jc = Jc[(0.9, K)] * f(0.9) / f(b)
            Jh[(b, K)] = jc + df.penalty_fade(p, F, K, c1(b * Wt, ga), jc, (1 - b) * Wt, gb, env, fade=False)
    pts = {(0.9, k) for k in Ks} | set(sorted(Jh, key=lambda x: (Jh[x], x))[:m])
    return min(pts, key=lambda x: (J[x], x))


WORLDS = ["N", "F3", "F6", "F10", "R0", "U6", "IU"]; FADED = WORLDS[1:]


def two_stage(J, Jc, use_screen=True):
    res = {}
    for q in sorted(J["N"]):
        if not all(q in J[w] and len(J[w][q]) == len(J["N"][q]) for w in WORLDS): continue
        X = sorted(J["N"][q]); Ks = sorted({k for _, k in X})
        Rg = {w: {x: regret(J[w][q], x) for x in X} for w in WORLDS}
        bN, KN = argmin(J["N"][q])
        KA = screen_nominal(q, J["N"][q], Jc["N"][q])[1] if use_screen else KN
        t1 = [Rg[w][(min((b for b, k in X if k == KA), key=lambda b: (J[w][q][(b, KA)], b)), KA)] for w in FADED]
        P1 = min(max(Rg[w][x] for w in WORLDS) for x in X)
        r2 = lambda K, w: min(Rg[w][x] for x in X if x[1] == K)
        K2 = min(Ks, key=lambda K: (max(r2(K, w) for w in WORLDS), K))
        ff = max(r2(KN, w) for w in WORLDS); sf = max(min(Rg[w][x] for x in X if x[0] == bN) for w in WORLDS)
        res[q] = dict(t1=t1, P1=P1, K2eq=K2 == KN, ff=ff, sf=sf, KAeq=KA == KN)
    return res


def stability(Jc):
    out = {w: [0, 0] for w in FADED}
    inst = defaultdict(dict)
    for q, d_ in Jc["N"].items(): inst[q[:7]].update(d_)
    instw = {w: defaultdict(dict) for w in FADED}
    for w in FADED:
        for q, d_ in Jc[w].items(): instw[w][q[:7]].update(d_)
    for i, cN in inst.items():
        for b in BETAS10:
            Ks = sorted(k for bb, k in cN if bb == b)
            if len(Ks) < 3: continue
            KN = min(Ks, key=lambda K: (cN[(b, K)], K))
            for w in FADED:
                cw = instw[w].get(i, {})
                if not all((b, K) in cw for K in Ks): continue
                out[w][0] += min(Ks, key=lambda K: (cw[(b, K)], K)) == KN; out[w][1] += 1
    return out


def summarize(res, Jc, tag):
    out = []
    for pl in PL:
        rr = [res[k] for k in sorted(res) if k[0] == pl]
        if not rr: continue
        t1 = np.mean([x for r in rr for x in r["t1"]]); P1 = np.median([r["P1"] for r in rr])
        k2 = np.mean([r["K2eq"] for r in rr]); ff = np.mean([r["ff"] for r in rr]); sf = np.mean([r["sf"] for r in rr])
        out.append(f"  {tag} {pl:14s} T1 {100*t1:.2f}% {'PASS' if t1 <= 0.015 else 'FAIL'} (max {100*max(x for r in rr for x in r['t1']):.1f}%, "
                   f"KA=KN {100*np.mean([r['KAeq'] for r in rr]):.0f}%); T2 median {100*P1:.2f}% {'PASS' if P1 >= 0.01 else 'FAIL'}; "
                   f"T3 {100*k2:.0f}% {'PASS' if k2 >= 0.85 else 'FAIL'}; T4 {100*ff:.2f}% < {100*sf:.2f}% {'PASS' if ff < sf else 'FAIL'} (n={len(rr)})")
    st = stability(Jc)
    out.append(f"  {tag} T5: " + ", ".join(f"{w} {a}/{n} ({100*a/max(n,1):.0f}%) {'PASS' if n and a/n >= 0.6 else 'FAIL'}" for w, (a, n) in st.items()))
    return out


def merge(dicts):
    J = defaultdict(lambda: defaultdict(dict))
    for D in dicts:
        for w in D:
            for q in D[w]: J[w][q].update(D[w][q])
    return J


def t20_21():
    out = []; per_seed = defaultdict(dict)
    for part, seed20, seeds21 in (("a", 252, (254, 255, 256)), ("b", 253, (257, 258, 259))):
        J, Jc, d = load_worlds(os.path.join(TWC, f"heldout20{part}_runs.csv"))
        res = two_stage(J, Jc); out += [f"test 20{part}:"] + summarize(res, Jc, "t20" + part)
        res_n = two_stage(J, Jc, use_screen=False)
        out.append(f"  (with the nominal-optimal fleet in place of Algorithm 2's: T1 " +
                   ", ".join(f"{pl} {100*np.mean([x for k, r in res_n.items() if k[0]==pl for x in r['t1']]):.2f}%" for pl in PL) + ")")
        per_seed[part][seed20] = res
        JJ = []; JC = []
        for s in seeds21:
            Js, Jcs, ds = load_worlds(os.path.join(TWC, f"heldout21{part}_s{s}_runs.csv"))
            r_s = two_stage(Js, Jcs); per_seed[part][s] = r_s; JJ.append(Js); JC.append(Jcs)
            out.append(f"  t21{part} seed {s}: " + "; ".join(
                f"{pl} T1 {100*np.mean([x for k, r in r_s.items() if k[0]==pl for x in r['t1']]):.2f}%" for pl in PL))
        Jm, Jcm = merge(JJ), merge(JC)
        res21 = {k: v for s in seeds21 for k, v in per_seed[part][s].items()}
        out += [f"test 21{part} (pooled seeds {seeds21}):"] + summarize(res21, Jcm, "t21" + part)
        S1 = {pl: all(np.mean([x for k, r in per_seed[part][s].items() if k[0] == pl for x in r["t1"]]) <= 0.015 for s in seeds21) for pl in PL}
        out.append(f"  t21{part} S1 (T1 bar in each seed): " + ", ".join(f"{pl} {'PASS' if v else 'FAIL'}" for pl, v in S1.items()))
        # four-field means and t-intervals (test 20 seed + three test-21 seeds)
        for pl in PL:
            for name, fn in (("T1", lambda rr: np.mean([x for r in rr for x in r["t1"]])), ("T2", lambda rr: np.median([r["P1"] for r in rr]))):
                vals = [fn([r for k, r in per_seed[part][s].items() if k[0] == pl]) for s in (seed20,) + seeds21]
                m = np.mean(vals); hw = stats.t.ppf(0.975, len(vals) - 1) * np.std(vals, ddof=1) / math.sqrt(len(vals))
                out.append(f"  four fields {part} {pl:14s} {name}: " + " ".join(f"{100*v:.2f}" for v in vals) + f" -> {100*m:.2f} +- {100*hw:.2f}%")
        # T5 for test 21, collection stability at F10 per seed
    return out


if __name__ == "__main__":
    for part in ("a", "b"): print("\n".join(t18(part)), flush=True)
    for part in ("a", "b"): print("\n".join(t19(part)), flush=True)
    print("\n".join(t20_21()), flush=True)

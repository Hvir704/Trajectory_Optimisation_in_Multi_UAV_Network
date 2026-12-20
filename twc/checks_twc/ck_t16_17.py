"""Check round TWC: independent recompute of test 16 (S1-S6) and test 17 (A1, A2, V1-V3) from the runs CSVs.
Own loader (ck_load.py), own grid optimum, own coordinate descent and own TVT design; Algorithm 1's and screen-10's
choices are read from the choices CSV and their regrets recomputed; screen-10 is re-derived from the paper's
description of Algorithm 2 on a random sample of questions (model modules theory_v3/theory_v35/split_rule_v5 only).
BO-20 regrets are taken from the choices CSV (random method, not re-run).
  python twc/checks_twc/ck_t16_17.py [screen_sample_every]  > twc/checks_twc/ck_t16_17.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from ck_load import load_sim1, argmin, regret, BETAS10, c1

PART16 = {"a": dict(gas=[1e8, 1e9], seeds=[236, 237, 238, 239, 240]), "b": dict(gas=[1e7, 1e8, 1e9], seeds=[241, 242, 243, 244, 245])}
WTS = [2e5, 1e6]


def coord(J):
    seen = set(); b = 0.7; k = None
    kline = lambda b: sorted(x for bb, x in J if bb == b); bline = lambda k: sorted(x for x, kk in J if kk == k)
    for _ in range(100):
        ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: (J[(b, x)], x))
        bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: (J[(x, k2)], x))
        if (b2, k2) == (b, k): break
        b, k = b2, k2
    return (b, k), len(seen)


_FC = {}


def side(lay):
    # field side as in the test code's side(): read from the registered design (12.6 km synthetic, Chicago from json)
    import heldout19_channels as t19
    return t19.side(lay)


def screen_alg2(q, J, Jc, m=10):
    import theory_v35 as v35, split_rule_v5 as r5
    from theory_v3 import field
    pl, lay, M, E, s, ga, Wt, gb, env = q
    if (lay, M, E, s) not in _FC: _FC[(lay, M, E, s)] = field(lay, M, E, side(lay), s)
    p, F = _FC[(lay, M, E, s)]
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    Ks = sorted(k for b, k in J if b == 0.9); line = {(0.9, k) for k in Ks}; Jh = {}
    for K in Ks:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        h = lambda b: min(Lam / (K * c1(b * Wt, ga)), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in BETAS10:
            if (b, K) not in J or b == 0.9: continue
            jc = Jc[(0.9, K)] * f(0.9) / f(b)
            Jh[(b, K)] = jc + r5.penalty(p, F, K, c1(b * Wt, ga), jc, (1 - b) * Wt, gb, env)
    S = sorted(Jh, key=lambda x: (Jh[x], x))[:m]
    pts = line | set(S)
    return min(pts, key=lambda x: (J[x], x)), len(pts)


def t16(part, sample_every):
    P = PART16[part]
    J, Jc, miss = load_sim1(os.path.join(TWC, f"heldout16{part}_runs.csv"), P["gas"], WTS)
    ch = pd.read_csv(os.path.join(TWC, f"heldout16{part}_choices.csv"))
    out = [f"test 16{part}: {len(J)} questions loaded (unmatched relay rows {miss}); choices rows {len(ch)}"]
    rng = np.random.default_rng(20261220)
    bad = defaultdict(int); res = defaultdict(lambda: defaultdict(list)); scr_cmp = []
    for r in ch.itertuples(index=False):
        q = (r.planner, r.layout, r.M, r.Emax, r.seed, r.ga, r.Wt, r.gb, r.env)
        Jq = J[q]
        if len({b for b, _ in Jq}) < 10: bad["incomplete"] += 1; continue
        opt = argmin(Jq)
        if opt != (r.beta_star, r.K_star): bad["opt"] += 1
        for m in ("alg1", "screen10", "coord"):
            x = (getattr(r, f"beta_{m}"), getattr(r, f"K_{m}")); g = regret(Jq, x)
            if abs(g - getattr(r, f"reg_{m}")) > 2e-6: bad[f"reg_{m}"] += 1
            res[r.planner][m].append(g)
        cx, cr = coord(Jq)
        if abs(regret(Jq, cx) - r.reg_coord) > 2e-6 or cr != r.runs_coord: bad["coord_mine"] += 1
        res[r.planner]["coord_runs"].append(cr)
        res[r.planner]["screen10_runs"].append(r.runs_screen10)
        k0 = min((k for b, k in Jq if b == 0.9), key=lambda k: (Jc[q][(0.9, k)], k))
        if abs(regret(Jq, (0.9, k0)) - r.reg_tvt) > 2e-6: bad["tvt_mine"] += 1
        res[r.planner]["bo20"].append(r.reg_bo20)
        if sample_every and rng.random() < 1.0 / sample_every:
            sx, sn = screen_alg2(q, Jq, Jc[q])
            scr_cmp.append((sx == (r.beta_screen10, r.K_screen10), sn == r.runs_screen10, regret(Jq, sx) - r.reg_screen10))
    out.append("mismatches against the choices CSV: " + (", ".join(f"{k} {v}" for k, v in bad.items()) or "none"))
    if scr_cmp:
        a = np.array(scr_cmp, dtype=float)
        out.append(f"Algorithm 2 re-derived from the paper on {len(a)} sampled questions: same point {int(a[:,0].sum())}, "
                   f"same runs {int(a[:,1].sum())}, max |regret diff| {np.abs(a[:,2]).max():.2e}")
    for pl in ("cyc", "cluster_patrol"):
        R = {m: np.array(v) for m, v in res[pl].items()}
        mean = lambda m: R[m].mean(); mx = lambda m: R[m].max()
        V = [mean("screen10") <= 0.003, mean("screen10") <= mean("coord"), mx("screen10") < mx("coord"),
             R["screen10_runs"].mean() <= 0.8 * R["coord_runs"].mean(), mean("coord") < mean("alg1"), mean("screen10") < mean("bo20")]
        out.append(f"  {pl:14s} n={len(R['screen10'])}: screen10 mean {100*mean('screen10'):.3f}% max {100*mx('screen10'):.2f}% runs "
                   f"{R['screen10_runs'].mean():.2f}; coord mean {100*mean('coord'):.3f}% max {100*mx('coord'):.2f}% runs "
                   f"{R['coord_runs'].mean():.2f}; alg1 mean {100*mean('alg1'):.3f}% max {100*mx('alg1'):.2f}%; bo20 mean {100*mean('bo20'):.3f}%")
        out.append(f"  {pl:14s} S1-S6: " + " ".join("PASS" if v else "FAIL" for v in V))
    return out, J


def t17(part):
    seeds = {"a": None, "b": None}
    gas = [1e8, 1e9] if part == "a" else [1e7, 1e8, 1e9]
    J1, Jc1, m1 = load_sim1(os.path.join(TWC, f"heldout17{part}_runs_sim1.csv"), gas, WTS)
    J2, Jc2, m2 = load_sim1(os.path.join(TWC, f"heldout17{part}_runs_sim2.csv"), gas, WTS)
    d1 = pd.read_csv(os.path.join(TWC, f"heldout17{part}_runs_sim1.csv")); d2 = pd.read_csv(os.path.join(TWC, f"heldout17{part}_runs_sim2.csv"))
    out = [f"test 17{part}: sim1 {len(d1)} rows, sim2 {len(d2)} rows; questions {len(J1)} / {len(J2)}"]
    key = ["planner", "layout", "M", "Emax", "K", "seed", "C1", "mode", "Wb", "snr1km_db", "env"]
    a = d1.copy(); b = d2.copy()
    for x in (a, b):
        x["C1"] = x["C1"].round(1); x["Wb"] = x["Wb"].fillna(-1); x["snr1km_db"] = x["snr1km_db"].fillna(-999); x["env"] = x["env"].fillna("")
    m = a.merge(b, on=key, suffixes=("_1", "_2"), how="outer", indicator=True)
    out.append(f"  row matching: {m['_merge'].value_counts().to_dict()}")
    m = m[m["_merge"] == "both"]
    rel = (m["J_del_1"] / m["J_del_2"] - 1).abs()
    for mode in ("collect", "carry", "relay"):
        s = rel[m["mode"] == mode]
        out.append(f"  {mode:8s}: max |J1/J2-1| {s.max():.3e}, median {s.median():.3e} (n={len(s)})")
    s = rel[m["mode"] == "relay"]
    out.append(f"  A1 (collect, carry to 1e-9): {'PASS' if rel[m['mode'].isin(['collect','carry'])].max() <= 1e-9 else 'FAIL'}; "
               f"A2 (relay max <= 1%, median <= 0.1%): {'PASS' if (s.max() <= 0.01 and s.median() <= 0.001) else 'FAIL'}")
    # V3: under SIM2, regret of simulator 1's optimum
    for pl in ("cyc", "cluster_patrol"):
        qs = sorted(q for q in J1 if q[0] == pl and q in J2)
        r = np.array([regret(J2[q], argmin(J1[q])) for q in qs])
        out.append(f"  {pl:14s} V3a: sim1 optimum under SIM2 mean {100*r.mean():.3f}% max {100*r.max():.3f}% exact {100*np.mean(r==0):.1f}% (n={len(r)})")
        ch = pd.read_csv(os.path.join(TWC, f"heldout17{part}_sim1_score16.txt.choices.csv"))
        ch = ch[ch.planner == pl]
        r2 = []
        for c in ch.itertuples(index=False):
            q = (c.planner, c.layout, c.M, c.Emax, c.seed, c.ga, c.Wt, c.gb, c.env)
            r2.append(regret(J2[q], (c.beta_screen10, c.K_screen10)))
        r2 = np.array(r2)
        out.append(f"  {pl:14s} V3b: sim1 screen-10 choice under SIM2 mean {100*r2.mean():.3f}% max {100*r2.max():.2f}% (n={len(r2)}); "
                   f"V3 {'PASS' if (r.mean() <= 0.001 and r2.mean() <= 0.003) else 'FAIL'}")
        for sim, JJ, tag in ((1, J1, "sim1"), (2, J2, "sim2")):
            chs = pd.read_csv(os.path.join(TWC, f"heldout17{part}_{tag}_score16.txt.choices.csv")); chs = chs[chs.planner == pl]
            R = defaultdict(list)
            for c in chs.itertuples(index=False):
                q = (c.planner, c.layout, c.M, c.Emax, c.seed, c.ga, c.Wt, c.gb, c.env); Jq = JJ[q]
                if argmin(Jq) != (c.beta_star, c.K_star): R["optmis"].append(1)
                for mth in ("alg1", "screen10", "coord"):
                    R[mth].append(regret(Jq, (getattr(c, f"beta_{mth}"), getattr(c, f"K_{mth}"))))
                cx, cr = coord(Jq); R["coord_mine"].append(regret(Jq, cx)); R["cr"].append(cr); R["sr"].append(c.runs_screen10)
                R["bo20"].append(c.reg_bo20)
            A = {k: np.array(v) for k, v in R.items()}
            S = [A["screen10"].mean() <= 0.003, A["screen10"].mean() <= A["coord_mine"].mean(), A["screen10"].max() < A["coord_mine"].max(),
                 A["sr"].mean() <= 0.8 * A["cr"].mean(), A["coord_mine"].mean() < A["alg1"].mean(), A["screen10"].mean() < A["bo20"].mean()]
            out.append(f"     {tag}: S1-S6 " + " ".join("PASS" if v else "FAIL" for v in S) +
                       f"  (screen10 {100*A['screen10'].mean():.3f}%, coord {100*A['coord_mine'].mean():.3f}%, alg1 {100*A['alg1'].mean():.3f}%,"
                       f" bo20 {100*A['bo20'].mean():.3f}%; opt mismatches {len(R['optmis'])}; coord(choices) vs mine max diff "
                       f"{np.abs(A['coord']-A['coord_mine']).max():.1e})")
    return out


if __name__ == "__main__":
    every = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    for part in ("a", "b"):
        o, _ = t16(part, every); print("\n".join(o), flush=True)
    for part in ("a", "b"):
        print("\n".join(t17(part)), flush=True)

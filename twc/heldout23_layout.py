"""TWC held-out test 23: a second measured layout (151 highway detectors, Los Angeles). Protocol: twc/HELDOUT23_LAYOUT.md.
Test 19b's design with the layout, inventory (same rule) and seed replaced. The registered scorers of tests 19, 20 and 22 run unchanged with their
bars (H1-H5, T1-T5, E1-E5); N1-N4 below register the post hoc findings of DELIVERY_THEORY 10aq.
  python twc/heldout23_layout.py run --procs 2      (resumable; test 22's runner: seven channels and six effective-rate worlds)
  python twc/heldout23_layout.py score --procs 2    (heldout23_{t19,t20,t22,new}_score.txt and _choices.csv)
  python twc/heldout23_layout.py dev                (N1-N4 on the SEEN runs of test 22 a, b; and N1 on tests 19-21)
  python twc/heldout23_layout.py smoke              (crash check on this layout at the used seed 1: prints row counts and finiteness only)"""
import math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import numpy as np
import heldout19_channels as t19, heldout20_twostage as t20, heldout22_effrate as t22, channel_params as cp
from check_rate_reading import convex_fit

SEED = 262; CELL = ("real:metr_la", 151, 3.04e6); BARS = dict(N2=0.4, N3=0.0075, N4=0.05)
f_ = lambda x: os.path.join(HERE, "heldout23_" + x)
t19.PART["c"] = dict(t19.PART["b"], SEEDS=[SEED], CELLS=[CELL], KGRID={CELL: list(range(1, 10))})
t20.SEEDS["c"] = t22.SEEDS["c"] = SEED
_f19, _f20, _p22 = t19.files, t20.files, t22.path
t19.files = lambda part: (f_("runs.csv"), f_("t19_score.txt"), f_("t19_choices.csv")) if part == "c" else _f19(part)
t20.files = lambda part, replay=False: (f_("runs.csv"), f_("t20_score.txt")) if part == "c" else _f20(part, replay)
t22.path = lambda part, what: (f_("runs.csv") if what == "runs.csv" else f_("t22_" + what)) if part == "c" else _p22(part, what)


def surface(p, F, c, cu, Wt, ga, gb, env, ch):
    """the model surface that Algorithm 2 ranks by (heldout19_channels.screen, same formulas)"""
    import theory_v35 as v35
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; Jh = {}
    for K in sorted(k for b, k in cu if b == 0.9):
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]) / p.v
        C = {b: cp.c1_model(ch, b * Wt, ga, p, F, K) for b in t19.BETAS}; h = lambda b: min(Lam / (K * C[b]), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in t19.BETAS:
            if (b, K) in cu: Jc = c[(0.9, K)] * f(0.9) / f(b); Jh[(b, K)] = Jc + t19._pen(ch, p, F, K, C[b], Jc, (1 - b) * Wt, gb, env)
    return Jh


def _anch(task):
    t19._setup(); key, cu, c = task; pl, lay, M, E, s, ga, Wt, gb, env = key; p, F = t22.fld(lay, M, E, s); out = {}
    for w in t19.FADED:
        Jh = surface(p, F, c[w], cu[w], Wt, ga, gb, env, t19.CH[w]); s9 = {q for q in cu[w] if q[0] == 0.9}
        S = s9 | set([q for q in sorted(Jh, key=lambda q: (Jh[q], q)) if q not in s9][:10]); qs = min(S, key=lambda q: (cu[w][q], q))
        assert qs == t19.screen(p, F, cu[w], c[w], Wt, ga, gb, env, t19.CH[w])[0]
        b = min(cu[w].values()); out[w] = (cu[w][min(Jh, key=lambda q: (Jh[q], q))] / b - 1, cu[w][qs] / b - 1)
    return key, out


def new_verdicts(sim, col, out, procs, head, effrate=True):
    t19._setup(); L = [head]; V = []; n1 = lambda x: round(1 / x, 12); pick = lambda D: min(D, key=lambda q: (D[q], q))
    if effrate:
        from multiprocessing import Pool
        T = [(k, {w: sim[w][k] for w in t19.FADED}, {w: col[w][k[:7]] for w in t19.FADED}) for k in sorted(sim["N"])]
        with Pool(procs) as pool: AN = dict(pool.imap_unordered(_anch, T, chunksize=2))
    def verdict(n, pl, ok, txt): V.append(bool(ok)); L.append(f"   {n} {'PASS' if ok else 'FAIL'}  {pl:15s} {txt}")
    for pl in t19.PLANNERS:
        I = [i for i in sorted(col["N"]) if i[0] == pl]; S = {}; EPS = {w: [] for w in t19.FADED}; pool_ = defaultdict(dict); U = {}
        def uw(w, i, b, K):
            k = (w, round(b * i[6], 1), i[5], K if w == "IU" else 0, i[4])
            if k not in U: p, F = t22.fld(*i[1:5]); U[k] = 1 / cp.c1_model(t19.CH[w], b * i[6], i[5], p, F, K)
            return U[k]
        for i in I:
            for K in sorted({q[1] for q in col["N"][i]}):
                q = sorted(x for x in col["N"][i] if x[1] == K); f = convex_fit([uw("N", i, b, K) for b, _ in q], [col["N"][i][x] for x in q])
                for b, _ in q: pool_[(i[4], K)][(round(b * i[6], 1), i[5])] = (uw("N", i, b, K), col["N"][i][(b, K)])
                P = {w: dict(zip(q, f([uw(w, i, b, K) for b, _ in q]))) for w in t19.WORLDS}; S.update({(i, x): P["N"][x] for x in q}); lo = min(P["N"].values())
                if effrate:
                    for w in t19.FADED:
                        lw = min(P[w].values())
                        for x in q:
                            if P[w][x] < 1.5 * lw: EPS[w].append([math.log(col["N"][i][x] / P["N"][x]), math.log(col[w][i][x] / P[w][x]), math.log(col["E:" + w][i][x] / P[w][x])])
        R = []
        for k in sorted(sim["N"]):
            if k[0] != pl: continue
            JN = sim["N"][k]; cN = col["N"][k[:7]]; qN = pick(JN); q0 = pick({q: S[(k[:7], q)] + JN[q] - cN[q] for q in JN})
            for w in t19.FADED: b = min(sim[w][k].values()); R.append((sim[w][k][qN] / b - 1, sim[w][k][q0] / b - 1))
        a = 100 * np.array(R); L.append(f"== {pl}: {len(a)} (question, channel) pairs")
        verdict("N1", pl, a[:, 1].mean() < a[:, 0].mean(), f"nominal collection curves replaced by their increasing convex fits, no channel knowledge: mean regret {a[:,1].mean():.2f}% < nominal design {a[:,0].mean():.2f}%")
        left = []
        for d in pool_.values(): x = np.array(list(d.values())); left.append(np.log(x[:, 1] / convex_fit(x[:, 0], x[:, 1])(x[:, 0])).std())
        tot = [np.log([v for _, v in d.values()]).std() for d in pool_.values()]
        if effrate:
            r = {w: np.corrcoef(np.array(EPS[w]).T)[1, [0, 2]] for w in t19.FADED}; e = np.vstack([np.array(EPS[w]) for w in t19.FADED]); g = np.corrcoef(e.T)[1, [0, 2]]; n = sum(v[1] > v[0] for v in r.values())
            verdict("N2", pl, g[1] >= BARS["N2"] and n >= 5, f"fine structure: correlation with the channel's {g[1]:.2f} for the effective-rate run (>= {BARS['N2']}), {g[0]:.2f} for the nominal run; higher for the effective-rate run in {n} of 6 (>= 5): "
                    + "; ".join(f"{w} {v[1]:.2f}/{v[0]:.2f}" for w, v in r.items()) + f"; sd nominal/channel/effective-rate {100*e[:,0].std():.2f}/{100*e[:,1].std():.2f}/{100*e[:,2].std():.2f}%")
            m = 100 * np.array([AN[k][w] for k in AN if k[0] == pl for w in t19.FADED])
            verdict("N3", pl, m[:, 0].mean() >= 100 * BARS["N3"] and m[:, 0].mean() > m[:, 1].mean(), f"choosing by the model surface without simulating its choice: mean regret {m[:,0].mean():.2f}% >= {100*BARS['N3']:.2f}%, and above Algorithm 2 (same surface, ten best simulated) {m[:,1].mean():.2f}%")
        verdict("N4", pl, np.median(left) <= BARS["N4"], f"nominal J_c at fixed fleet size as one increasing convex curve of 1/C1: median sd left {100*np.median(left):.2f}% <= {100*BARS['N4']:.0f}% (of {100*np.median(tot):.1f}%)")
    L.append(f"verdicts: {sum(V)}/{len(V)} pass"); print("\n".join(L), flush=True)
    if out: open(out, "w").write("\n".join(L) + "\n")
    return L


def edge(sim, col):
    n = defaultdict(lambda: [0, 0])
    for w in t19.WORLDS:
        for k, J in sim[w].items(): q = min(J, key=lambda x: (J[x], x)); n[(k[0], w)][0] += q[1] in (1, 9); n[(k[0], w)][1] += 1
    return "optimum at the end of the fleet grid (reported): " + "; ".join(f"{a} {b} {x}/{y}" for (a, b), (x, y) in sorted(n.items()))


if __name__ == "__main__":
    cmd = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2; P = t22.P_of("c", SEED)
    if cmd == "count": print(len(t22.jobs(P)), "simulations")
    elif cmd == "run": t22.run("c", procs)
    elif cmd == "smoke":
        for w in ("N", "IU", "E:F10"):
            for pl in t19.PLANNERS:
                for K in (1, 9):
                    j = next(x for x in t22.jobs(P) if x[0] == w and x[1] == pl and x[5] == K); r = t22.work(j[:6] + (1,) + j[7:]); print(w, pl, K, len(r), "rows, all finite:", all(math.isfinite(x["J_del"]) and x["J_del"] > 0 for x in r))
    elif cmd == "score":
        t19.score("c", procs); t20.score("c", procs); t22.score("c"); sim, col = t19.load_runs(P, f_("runs.csv"))
        L = new_verdicts(sim, col, None, procs, f"TWC held-out test 23, new verdicts N1-N4 (seed {SEED}; {CELL})"); open(f_("new_score.txt"), "w").write("\n".join(L + [edge(sim, col)]) + "\n"); print(edge(sim, col))
    elif cmd == "dev":
        out = []
        for part, s in (("a", 260), ("b", 261)):
            sim, col = t19.load_runs(t22.P_of(part, s), os.path.join(HERE, f"heldout22{part}_runs.csv")); out += new_verdicts(sim, col, None, procs, f"DEV, SEEN runs of test 22{part}")
        from check_rate_reading import SRC
        for name, part, path, seed in SRC:
            if name == "t22": continue
            Q = dict(t19.PART[part]); Q["SEEDS"] = [seed] if seed else Q["SEEDS"]; sim, col = t19.load_runs(Q, os.path.join(HERE, path)); out += new_verdicts(sim, col, None, procs, f"DEV, SEEN runs {path} (no effective-rate runs in this file: N1 and N4 only)", False)
        open(os.path.join(HERE, "dev_t23.txt"), "w").write("\n".join(out) + "\n")

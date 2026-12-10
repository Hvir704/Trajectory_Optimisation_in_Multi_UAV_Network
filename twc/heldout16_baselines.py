"""TWC held-out test 16: model-screened simulation against simulation-based search baselines at a matched simulation
budget, and against Algorithm 1 (rule v6). Protocol: twc/HELDOUT16_BASELINES.md.
Part a: test 14's synthetic design (full-duplex relay only), seeds 236-240.  Part b: test 15's Chicago design, seeds
241-245.
  python twc/heldout16_baselines.py count a|b
  python twc/heldout16_baselines.py run a|b --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout16_baselines.py score a|b --procs N    (spawn-safe)
  python twc/heldout16_baselines.py dryrun a|b --runs SEEN.csv --every N --procs P   (code check on seen data, a random
      1/N of the design questions, seed 16; writes dry_run_t16<part>.txt only)
Cost of a method = number of distinct (split, fleet size) grid points it simulates for one design question
(instance, g_a, W_t, g_b, backhaul model). One simulation gives the collection age and, by replaying its trace through
the backhaul model, the GS-side age at that point; search methods read the values of the runs file, which are what the
simulator returns there. Regret is against the grid optimum (exhaustive search)."""
import csv, json, math, os, sys, time, zlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WTS = [2e5, 1e6]
PART = {
    "a": dict(SEEDS=[236, 237, 238, 239, 240], GAS=[1e8, 1e9], GBS=[1e4, 1e6, 1e8, 1e10], ENVS=["fs"],
              CELLS=[("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
                     ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)],
              KGRID={("paper", 100, 1.5e6): list(range(2, 9)), ("ring", 100, 1.5e6): list(range(1, 9)),
                     ("core", 100, 1.5e6): list(range(2, 19)), ("paper", 200, 3e6): list(range(4, 15)),
                     ("ring", 200, 3e6): list(range(3, 13)),
                     ("core", 200, 3e6): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}),
    "b": dict(SEEDS=[241, 242, 243, 244, 245], GAS=[1e7, 1e8, 1e9], GBS=[1e6, 1e7, 1e8, 1e10], ENVS=["fs", "urban"],
              CELLS=[("real:chicago_aot", 93, 3.46e6), ("real:chicago_aot", 93, 6.53e6), ("real:chicago_aot", 93, 12.67e6)],
              KGRID={("real:chicago_aot", 93, 3.46e6): list(range(1, 10)), ("real:chicago_aot", 93, 6.53e6): list(range(2, 14)),
                     ("real:chicago_aot", 93, 12.67e6): list(range(6, 21)) + [22, 24, 26]}),
}
SCREEN_M = (5, 10)
BO_N = (20, 40)
RANDOM_N = 40


def files(part):
    return (os.path.join(HERE, f"heldout16{part}_runs.csv"), os.path.join(HERE, f"heldout16{part}_score.txt"),
            os.path.join(HERE, f"heldout16{part}_choices.csv"))


def side(lay):
    if lay.startswith("real:"):
        return float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"])
    return 12600.0


def c1_of(Wt, beta, ga): Wa = beta * Wt; return Wa * math.log2(1 + ga / Wa)


def c1_groups(P):
    g = {}
    for ga in P["GAS"]:
        for Wt in WTS:
            for b in BETAS:
                Wb = (1 - b) * Wt
                g.setdefault(round(c1_of(Wt, b, ga), 1), set()).update(
                    (round(Wb, 1), round(10 * math.log10(gb / Wb), 3), env) for gb in P["GBS"] for env in P["ENVS"])
    return {k: sorted(v) for k, v in g.items()}


def jobs(P, extra=None):
    out = []
    for pl in PLANNERS:
        for C1, bhs in sorted(c1_groups(P).items()):
            for lay, M, E in P["CELLS"]:
                for s in P["SEEDS"]:
                    ks = P["KGRID"][(lay, M, E)] if extra is None else extra.get((pl, lay, M, E, s), [])
                    for K in ks: out.append((pl, lay, M, E, K, s, C1, tuple(bhs)))
    return out


def done_keys(path):
    """Resume key includes Emax (delivery_runner.done_keys omits it; harmless there only because no two inventories
    of one layout and M shared a K grid point after an edge extension in tests 8, 13 and 15)."""
    d = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path, newline="")):
            if r["mode"] == "collect":
                d.add((r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), round(float(r["C1"]), 1)))
    return d


def run_all(jobl, path, procs):
    from multiprocessing import Pool
    from delivery_runner import FIELDS
    import delivery_runner_real as drr
    d = done_keys(path)
    todo = [j for j in jobl if (j[0], j[1], j[2], float(j[3]), j[4], j[5], round(j[6], 1)) not in d]
    todo.sort(key=lambda j: (-j[2], -j[4]))
    print(f"{len(todo)} simulations to run ({len(jobl) - len(todo)} already done), {procs} processes", flush=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(drr.work, todo, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
            if i % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min elapsed, about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left",
                      flush=True)


def load_runs(P, path):
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(path, newline="")):
        inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for ga in P["GAS"]:
            for Wt in WTS:
                for b in BETAS:
                    if abs(c1_of(Wt, b, ga) - C1) / C1 > 1e-6: continue
                    if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                    elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                        gb = float(10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]))))
                        sim[inst + (ga, Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
    return sim, col


def edges(P, path):
    sim, _ = load_runs(P, path); extra = {}
    for (pl, lay, M, E, s, ga, Wt, gb, env), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, E, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


# ---------------------------------------------------------------- methods
def gp_bo(pts, f, budget, rng, n0=5):
    """GP Bayesian optimisation on the grid: 5 random starts, then expected improvement. ARD squared-exponential kernel
    on (split, log fleet size) scaled to [0, 1]; length-scales by marginal likelihood over {0.1, 0.2, 0.4, 0.8}^2;
    log age standardised; nugget 1e-4. Returns (best point, points simulated)."""
    import numpy as np
    from scipy.stats import norm
    X = np.array([[b, math.log(k)] for b, k in pts], float)
    X = (X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-9)
    idx = [int(i) for i in rng.choice(len(pts), size=min(n0, len(pts)), replace=False)]
    y = {i: math.log(f(pts[i])) for i in idx}
    while len(idx) < min(budget, len(pts)):
        Xi = X[idx]; yi = np.array([y[i] for i in idx]); mu0, sd0 = yi.mean(), max(yi.std(), 1e-9); z = (yi - mu0) / sd0
        best = None
        for l1 in (0.1, 0.2, 0.4, 0.8):
            for l2 in (0.1, 0.2, 0.4, 0.8):
                d = ((Xi[:, None, :] - Xi[None, :, :]) / np.array([l1, l2])) ** 2
                Kxx = np.exp(-0.5 * d.sum(-1)) + 1e-4 * np.eye(len(idx))
                try: L = np.linalg.cholesky(Kxx)
                except np.linalg.LinAlgError: continue
                al = np.linalg.solve(L.T, np.linalg.solve(L, z))
                ll = -0.5 * z @ al - np.log(np.diag(L)).sum()
                if best is None or ll > best[0]: best = (ll, l1, l2, L, al)
        _, l1, l2, L, al = best
        rest = [i for i in range(len(pts)) if i not in y]
        Xr = X[rest]; d = ((Xr[:, None, :] - Xi[None, :, :]) / np.array([l1, l2])) ** 2; Ks = np.exp(-0.5 * d.sum(-1))
        m = Ks @ al; v = np.linalg.solve(L, Ks.T); s = np.sqrt(np.maximum(1 - (v * v).sum(0), 1e-12))
        g = (z.min() - m) / s; ei = s * (g * norm.cdf(g) + norm.pdf(g))
        j = rest[int(np.argmax(ei))]; idx.append(j); y[j] = math.log(f(pts[j]))
    jb = min(idx, key=lambda i: y[i]); return pts[jb], len(idx)


_FC = {}


def _setup():
    import theory_v35 as v35
    if getattr(v35, "_memo16", False): return
    orig = v35.partition; cache = {}

    def part(pos, home, K, kind, key=None):
        kk = (id(pos), K, kind, key)
        if kk not in cache: cache[kk] = orig(pos, home, K, kind, key)
        return cache[kk]
    v35.partition = part; v35._memo16 = True
    import delay_rbm3; delay_rbm3.v35.partition = part


def evaluate(task):
    """One design question -> {method: (regret, runs)} and the choices."""
    import numpy as np
    _setup()
    import theory_v35 as v35
    import split_rule_v6 as r6, split_rule_v5 as r5
    from theory_v3 import field
    key, cu, c = task
    pl, lay, M, E, s, ga, Wt, gb, env = key
    if (lay, M, E, s) not in _FC: _FC[(lay, M, E, s)] = field(lay, M, E, side(lay), s)
    p, F = _FC[(lay, M, E, s)]
    best = min(cu.values()); reg = lambda q: cu[q] / best - 1
    pts = sorted(cu); n = len(pts)
    kline = lambda b: sorted(k for bb, k in cu if bb == b)
    bline = lambda k: sorted(b for b, kk in cu if kk == k)
    kc = lambda b: min(kline(b), key=lambda k: (c[(b, k)], k))
    out = {}; ch = {}
    q = min(cu, key=lambda x: (cu[x], x)); out["exhaustive"] = (0.0, n); ch["opt"] = q
    coll_at = lambda b: {k: c[(b, k)] for k in kline(b)}
    q6 = r6.rule_v6(p, F, Wt, ga, gb, env, BETAS, coll_at); out["alg1"] = (reg(q6), n); ch["alg1"] = q6
    K0 = kc(0.9); J0 = c[(0.9, K0)]; n09 = len(kline(0.9))
    q5 = r5.rule_v5(p, F, Wt, ga, gb, env, K0, J0, BETAS, coll_at)
    out["anchored"] = (reg(q5), n09 + (len(kline(q5[0])) if q5[0] != 0.9 else 0)); ch["anchored"] = q5
    out["tvt"] = (reg((0.9, K0)), n09)
    # model-screened simulation
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; Jh = {}
    for K in kline(0.9):
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        h = lambda b: min(Lam / (K * c1_of(Wt, b, ga)), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in BETAS:
            if (b, K) not in cu: continue
            Jc = c[(0.9, K)] * f(0.9) / f(b)
            Jh[(b, K)] = Jc + r5.penalty(p, F, K, c1_of(Wt, b, ga), Jc, (1 - b) * Wt, gb, env)
    sim09 = {(0.9, k) for k in kline(0.9)}
    rank = [x for x in sorted(Jh, key=lambda x: (Jh[x], x)) if x not in sim09]
    for m in SCREEN_M:
        chosen = sim09 | set(rank[:m]); qq = min(chosen, key=lambda x: (cu[x], x))
        out[f"screen{m}"] = (reg(qq), len(chosen)); ch[f"screen{m}"] = qq
    # coordinate descent from split 0.7
    seen = set(); b = 0.7; k = None
    for _ in range(50):
        ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: (cu[(b, x)], x))
        bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: (cu[(x, k2)], x))
        if (b2, k2) == (b, k): break
        b, k = b2, k2
    out["coord"] = (reg((b, k)), len(seen)); ch["coord"] = (b, k)
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    rr = [reg(min((pts[i] for i in rng.choice(n, size=min(RANDOM_N, n), replace=False)), key=cu.get)) for _ in range(20)]
    out[f"random{RANDOM_N}"] = (float(np.mean(rr)), min(RANDOM_N, n))
    for N in BO_N:
        rr = []; cc = []
        for _ in range(5):
            qq, used = gp_bo(pts, lambda x: cu[x], N, rng); rr.append(reg(qq)); cc.append(used)
        out[f"bo{N}"] = (float(np.mean(rr)), float(np.mean(cc)))
    return key, out, ch


ORDER = ["exhaustive", "alg1", "anchored", "tvt", "screen5", "screen10", "coord", "random40", "bo20", "bo40"]


def score(part, procs, runs=None, every=1, out=None):
    import numpy as np
    from multiprocessing import Pool
    P = PART[part]; RUNS, SCORE, CHO = files(part)
    if runs is not None: RUNS, SCORE, CHO = runs, out, out + ".choices.csv"
    sim, col = load_runs(P, RUNS)
    tasks = []; detail = []
    items = sorted(sim.items())
    if every > 1:
        import numpy as np
        pick = np.random.default_rng(16).choice(len(items), size=max(1, len(items) // every), replace=False)
        items = [items[i] for i in sorted(pick)]
    for key, cu in items:
        if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
        tasks.append((key, cu, col[key[:7]]))
    res = {}
    with Pool(procs) as pool:
        for i, (key, out, ch) in enumerate(pool.imap_unordered(evaluate, tasks, chunksize=4)):
            res[key] = (out, ch)
            if i % 100 == 0: print(f"  scored {i + 1}/{len(tasks)}", flush=True)
    lines = [f"TWC held-out test 16{part} (seeds {P['SEEDS']}; g_a {P['GAS']}; g_b {P['GBS']}; W_t {WTS}; backhaul {P['ENVS']}; "
             f"beta grid {BETAS}). Regret against the grid optimum; runs = distinct grid points simulated per design question."]
    rows = []
    for pl in PLANNERS:
        K = sorted(k for k in res if k[0] == pl)
        if not K: continue
        R = {m: np.array([res[k][0][m] for k in K]) for m in ORDER}
        mean = lambda m: float(R[m][:, 0].mean()); mx = lambda m: float(R[m][:, 0].max()); runs = lambda m: float(R[m][:, 1].mean())
        lines += [f"== planner {pl}: {len(K)} design questions; grid points per question {runs('exhaustive'):.1f}",
                  f"S1 screen-10 mean regret {mean('screen10') * 100:.2f}% (pass <= 0.30%): {'PASS' if mean('screen10') <= 0.003 else 'FAIL'}",
                  f"S2 screen-10 mean {mean('screen10') * 100:.2f}% <= coordinate descent mean {mean('coord') * 100:.2f}%: "
                  f"{'PASS' if mean('screen10') <= mean('coord') else 'FAIL'}",
                  f"S3 screen-10 max {mx('screen10') * 100:.1f}% < coordinate descent max {mx('coord') * 100:.1f}%: "
                  f"{'PASS' if mx('screen10') < mx('coord') else 'FAIL'}",
                  f"S4 screen-10 runs {runs('screen10'):.1f} <= 0.8 x coordinate descent runs {runs('coord'):.1f}: "
                  f"{'PASS' if runs('screen10') <= 0.8 * runs('coord') else 'FAIL'}",
                  f"S5 coordinate descent mean {mean('coord') * 100:.2f}% < Algorithm 1 mean {mean('alg1') * 100:.2f}%: "
                  f"{'PASS' if mean('coord') < mean('alg1') else 'FAIL'}",
                  f"S6 screen-10 mean {mean('screen10') * 100:.2f}% < Bayesian optimisation (20 runs) mean {mean('bo20') * 100:.2f}%: "
                  f"{'PASS' if mean('screen10') < mean('bo20') else 'FAIL'}",
                  f"   {'method':12s} {'mean %':>8s} {'max %':>7s} {'>2% (%)':>8s} {'runs':>7s}"]
        for m in ORDER:
            lines.append(f"   {m:12s} {100 * mean(m):8.2f} {100 * mx(m):7.1f} {100 * np.mean(R[m][:, 0] > 0.02):8.1f} {runs(m):7.1f}")
        for g in P["GBS"]:
            idx = [i for i, k in enumerate(K) if k[7] == g]
            if not idx: continue
            lines.append(f"   g_b {g:.0e} ({len(idx)}): " + ", ".join(f"{m} {100 * R[m][idx, 0].mean():.2f}%" for m in
                                                               ("alg1", "screen5", "screen10", "coord", "bo40")))
        for k in K:
            o, c = res[k]
            rows.append(list(k) + [c["opt"][0], c["opt"][1]] + [x for m in ("alg1", "anchored", "screen5", "screen10", "coord")
                                                                for x in c[m]] + [round(o[m][0], 6) for m in ORDER] + [o[m][1] for m in ORDER])
    with open(CHO, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "beta_star", "K_star"]
                   + [f"{a}_{m}" for m in ("alg1", "anchored", "screen5", "screen10", "coord") for a in ("beta", "K")]
                   + [f"reg_{m}" for m in ORDER] + [f"runs_{m}" for m in ORDER])
        w.writerows(rows)
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode, part = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    P = PART[part]; RUNS = files(part)[0]
    if mode == "count":
        print(len(jobs(P)), "jobs;", len(c1_groups(P)), "access rates")
    elif mode == "run":
        run_all(jobs(P), RUNS, procs)
        for _ in range(2):
            ex = edges(P, RUNS); print("edge extension:", ex, flush=True)
            if not ex: break
            run_all(jobs(P, ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "score":
        score(part, procs)
    elif mode == "dryrun":
        a = sys.argv
        score(part, procs, runs=a[a.index("--runs") + 1], every=int(a[a.index("--every") + 1]),
              out=os.path.join(HERE, f"dry_run_t16{part}.txt"))

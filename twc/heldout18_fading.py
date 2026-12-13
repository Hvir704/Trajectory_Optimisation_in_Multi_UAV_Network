"""TWC held-out test 18: the design procedure under fading and interference. Protocol: twc/HELDOUT18_FADING.md.
Channel worlds (twc/channel_fade.py): N nominal (the paper's model), F fading (access: per-hover log-normal shadowing
and Rician fading; backhaul: Rician K(theta) and correlated log-normal shadowing), FI = F plus co-channel interference
from full reuse of the access band (free-space line of sight, worst case).
  python twc/heldout18_fading.py count a|b
  python twc/heldout18_fading.py run a|b --procs N            (spawn-safe; resumable)
  python twc/heldout18_fading.py score a|b --procs N
  python twc/heldout18_fading.py dev --procs N                 (development probe on SEEN seed 1; dev_t18_* files)
Cost and regret as in test 16: regret against the grid optimum of the world in question; runs = distinct grid points
simulated per design question."""
import csv, json, math, os, sys, time, zlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WORLDS = ["N", "F", "FI"]
PART = {
    "a": dict(SEEDS=[248], WTS=[2e5, 1e6], GAS=[1e8, 1e9], GBS=[1e4, 1e6, 1e8, 1e10], ENVS=["fs"],
              CELLS=[("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6)],
              KGRID={("paper", 100, 1.5e6): list(range(2, 9)), ("ring", 100, 1.5e6): list(range(1, 9)),
                     ("core", 100, 1.5e6): [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18]}),
    "b": dict(SEEDS=[249], WTS=[2e5, 1e6], GAS=[1e7, 1e8, 1e9], GBS=[1e6, 1e7, 1e8, 1e10], ENVS=["fs", "urban"],
              CELLS=[("real:chicago_aot", 93, 3.46e6)],
              KGRID={("real:chicago_aot", 93, 3.46e6): list(range(1, 10))}),
    "dev": dict(SEEDS=[1], WTS=[1e6], GAS=[1e8, 1e9], GBS=[1e4, 1e6, 1e8, 1e10], ENVS=["fs"],
                CELLS=[("core", 100, 1.5e6)], KGRID={("core", 100, 1.5e6): [2, 4, 6, 8, 10, 12, 14, 18]}),
}
FIELDS = ["world", "planner", "layout", "M", "Emax", "K", "seed", "Wa", "ga", "C1", "C1_plan", "mode", "Wb",
          "snr1km_db", "env", "J_sim_age", "J_del", "n_never", "busy_frac", "n_up", "shadow_db_mean", "secs"]


def files(part):
    return (os.path.join(HERE, f"heldout18{part}_runs.csv"), os.path.join(HERE, f"heldout18{part}_score.txt"),
            os.path.join(HERE, f"heldout18{part}_choices.csv"))


def side(lay):
    if lay.startswith("real:"):
        return float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"])
    return 12600.0


def c1_of(Wt, beta, ga): Wa = beta * Wt; return Wa * math.log2(1 + ga / Wa)


def access_groups(P):
    """(Wa, ga) -> backhaul configurations (Wb, snr1km_db, env) of every (W_t, beta) with that access band."""
    g = {}
    for ga in P["GAS"]:
        for Wt in P["WTS"]:
            for b in BETAS:
                Wa = round(b * Wt, 1); Wb = (1 - b) * Wt
                g.setdefault((Wa, ga), set()).update(
                    (round(Wb, 1), round(10 * math.log10(gb / Wb), 3), env) for gb in P["GBS"] for env in P["ENVS"])
    return {k: sorted(v) for k, v in g.items()}


def jobs(P):
    out = []
    for world in WORLDS:
        for pl in PLANNERS:
            for (Wa, ga), bhs in sorted(access_groups(P).items()):
                for lay, M, E in P["CELLS"]:
                    for s in P["SEEDS"]:
                        for K in P["KGRID"][(lay, M, E)]:
                            out.append((world, pl, lay, M, E, K, s, Wa, ga, tuple(bhs)))
    return out


def work(job):
    import numpy as np
    import run_grid
    import delivery as dv
    import channel_fade as cf
    import delay_fade as df
    world, pl, lay, M, E, K, seed, Wa, ga, bhs = job
    C1 = Wa * math.log2(1 + ga / Wa)
    box = {}
    rng = np.random.default_rng(zlib.crc32(repr(job[:9]).encode()))

    def hook(sim):
        C1p = df.c1_model(world, Wa, ga, sim.p, sim.field, K)
        sim.p.R = C1p
        if world != "N": cf.install_access(sim, world, Wa, ga, rng)
        sim.trace = {"wp": {}, "visit": [], "land": []}
        box["sim"] = sim; box["C1p"] = C1p
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, side(lay), 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    sh = getattr(sim, "_fade_log", [])
    base = dict(world=world, layout=lay, M=M, Emax=E, K=K, seed=seed, Wa=Wa, ga=ga, C1=C1, C1_plan=box["C1p"],
                J_sim_age=row["J_age"], n_never=row["n_never"], planner=pl, n_up=len(sh),
                shadow_db_mean=(float(np.mean(10 * np.log10(sh))) if sh else ""))
    out = [dict(base, mode="collect", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.collect(tr), F.M, w, Tb, T), busy_frac=""),
           dict(base, mode="carry", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.carry(tr, recs), F.M, w, Tb, T), busy_frac="")]
    if world != "N":
        shd = cf.shadow_paths(tr, recs, np.random.default_rng(zlib.crc32(repr(job[:9] + ("backhaul",)).encode())))
    for wb, s1, env in bhs:
        st = {}
        if world == "N":
            deliv = dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st)
        else:
            deliv = cf.relay_fade(tr, recs, wb, s1, env, shd, home=tuple(p.home), stats=st)
        out.append(dict(base, mode="relay", Wb=wb, snr1km_db=s1, env=env, J_del=dv.age_J(deliv, F.M, w, Tb, T),
                        busy_frac=round(st["busy_frac"], 4)))
    secs = round(time.time() - t0, 1)
    for r in out: r["secs"] = secs
    return out


def done_keys(path):
    d = set()
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path, newline="")):
            if r["mode"] == "collect":
                d.add((r["world"], r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]),
                       round(float(r["Wa"]), 1), float(r["ga"])))
    return d


def run_all(jobl, path, procs):
    from multiprocessing import Pool
    d = done_keys(path)
    todo = [j for j in jobl if (j[0], j[1], j[2], j[3], float(j[4]), j[5], j[6], round(j[7], 1), float(j[8])) not in d]
    todo.sort(key=lambda j: (-j[5], j[0]))
    print(f"{len(todo)} simulations to run ({len(jobl) - len(todo)} already done), {procs} processes", flush=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
            if i % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min elapsed, about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left",
                      flush=True)


def load_runs(P, path):
    """world -> {question key: {(beta, K): GS-side age}}, world -> {instance key: {(beta, K): collection age}}."""
    sim = defaultdict(lambda: defaultdict(dict)); col = defaultdict(lambda: defaultdict(dict))
    for r in csv.DictReader(open(path, newline="")):
        W = r["world"]; inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
        K = int(r["K"]); Wa = float(r["Wa"]); ga = float(r["ga"])
        for Wt in P["WTS"]:
            for b in BETAS:
                if abs(b * Wt - Wa) > 0.5: continue
                if r["mode"] == "collect": col[W][inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    gb = float(10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]))))
                    sim[W][inst + (ga, Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
    return sim, col


# ---------------------------------------------------------------- methods
_FC = {}
_DRL = None


def _setup():
    import theory_v35 as v35
    if getattr(v35, "_memo18", False): return
    orig = v35.partition; cache = {}

    def part(pos, home, K, kind, key=None):
        kk = (id(pos), K, kind, key)
        if kk not in cache: cache[kk] = orig(pos, home, K, kind, key)
        return cache[kk]
    v35.partition = part; v35._memo18 = True
    import delay_rbm3; delay_rbm3.v35.partition = part
    import delay_fade; delay_fade.v35.partition = part


def screen(p, F, cu, c, Wt, ga, gb, env, world, m=10):
    """Model-screened simulation: the K-line at split 0.9 plus the m best other points of the anchored surface, built
    with the access rate and penalty of `world` ("N" = the paper's model, as test 16)."""
    import numpy as np
    import theory_v35 as v35
    import delay_fade as df
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    kline = sorted(k for bb, k in cu if bb == 0.9); Jh = {}
    for K in kline:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        C = {b: df.c1_model(world, b * Wt, ga, p, F, K) for b in BETAS}
        h = lambda b: min(Lam / (K * C[b]), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in BETAS:
            if (b, K) not in cu: continue
            Jc = c[(0.9, K)] * f(0.9) / f(b)
            Jh[(b, K)] = Jc + df.penalty_fade(p, F, K, C[b], Jc, (1 - b) * Wt, gb, env, fade=(world != "N"))
    sim09 = {(0.9, k) for k in kline}
    rank = [x for x in sorted(Jh, key=lambda x: (Jh[x], x)) if x not in sim09]
    chosen = sim09 | set(rank[:m])
    return min(chosen, key=lambda x: (cu[x], x)), len(chosen)


def alg1(p, F, cu, c, Wt, ga, gb, env, world):
    import delay_fade as df
    tot = {}
    for (b, k) in cu:
        C = df.c1_model(world, b * Wt, ga, p, F, k)
        tot[(b, k)] = c[(b, k)] + df.penalty_fade(p, F, k, C, c[(b, k)], (1 - b) * Wt, gb, env, fade=(world != "N"))
    return min(sorted(tot), key=tot.get)


def evaluate(task):
    import numpy as np
    from heldout16_baselines import gp_bo
    from theory_v3 import field
    import delay_fade as df
    _setup()
    key, cuW, cW = task                      # cuW[world] = GS-side ages, cW[world] = collection ages
    pl, lay, M, E, s, ga, Wt, gb, env = key
    if (lay, M, E, s) not in _FC: _FC[(lay, M, E, s)] = field(lay, M, E, side(lay), s)
    p, F = _FC[(lay, M, E, s)]
    out = {}; ch = {}
    # choices made in the nominal world (the designer ignores the channel)
    cuN, cN = cuW["N"], cW["N"]
    qN = min(cuN, key=lambda x: (cuN[x], x)); sN, _ = screen(p, F, cuN, cN, Wt, ga, gb, env, "N")
    import drl_design as drl
    global _DRL
    if _DRL is None: _DRL = drl.load()
    for W in WORLDS:
        cu, c = cuW[W], cW[W]; best = min(cu.values()); reg = lambda q: cu[q] / best - 1
        pts = sorted(cu); n = len(pts)
        q = min(cu, key=lambda x: (cu[x], x)); out[(W, "exhaustive")] = (0.0, n); ch[(W, "opt")] = q
        qe, ne = screen(p, F, cu, c, Wt, ga, gb, env, W); out[(W, "screen10_eff")] = (reg(qe), ne); ch[(W, "screen10_eff")] = qe
        qn, nn = screen(p, F, cu, c, Wt, ga, gb, env, "N"); out[(W, "screen10_nom")] = (reg(qn), nn); ch[(W, "screen10_nom")] = qn
        a1e = alg1(p, F, cu, c, Wt, ga, gb, env, W); out[(W, "alg1_eff")] = (reg(a1e), n); ch[(W, "alg1_eff")] = a1e
        a1n = alg1(p, F, cu, c, Wt, ga, gb, env, "N"); out[(W, "alg1_nom")] = (reg(a1n), n); ch[(W, "alg1_nom")] = a1n
        out[(W, "optN")] = (reg(qN), 0); ch[(W, "optN")] = qN
        out[(W, "screen10_N")] = (reg(sN), 0); ch[(W, "screen10_N")] = sN
        d0, dm = drl.choose(_DRL, key, sorted(cu), m=20)
        out[(W, "drl0")] = (reg(d0), 0); ch[(W, "drl0")] = d0
        d20 = min(dm, key=lambda x: (cu[x], x)); out[(W, "drl20")] = (reg(d20), len(dm)); ch[(W, "drl20")] = d20
        kline = lambda b: sorted(k for bb, k in cu if bb == b); bline = lambda k: sorted(b for b, kk in cu if kk == k)
        seen = set(); b = 0.7; k = None
        for _ in range(50):
            ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: (cu[(b, x)], x))
            bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: (cu[(x, k2)], x))
            if (b2, k2) == (b, k): break
            b, k = b2, k2
        out[(W, "coord")] = (reg((b, k)), len(seen)); ch[(W, "coord")] = (b, k)
        rng = np.random.default_rng(zlib.crc32(repr((W,) + key).encode()))
        rr = [reg(min((pts[i] for i in rng.choice(n, size=min(40, n), replace=False)), key=cu.get)) for _ in range(20)]
        out[(W, "random40")] = (float(np.mean(rr)), min(40, n))
        rr = []; cc = []
        for _ in range(5):
            qq, used = gp_bo(pts, lambda x: cu[x], 20, rng); rr.append(reg(qq)); cc.append(used)
        out[(W, "bo20")] = (float(np.mean(rr)), float(np.mean(cc)))
    # delay model: predicted vs simulated penalty at every grid point (penalty = relay age - collection age)
    dm = []
    for W in ("N", "F", "FI"):
        cu, c = cuW[W], cW[W]
        for (b, k), J in cu.items():
            Rsim = J - c[(b, k)]
            Ce = df.c1_model(W, b * Wt, ga, p, F, k); Cn = df.c1_model("N", b * Wt, ga, p, F, k)
            Re = df.penalty_fade(p, F, k, Ce, c[(b, k)], (1 - b) * Wt, gb, env, fade=(W != "N"))
            Rn = df.penalty_fade(p, F, k, Cn, c[(b, k)], (1 - b) * Wt, gb, env, fade=False)
            dm.append((W, b, k, J, Rsim, Re, Rn))
    return key, out, ch, dm


METHODS = ["exhaustive", "screen10_eff", "screen10_nom", "alg1_eff", "alg1_nom", "optN", "screen10_N", "coord",
           "random40", "bo20", "drl0", "drl20"]

CHM = ["opt", "screen10_eff", "screen10_nom", "alg1_eff", "alg1_nom", "optN", "screen10_N", "coord", "drl0", "drl20"]


def score(part, procs, runs=None, out_path=None):
    import numpy as np
    from multiprocessing import Pool
    P = PART[part]; RUNS, SCORE, CHO = files(part)
    if runs is not None: RUNS = runs
    if out_path is not None: SCORE, CHO = out_path, out_path + ".choices.csv"
    sim, col = load_runs(P, RUNS)
    tasks = []; detail = []
    for key in sorted(sim["N"]):
        if not all(key in sim[W] and len(sim[W][key]) == len(sim["N"][key]) for W in WORLDS):
            detail.append(f"incomplete {key}"); continue
        tasks.append((key, {W: sim[W][key] for W in WORLDS}, {W: col[W][key[:7]] for W in WORLDS}))
    res = {}; DM = []
    with Pool(procs) as pool:
        for i, (key, o, ch, dm) in enumerate(pool.imap_unordered(evaluate, tasks, chunksize=2)):
            res[key] = (o, ch); DM += [(key,) + d for d in dm]
            if i % 50 == 0: print(f"  scored {i + 1}/{len(tasks)}", flush=True)
    lines = [f"TWC held-out test 18{part} (seeds {P['SEEDS']}; g_a {P['GAS']}; g_b {P['GBS']}; W_t {P['WTS']}; backhaul "
             f"{P['ENVS']}; beta grid {BETAS}). Regret against the grid optimum of each world; runs = grid points simulated."]
    rows = []; VER = []
    for pl in PLANNERS:
        K = sorted(k for k in res if k[0] == pl)
        if not K: continue
        for W in WORLDS:
            R = {m: np.array([res[k][0][(W, m)] for k in K]) for m in METHODS}
            mean = lambda m: float(R[m][:, 0].mean()); mx = lambda m: float(R[m][:, 0].max()); runs = lambda m: float(R[m][:, 1].mean())
            lines += [f"== planner {pl}, world {W}: {len(K)} design questions; grid points per question {runs('exhaustive'):.1f}",
                      f"   {'method':14s} {'mean %':>8s} {'max %':>7s} {'>2% (%)':>8s} {'runs':>7s}"]
            for m in METHODS:
                lines.append(f"   {m:14s} {100 * mean(m):8.2f} {100 * mx(m):7.1f} {100 * np.mean(R[m][:, 0] > 0.02):8.1f} {runs(m):7.1f}")
            for g in P["GBS"]:
                idx = [i for i, k in enumerate(K) if k[7] == g]
                if idx:
                    lines.append(f"   g_b {g:.0e} ({len(idx)}): " + ", ".join(
                        f"{m} {100 * R[m][idx, 0].mean():.2f}%" for m in ("screen10_eff", "screen10_nom", "optN", "coord", "bo20", "drl20")))
        # registered verdicts (HELDOUT18_FADING.md)
        Rm = lambda W, m: np.array([res[k][0][(W, m)][0] for k in K])
        for W in ("F", "FI"):
            se, co, bo, on = Rm(W, "screen10_eff"), Rm(W, "coord"), Rm(W, "bo20"), Rm(W, "optN")
            VER.append((pl, f"G1 {W}", se.mean() <= 0.003, f"screen-10 (effective-rate model) mean regret {100 * se.mean():.2f}% <= 0.30%"))
            VER.append((pl, f"G2 {W}", se.mean() <= co.mean(), f"screen-10 mean {100 * se.mean():.2f}% <= coordinate descent mean {100 * co.mean():.2f}%"))
            VER.append((pl, f"G3 {W}", se.mean() < bo.mean(), f"screen-10 mean {100 * se.mean():.2f}% < BO-20 mean {100 * bo.mean():.2f}%"))
            VER.append((pl, f"G4 {W}", on.mean() <= 0.005 and on.max() <= 0.03,
                        f"nominal-world optimum, used under {W}: mean regret {100 * on.mean():.2f}% <= 0.50% and max {100 * on.max():.1f}% <= 3.0%"))
        sN, d20, a1, d0 = Rm("N", "screen10_eff"), Rm("N", "drl20"), Rm("N", "alg1_eff"), Rm("N", "drl0")
        VER.append((pl, "G5a N", sN.mean() <= d20.mean(), f"screen-10 mean {100 * sN.mean():.2f}% <= DRL-20 mean {100 * d20.mean():.2f}%"))
        VER.append((pl, "G5b N", a1.mean() < d0.mean(), f"Algorithm 1 mean {100 * a1.mean():.2f}% < DRL-0 mean {100 * d0.mean():.2f}%"))
        # interference: fleet size and age of the optimum, FI against F
        dK = np.array([res[k][1][("FI", "opt")][1] - res[k][1][("F", "opt")][1] for k in K])
        lines.append(f"== planner {pl}: optimal K under FI minus under F: < 0 in {100 * np.mean(dK < 0):.1f}%, = 0 in "
                     f"{100 * np.mean(dK == 0):.1f}%, > 0 in {100 * np.mean(dK > 0):.1f}% (mean {dK.mean():+.2f})")
        for k in K:
            o, c = res[k]
            rows.append(list(k) + [x for W in WORLDS for m in CHM for x in c[(W, m)]]
                        + [round(o[(W, m)][0], 6) for W in WORLDS for m in METHODS])
    # delay model accuracy
    D = np.array([(WORLDS.index(d[1]), d[4], d[5], d[6], d[7]) for d in DM], float)
    for wi, W in enumerate(WORLDS):
        S = D[D[:, 0] == wi]; big = S[S[:, 2] > 0.05 * S[:, 1]]
        if not len(big): continue
        re = big[:, 3] / big[:, 2]; rn = big[:, 4] / big[:, 2]
        if W != "N":
            VER.append(("all", f"G6 {W}", abs(math.log(np.median(re))) <= abs(math.log(np.median(rn))),
                        f"delay model: |log median predicted/simulated| effective-rate {abs(math.log(np.median(re))):.3f} <= nominal "
                        f"{abs(math.log(np.median(rn))):.3f}"))
        lines.append(f"== delay model, world {W}: {len(big)} grid points with simulated penalty > 5% of J; predicted/simulated "
                     f"median {np.median(re):.3f} (effective-rate model), {np.median(rn):.3f} (nominal model); within "
                     f"[0.5, 2]: {100 * np.mean((re >= .5) & (re <= 2)):.1f}% / {100 * np.mean((rn >= .5) & (rn <= 2)):.1f}%")
    lines += ["", f"== VERDICTS ({len(VER)}; P9 and P6 are in heldout18{part}_props.txt)"]
    lines += [f"{v[0]:15s} {v[1]:6s} {'PASS' if v[2] else 'FAIL'}  {v[3]}" for v in VER]
    lines.append(f"passed {sum(bool(v[2]) for v in VER)} of {len(VER)}")
    with open(CHO, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env"]
                    + [f"{W}_{m}_{a}" for W in WORLDS for m in CHM for a in ("beta", "K")]
                    + [f"reg_{W}_{m}" for W in WORLDS for m in METHODS])
        wr.writerows(rows)
    with open(CHO.replace("choices", "delaymodel"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "world", "beta",
                                          "K", "J", "R_sim", "R_eff", "R_nom"])
        wr.writerows([list(d[0]) + list(d[1:]) for d in DM])
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "dev":
        P = PART["dev"]; path = os.path.join(HERE, "dev_t18_runs.csv")
        run_all(jobs(P), path, procs)
        score("dev", procs, runs=path, out_path=os.path.join(HERE, "dev_t18_score.txt"))
    else:
        part = sys.argv[2]; P = PART[part]
        if mode == "count": print(len(jobs(P)), "collection runs;", len(access_groups(P)), "access bands")
        elif mode == "run": run_all(jobs(P), files(part)[0], procs); print("RUN COMPLETE", flush=True)
        elif mode == "score": score(part, procs)

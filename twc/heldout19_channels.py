"""TWC held-out test 19: the design procedure across channel parameters. Protocol: twc/HELDOUT19_CHANNELS.md.
Worlds (twc/channel_params.py): N nominal; F3, F6, F10 fading with 3, 6, 10 dB shadowing on both links (F6 = test 18's
F); R0 harsh fading (Rician K 0 dB on the access link, 0 -> 10 dB on the backhaul; 6 dB shadowing); U6 F6 with
unit-mean instead of zero-median shadowing; IU F6 plus full-reuse access interference with urban excess loss.
  python twc/heldout19_channels.py count a|b
  python twc/heldout19_channels.py run a|b --procs N          (resumable)
  python twc/heldout19_channels.py score a|b --procs N
  python twc/heldout19_channels.py dev --procs N              (development probe on SEEN seed 1; dev_t19_* files)"""
import csv, math, os, sys, time, zlib
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)
import channel_params as cp

PLANNERS = ["cyc", "cluster_patrol"]
BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CH = {"N": None, "F3": cp.Channel(sig_a=3.0, sig_b=3.0), "F6": cp.Channel(), "F10": cp.Channel(sig_a=10.0, sig_b=10.0),
      "R0": cp.Channel(ka_db=0.0, k0_db=0.0, k90_db=10.0), "U6": cp.Channel(unit_mean=True),
      "IU": cp.Channel(interference="urban")}
WORLDS = list(CH)
FADED = [w for w in WORLDS if w != "N"]
PART = {
    "a": dict(SEEDS=[250], WTS=[2e5, 1e6], GAS=[1e8, 1e9], GBS=[1e4, 1e6, 1e8, 1e10], ENVS=["fs"],
              CELLS=[("paper", 100, 1.5e6)], KGRID={("paper", 100, 1.5e6): list(range(2, 9))}),
    "b": dict(SEEDS=[251], WTS=[2e5, 1e6], GAS=[1e7, 1e8, 1e9], GBS=[1e6, 1e7, 1e8, 1e10], ENVS=["fs", "urban"],
              CELLS=[("real:chicago_aot", 93, 3.46e6)], KGRID={("real:chicago_aot", 93, 3.46e6): list(range(1, 10))}),
    "dev": dict(SEEDS=[1], WTS=[1e6], GAS=[1e9], GBS=[1e4, 1e6, 1e8, 1e10], ENVS=["fs"],
                CELLS=[("paper", 100, 1.5e6)], KGRID={("paper", 100, 1.5e6): list(range(2, 9))}),
}
FIELDS = ["world", "planner", "layout", "M", "Emax", "K", "seed", "Wa", "ga", "C1", "C1_plan", "mode", "Wb",
          "snr1km_db", "env", "J_sim_age", "J_del", "n_never", "busy_frac", "secs"]


def files(part):
    if part == "dev": return tuple(os.path.join(HERE, f"dev_t19_{x}") for x in ("runs.csv", "score.txt", "choices.csv"))
    return tuple(os.path.join(HERE, f"heldout19{part}_{x}") for x in ("runs.csv", "score.txt", "choices.csv"))


def side(lay):
    import json
    if lay.startswith("real:"):
        return float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"])
    return 12600.0


def access_groups(P):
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
    world, pl, lay, M, E, K, seed, Wa, ga, bhs = job
    ch = CH[world]; C1 = Wa * math.log2(1 + ga / Wa); box = {}
    rng = np.random.default_rng(zlib.crc32(repr(("t19",) + job[:9]).encode()))

    def hook(sim):
        C1p = cp.c1_model(ch, Wa, ga, sim.p, sim.field, K)
        sim.p.R = C1p
        if ch is not None: cp.install_access(sim, ch, Wa, ga, rng)
        sim.trace = {"wp": {}, "visit": [], "land": []}
        box["sim"] = sim; box["C1p"] = C1p
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, side(lay), 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    base = dict(world=world, layout=lay, M=M, Emax=E, K=K, seed=seed, Wa=Wa, ga=ga, C1=C1, C1_plan=box["C1p"],
                J_sim_age=row["J_age"], n_never=row["n_never"], planner=pl)
    out = [dict(base, mode="collect", Wb="", snr1km_db="", env="", J_del=dv.age_J(dv.collect(tr), F.M, w, Tb, T), busy_frac="")]
    if ch is not None:
        shd = cp.shadow_paths(ch, tr, recs, np.random.default_rng(zlib.crc32(repr(("t19",) + job[:9] + ("backhaul",)).encode())))
    for wb, s1, env in bhs:
        st = {}
        deliv = (dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st) if ch is None else
                 cp.relay_fade(ch, tr, recs, wb, s1, env, shd, home=tuple(p.home), stats=st))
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
    new = not os.path.exists(path) or os.path.getsize(path) == 0; t0 = time.time()
    with open(path, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
            if i % 25 == 0 or i == len(todo) - 1:
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)}  {el / 60:.1f} min elapsed, about {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left", flush=True)


def load_runs(P, path):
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


_FC = {}


def _setup():
    import theory_v35 as v35
    if getattr(v35, "_memo19", False): return
    orig = v35.partition; cache = {}

    def part(pos, home, K, kind, key=None):
        kk = (id(pos), K, kind, key)
        if kk not in cache: cache[kk] = orig(pos, home, K, kind, key)
        return cache[kk]
    v35.partition = part; v35._memo19 = True
    import delay_rbm3; delay_rbm3.v35.partition = part


def _pen(ch, p, F, K, C, Jc, Wb, gb, env):
    if ch is None:
        import delay_fade as df
        return df.penalty_fade(p, F, K, C, Jc, Wb, gb, env, fade=False)
    return cp.penalty(ch, p, F, K, C, Jc, Wb, gb, env)


def screen(p, F, cu, c, Wt, ga, gb, env, ch, m=10):
    import numpy as np
    import theory_v35 as v35
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    kline = sorted(k for bb, k in cu if bb == 0.9); Jh = {}
    for K in kline:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in parts]) / p.v
        C = {b: cp.c1_model(ch, b * Wt, ga, p, F, K) for b in BETAS}
        h = lambda b: min(Lam / (K * C[b]), 0.95)
        f = lambda b: max(1 - h(b) - tc * K * (p.Pf + (p.Ph - p.Pf) * h(b)) / U, 0.02)
        for b in BETAS:
            if (b, K) not in cu: continue
            Jc = c[(0.9, K)] * f(0.9) / f(b)
            Jh[(b, K)] = Jc + _pen(ch, p, F, K, C[b], Jc, (1 - b) * Wt, gb, env)
    sim09 = {(0.9, k) for k in kline}
    rank = [x for x in sorted(Jh, key=lambda x: (Jh[x], x)) if x not in sim09]
    chosen = sim09 | set(rank[:m])
    return min(chosen, key=lambda x: (cu[x], x)), len(chosen)


def alg1(p, F, cu, c, Wt, ga, gb, env, ch):
    tot = {}
    for (b, k) in cu:
        C = cp.c1_model(ch, b * Wt, ga, p, F, k)
        tot[(b, k)] = c[(b, k)] + _pen(ch, p, F, k, C, c[(b, k)], (1 - b) * Wt, gb, env)
    return min(sorted(tot), key=tot.get)


def evaluate(task):
    import numpy as np
    from heldout16_baselines import gp_bo
    from theory_v3 import field
    _setup()
    key, cuW, cW = task
    pl, lay, M, E, s, ga, Wt, gb, env = key
    if (lay, M, E, s) not in _FC: _FC[(lay, M, E, s)] = field(lay, M, E, side(lay), s)
    p, F = _FC[(lay, M, E, s)]
    out = {}; ch_ = {}
    cuN = cuW["N"]; qN = min(cuN, key=lambda x: (cuN[x], x))
    for W in WORLDS:
        cu, c = cuW[W], cW[W]; best = min(cu.values()); reg = lambda q: cu[q] / best - 1
        pts = sorted(cu); n = len(pts)
        q = min(cu, key=lambda x: (cu[x], x)); out[(W, "exhaustive")] = (0.0, n); ch_[(W, "opt")] = q
        qs, ns = screen(p, F, cu, c, Wt, ga, gb, env, CH[W]); out[(W, "screen10")] = (reg(qs), ns); ch_[(W, "screen10")] = qs
        a1 = alg1(p, F, cu, c, Wt, ga, gb, env, CH[W]); out[(W, "alg1")] = (reg(a1), n); ch_[(W, "alg1")] = a1
        out[(W, "optN")] = (reg(qN), 0); ch_[(W, "optN")] = qN
        kline = lambda b: sorted(k for bb, k in cu if bb == b); bline = lambda k: sorted(b for b, kk in cu if kk == k)
        seen = set(); b = 0.7; k = None
        for _ in range(50):
            ks = kline(b); seen.update((b, x) for x in ks); k2 = min(ks, key=lambda x: (cu[(b, x)], x))
            bs = bline(k2); seen.update((x, k2) for x in bs); b2 = min(bs, key=lambda x: (cu[(x, k2)], x))
            if (b2, k2) == (b, k): break
            b, k = b2, k2
        out[(W, "coord")] = (reg((b, k)), len(seen)); ch_[(W, "coord")] = (b, k)
        rng = np.random.default_rng(zlib.crc32(repr(("t19", W) + key).encode()))
        rr = []; cc = []
        for _ in range(5):
            qq, used = gp_bo(pts, lambda x: cu[x], 20, rng); rr.append(reg(qq)); cc.append(used)
        out[(W, "bo20")] = (float(np.mean(rr)), float(np.mean(cc)))
    return key, out, ch_


METHODS = ["exhaustive", "screen10", "alg1", "optN", "coord", "bo20"]
CHM = ["opt", "screen10", "alg1", "optN", "coord"]


def score(part, procs):
    import numpy as np
    from multiprocessing import Pool
    P = PART[part]; RUNS, SCORE, CHO = files(part)
    sim, col = load_runs(P, RUNS)
    tasks = []; detail = []
    for key in sorted(sim["N"]):
        if not all(key in sim[W] and len(sim[W][key]) == len(sim["N"][key]) for W in WORLDS):
            detail.append(f"incomplete {key}"); continue
        tasks.append((key, {W: sim[W][key] for W in WORLDS}, {W: col[W][key[:7]] for W in WORLDS}))
    res = {}
    with Pool(procs) as pool:
        for i, (key, o, c) in enumerate(pool.imap_unordered(evaluate, tasks, chunksize=2)):
            res[key] = (o, c)
            if i % 25 == 0: print(f"  scored {i + 1}/{len(tasks)}", flush=True)
    L = [f"TWC held-out test 19{part} (seeds {P['SEEDS']}; cells {P['CELLS']}; g_a {P['GAS']}; g_b {P['GBS']}; W_t {P['WTS']}; "
         f"backhaul {P['ENVS']}). Regret against the grid optimum of each world; runs = grid points simulated."]
    VER = []; rows = []
    for pl in PLANNERS:
        K = sorted(k for k in res if k[0] == pl)
        if not K: continue
        Rm = lambda W, m: np.array([res[k][0][(W, m)][0] for k in K])
        L.append(f"== planner {pl}: {len(K)} design questions")
        L.append(f"   {'world':5s} " + " ".join(f"{m:>12s}" for m in METHODS) + "   (mean regret %; runs of screen10 / coord / bo20)")
        for W in WORLDS:
            L.append(f"   {W:5s} " + " ".join(f"{100 * Rm(W, m).mean():12.2f}" for m in METHODS) +
                     f"   runs {np.mean([res[k][0][(W, 'screen10')][1] for k in K]):.1f} / {np.mean([res[k][0][(W, 'coord')][1] for k in K]):.1f}"
                     f" / {np.mean([res[k][0][(W, 'bo20')][1] for k in K]):.1f}; optN max {100 * Rm(W, 'optN').max():.1f}%")
        for W in FADED:
            se, co, bo = Rm(W, "screen10"), Rm(W, "coord"), Rm(W, "bo20")
            VER.append((pl, f"H1 {W}", se.mean() <= 0.003, f"screen-10 mean {100 * se.mean():.2f}% <= 0.30%"))
            VER.append((pl, f"H2 {W}", se.mean() <= co.mean(), f"screen-10 mean {100 * se.mean():.2f}% <= coordinate descent {100 * co.mean():.2f}%"))
            VER.append((pl, f"H3 {W}", se.mean() <= bo.mean(), f"screen-10 mean {100 * se.mean():.2f}% <= BO-20 {100 * bo.mean():.2f}%"))
        o3, o6, o10 = Rm("F3", "optN").mean(), Rm("F6", "optN").mean(), Rm("F10", "optN").mean()
        VER.append((pl, "H4", o3 >= 0.005, f"even 3 dB shadowing moves the optimum: nominal-optimum mean regret under F3 {100 * o3:.2f}% >= 0.50% "
                    f"(reported: F6 {100 * o6:.2f}%, F10 {100 * o10:.2f}%)"))
        same = np.mean([res[k][1][("IU", "opt")][1] == res[k][1][("F6", "opt")][1] for k in K])
        VER.append((pl, "H5", same >= 0.9, f"optimal fleet size the same under IU as under F6 in {100 * same:.1f}% (>= 90%)"))
        for k in K:
            o, c = res[k]
            rows.append(list(k) + [x for W in WORLDS for m in CHM for x in c[(W, m)]] + [round(o[(W, m)][0], 6) for W in WORLDS for m in METHODS])
    L += ["", f"== VERDICTS ({len(VER)})"] + [f"{v[0]:15s} {v[1]:7s} {'PASS' if v[2] else 'FAIL'}  {v[3]}" for v in VER]
    L.append(f"passed {sum(bool(v[2]) for v in VER)} of {len(VER)}")
    with open(CHO, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env"] +
                    [f"{W}_{m}_{a}" for W in WORLDS for m in CHM for a in ("beta", "K")] + [f"reg_{W}_{m}" for W in WORLDS for m in METHODS])
        wr.writerows(rows)
    open(SCORE, "w").write("\n".join(L + [""] + detail) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "dev":
        run_all(jobs(PART["dev"]), files("dev")[0], procs); score("dev", procs)
    else:
        part = sys.argv[2]; P = PART[part]
        if mode == "count": print(len(jobs(P)), "collection runs;", len(access_groups(P)), "access bands")
        elif mode == "run": run_all(jobs(P), files(part)[0], procs); print("RUN COMPLETE", flush=True)
        elif mode == "score": score(part, procs)

"""TWC held-out test 22: a design for a fading channel from simulations without fading. Protocol: twc/HELDOUT22_EFFRATE.md.
Worlds: test 19's seven channels, simulated by heldout19_channels.work unchanged, and for each faded channel w a world "E:w": the
nominal, deterministic simulator with every hover at w's effective access rate C1_eff(w, W_a, K) (the access band is replaced
by the band whose nominal rate is C1_eff; mean_rate_runs.band_for) and the nominal backhaul.
Design for channel w without fading simulation (primary):   argmin over the grid of  Jc_E(b, K) + [J_N(b, K) - Jc_N(b, K)].
Secondary, no verdict: argmin of J_E, the GS-side age of the effective-rate run itself (one grid instead of two).
  python twc/heldout22_effrate.py run a|b --procs 2      (resumable; repairs truncated or incomplete jobs first)
  python twc/heldout22_effrate.py score a|b              (heldout22{a,b}_score.txt, _choices.csv)
  python twc/heldout22_effrate.py dev a|b                (scorer on SEEN seeds 252/253: test 20's runs + mean_rate_{a,b}.csv)"""
import collections, csv, io, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import numpy as np
import heldout19_channels as t19
import channel_params as cp
from mean_rate_runs import band_for
from check_fleet_robust import model_terms

SEEDS = {"a": 260, "b": 261}; DEV = {"a": 252, "b": 253}
BARS = dict(E1=0.020, E2=0.5, E3=5, E4_corr=0.6, E4_n=5, E5_margin=0.10, E5=0.005)
FIELDS = t19.FIELDS; _FC = {}


def P_of(part, seed):
    P = dict(t19.PART[part]); P["SEEDS"] = [seed]; return P


def path(part, what): return os.path.join(HERE, f"heldout22{part}_{what}")


def fld(lay, M, E, s):
    if (lay, M, E, s) not in _FC:
        from theory_v3 import field
        _FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
    return _FC[(lay, M, E, s)]


def work(job):
    world, pl, lay, M, E, K, s, Wa, ga, bhs = job
    if not world.startswith("E:"): return t19.work(job)
    t19._setup(); p, F = fld(lay, M, E, s); C = cp.c1_model(t19.CH[world[2:]], Wa, ga, p, F, K)
    rows = t19.work(("N", pl, lay, M, E, K, s, band_for(C, ga), ga, bhs))
    for r in rows: r["world"], r["Wa"] = world, Wa
    return rows


def jobs(P):
    J = t19.jobs(P); return J + [("E:" + w,) + j[1:] for w in t19.FADED for j in J if j[0] == "N"]


def jkey(r): return (r["world"], r["planner"], int(r["K"]), round(float(r["Wa"]), 1), float(r["ga"]))


def repair(fn, P):
    if not os.path.exists(fn): return set()
    raw = open(fn).read(); L = raw.split("\n"); body = [x for x in L[1:] if x]
    if not raw.endswith("\n") and body: body = body[:-1]
    body = [x for x in body if len(x.split(",")) == len(FIELDS)]
    exp = {(round(Wa, 1), ga): len(v) + 1 for (Wa, ga), v in t19.access_groups(P).items()}
    rows = list(csv.DictReader(io.StringIO("\n".join([",".join(FIELDS)] + body)))); c = collections.Counter(map(jkey, rows))
    good = {k for k, n in c.items() if n == exp[k[3:]]}
    open(fn, "w").write("\n".join([",".join(FIELDS)] + [x for x, r in zip(body, rows) if jkey(r) in good]) + "\n")
    print(f"{len(good)} complete jobs kept, {len(c) - len(good)} incomplete dropped", flush=True); return good


def run(part, procs):
    from multiprocessing import Pool
    P = P_of(part, SEEDS[part]); fn = path(part, "runs.csv"); done = repair(fn, P)
    T = [j for j in jobs(P) if (j[0], j[1], j[5], round(j[7], 1), float(j[8])) not in done]; T.sort(key=lambda j: (-j[5], j[0]))
    print(len(T), "simulations to run", flush=True); t0 = time.time(); new = not os.path.exists(fn)
    with open(fn, "a", newline="") as fh, Pool(procs) as pool:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        if new: wr.writeheader()
        for i, rows in enumerate(pool.imap_unordered(work, T, chunksize=1)):
            for r in rows: wr.writerow({k: r.get(k, "") for k in FIELDS})
            fh.flush()
    print(f"RUN COMPLETE {(time.time() - t0) / 60:.0f} min", flush=True)


def load(part, dev):
    if not dev: return t19.load_runs(P_of(part, SEEDS[part]), path(part, "runs.csv"))
    P = P_of(part, DEV[part]); sim, col = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv"))
    for r in csv.DictReader(open(os.path.join(HERE, f"mean_rate_{part}.csv"))):
        inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
        for Wt in P["WTS"]:
            for b in t19.BETAS:
                if abs(b * Wt - float(r["Wa"])) < 0.5: col["E:" + r["world"]][inst + (float(r["ga"]), Wt)][(b, int(r["K"]))] = float(r["J_c"])
    return sim, col


def score(part, dev=False):
    t19._setup(); P = P_of(part, (DEV if dev else SEEDS)[part]); sim, col = load(part, dev); L = []; V = []; CH = []
    L.append(f"TWC held-out test 22{part}{' DEV REPLAY ON SEEN SEEDS' if dev else ''} (seed {P['SEEDS'][0]}; cells {P['CELLS']}). Regret in % of the channel's grid optimum.")
    def verdict(name, pl, ok, txt): V.append(ok); L.append(f"   {name} {'PASS' if ok else 'FAIL'}  {pl:15s} {txt}")
    pick = lambda S: min(S, key=lambda q: (S[q], q))
    for pl in t19.PLANNERS:
        keys = [k for k in sorted(sim["N"]) if k[0] == pl]; R = collections.defaultdict(list); M = []; full = []
        for k in keys:
            G = sorted(sim["N"][k]); c = {w: col[w][k[:7]] for w in t19.WORLDS}
            if not all(set(sim[w][k]) == set(G) for w in t19.WORLDS) or not all(set(G) <= set(col["E:" + w][k[:7]]) for w in t19.FADED): L.append(f"incomplete {k}"); continue
            full.append(k); JN = sim["N"][k]; qN = pick(JN); Ks = sorted({q[1] for q in G}); VN = {K: min(JN[q] for q in G if q[1] == K) for K in Ks}
            i = Ks.index(qN[1]); mg = min(math.log(VN[Ks[j]] / VN[qN[1]]) for j in (i - 1, i + 1) if 0 <= j < len(Ks))
            for w in t19.FADED:
                J = sim[w][k]; best = min(J.values()); cE = col["E:" + w][k[:7]]; reg = lambda q: J[q] / best - 1
                qE = pick({q: cE[q] + JN[q] - c["N"][q] for q in G}); qJ = pick(sim["E:" + w][k]) if k in sim.get("E:" + w, {}) else None
                fleet = min(reg(q) for q in G if q[1] == qN[1]); R[w].append((reg(qN), reg(qE), reg(qJ) if qJ else float("nan"), fleet)); M.append((mg, fleet, float(pick(J)[1] != qN[1])))
                CH.append([part, *k, w, *pick(J), *qN, reg(qN), *qE, reg(qE), *(qJ or ("", "")), reg(qJ) if qJ else "", mg, fleet])
        A = 100 * np.array([r for w in t19.FADED for r in R[w]]); ch = {w: 100 * np.mean(np.array(R[w]), axis=0) for w in t19.FADED}
        L.append(f"== {pl}: {len(full)} design questions x {len(t19.FADED)} faded channels")
        L.append("   mean regret by channel (nominal design / effective-rate design / argmin J_E): " + "; ".join(f"{w} {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for w, v in ch.items()))
        L.append(f"   all: nominal {A[:,0].mean():.2f} (max {A[:,0].max():.1f}), effective-rate {A[:,1].mean():.2f} (max {A[:,1].max():.1f}), argmin J_E {A[:,2].mean():.2f} (max {A[:,2].max():.1f}); "
                 f"median {np.median(A[:,0]):.2f} / {np.median(A[:,1]):.2f} / {np.median(A[:,2]):.2f}")
        verdict("E1", pl, A[:, 1].mean() <= 100 * BARS["E1"], f"effective-rate design mean regret {A[:,1].mean():.2f}% (<= {100*BARS['E1']:.1f}%)")
        verdict("E2", pl, A[:, 1].mean() <= BARS["E2"] * A[:, 0].mean(), f"ratio to the nominal design's mean regret {A[:,1].mean()/A[:,0].mean():.2f} (<= {BARS['E2']})")
        n = sum(v[1] < v[0] for v in ch.values()); verdict("E3", pl, n >= BARS["E3"], f"lower mean regret than the nominal design in {n} of 6 channels (>= {BARS['E3']})")
        co = {}
        for w in t19.FADED:
            X = {}
            for k in full:
                p, F = fld(*k[1:5]); ga, Wt = k[5], k[6]
                for q in sim["N"][k]:
                    g = (round(q[0] * Wt, 1), ga, q[1])
                    if g in X: continue
                    f = [max(model_terms(p, F, q[1], cp.c1_model(t19.CH[x], q[0] * Wt, ga, p, F, q[1]))[3], 0.02) for x in ("N", w)]
                    cN = col["N"][k[:7]][q]; X[g] = (math.log(col[w][k[:7]][q] / cN), math.log(col["E:" + w][k[:7]][q] / cN), math.log(f[0] / f[1]))
            x = np.array(list(X.values())); co[w] = (np.corrcoef(x[:, 0], x[:, 1])[0, 1], np.corrcoef(x[:, 0], x[:, 2])[0, 1])
        n1 = sum(v[0] >= BARS["E4_corr"] for v in co.values()); n2 = sum(v[0] > v[1] for v in co.values())
        verdict("E4", pl, n1 >= BARS["E4_n"] and n2 == 6, f"correlation of the collection-age change with the effective-rate run >= {BARS['E4_corr']} in {n1} of 6 (>= {BARS['E4_n']}) and above the "
                f"fixed-kappa0 model's in {n2} of 6 (= 6): " + "; ".join(f"{w} {v[0]:.2f}/{v[1]:.2f}" for w, v in co.items()))
        m = np.array(M); h = m[m[:, 0] >= BARS["E5_margin"]]; lo = m[m[:, 0] < BARS["E5_margin"]]
        verdict("E5", pl, len(h) > 0 and h[:, 1].mean() <= BARS["E5"], f"nominal fleet margin >= 10% ({len(h)} of {len(m)} pairs): blind-fleet mean loss {100*h[:,1].mean() if len(h) else float('nan'):.2f}% "
                f"(<= {100*BARS['E5']:.1f}%), moves {100*h[:,2].mean() if len(h) else float('nan'):.1f}%; margin below 10%: {100*lo[:,1].mean() if len(lo) else float('nan'):.2f}%, {100*lo[:,2].mean() if len(lo) else float('nan'):.1f}%")
    L.append(f"VERDICTS {sum(V)} of {len(V)} passed"); out = "\n".join(L); print(out)
    pre = os.path.join(HERE, f"dev_t22_replay{part}_") if dev else path(part, "")
    open(pre + "score.txt", "w").write(out + "\n")
    with open(pre + "choices.csv", "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["part", "planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "channel", "b_opt", "K_opt", "b_nom", "K_nom", "reg_nom",
                                         "b_eff", "K_eff", "reg_eff", "b_JE", "K_JE", "reg_JE", "fleet_margin", "blind_fleet_loss"]); wr.writerows(CH)


if __name__ == "__main__":
    c, part = sys.argv[1], sys.argv[2]
    if c == "run": run(part, int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2)
    elif c == "score": score(part)
    elif c == "dev": score(part, dev=True)

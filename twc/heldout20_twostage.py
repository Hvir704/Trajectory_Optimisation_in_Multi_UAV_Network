"""TWC held-out test 20: two-stage design under channel uncertainty (fleet before deployment, split on site).
Protocol: twc/HELDOUT20_TWOSTAGE.md. Simulation code is test 19's, imported unchanged (heldout19_channels.work,
jobs, run_all, load_runs, screen, evaluate); only the seeds differ (252 part a, 253 part b).
  python twc/heldout20_twostage.py count a|b
  python twc/heldout20_twostage.py run a|b --procs N             (resumable)
  python twc/heldout20_twostage.py score a|b --procs N
  python twc/heldout20_twostage.py replay a|b --procs N          (the scorer on test 19's SEEN runs; dev only)
Verdicts per planner (cyc = C4, cluster_patrol) and part:
  T1 nominal fleet from Algorithm 2 (screen-10 in the nominal channel), split re-chosen at that fleet in the actual
     channel (all ten splits simulated): mean regret over (question, faded world) <= 1.5%
  T2 price of not knowing the channel: P1 = min over the grid of the worst-case regret over all seven worlds;
     median over questions >= 1.0%
  T3 two-stage robust fleet K2 = argmin_K max_w min_beta r_w(beta, K) equals the nominal-optimal fleet in >= 85% of
     questions
  T4 mean over questions of max_w min_beta r_w(beta, K_N) < mean of max_w min_K r_w(beta_N, K)  ((beta_N, K_N) =
     nominal-channel optimum): fixing the fleet loses less than fixing the split
Per faded world and part:
  T5 collection-optimal fleet at a fixed split unchanged from the nominal world in >= 60% of (instance, split) pairs
Secondary (reported, not verdicts): screen-10 regret per world (replication of test 19 H1), nominal-design cost."""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19

SEEDS = {"a": 252, "b": 253}
WORLDS = t19.WORLDS; FADED = t19.FADED
BARS = dict(T1=0.015, T2=0.010, T3=0.85, T5=0.60)


def part_params(part, replay=False):
    P = dict(t19.PART[part])
    if not replay: P["SEEDS"] = [SEEDS[part]]
    return P


def files(part, replay=False):
    if replay:
        return (os.path.join(HERE, f"heldout19{part}_runs.csv"), os.path.join(HERE, f"dev_t20_replay19{part}_score.txt"))
    return (os.path.join(HERE, f"heldout20{part}_runs.csv"), os.path.join(HERE, f"heldout20{part}_score.txt"))


def regrets(cu):
    best = min(cu.values()); return {x: cu[x] / best - 1 for x in cu}


def argmin(d): return min(sorted(d), key=lambda x: (d[x], x))


def question(task):
    """All quantities of one design question (full grids in every world)."""
    key, cuW, cW = task
    t19._setup()
    from theory_v3 import field
    pl, lay, M, E, s, ga, Wt, gb, env = key
    p, F = field(lay, M, E, t19.side(lay), s)
    R = {w: regrets(cuW[w]) for w in WORLDS}; X = sorted(cuW["N"]); Ks = sorted({k for _, k in X})
    xN = argmin(cuW["N"]); bN, KN = xN
    xA, _ = t19.screen(p, F, cuW["N"], cW["N"], Wt, ga, gb, env, None); KA = xA[1]
    t1 = []
    for w in FADED:
        bs = [b for b, k in X if k == KA]
        t1.append(R[w][(min(bs, key=lambda b: (cuW[w][(b, KA)], b)), KA)])
    P1 = min(max(R[w][x] for w in WORLDS) for x in X)
    r2 = lambda K, w: min(R[w][x] for x in X if x[1] == K)
    K2 = min(Ks, key=lambda K: (max(r2(K, w) for w in WORLDS), K))
    fleet_fixed = max(r2(KN, w) for w in WORLDS)
    split_fixed = max(min(R[w][x] for x in X if x[0] == bN) for w in WORLDS)
    sc = {}
    for w in WORLDS:
        xs, _ = t19.screen(p, F, cuW[w], cW[w], Wt, ga, gb, env, t19.CH[w]); sc[w] = R[w][xs]
    nominal = {w: R[w][xN] for w in FADED}
    return key, dict(t1=t1, P1=P1, K2eq=K2 == KN, fleet_fixed=fleet_fixed, split_fixed=split_fixed, screen=sc,
                     nominal=nominal, KA_eq_KN=KA == KN)


def collection_stability(col):
    out = {w: [0, 0] for w in FADED}
    for inst in sorted(col["N"]):
        cN = col["N"][inst]
        for b in t19.BETAS:
            Ks = sorted(k for bb, k in cN if bb == b)
            if len(Ks) < 3: continue
            KN = min(Ks, key=lambda K: (cN[(b, K)], K))
            for w in FADED:
                cw = col[w].get(inst, {})
                if not all((b, K) in cw for K in Ks): continue
                out[w][0] += min(Ks, key=lambda K: (cw[(b, K)], K)) == KN; out[w][1] += 1
    return out


def score(part, procs, replay=False):
    from multiprocessing import Pool
    P = part_params(part, replay); runs, out = files(part, replay)
    sim, col = t19.load_runs(P, runs)
    tasks = []; L = []
    for key in sorted(sim["N"]):
        if not all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in WORLDS):
            L.append(f"incomplete {key}"); continue
        tasks.append((key, {w: sim[w][key] for w in WORLDS}, {w: col[w][key[:7]] for w in WORLDS}))
    with Pool(procs) as pool: res = dict(pool.imap_unordered(question, tasks, chunksize=2))
    head = (f"TWC held-out test 20{part}{' REPLAY ON TEST 19 (seen; development only)' if replay else ''} "
            f"(seeds {P['SEEDS']}; worlds {WORLDS}); {len(res)} design questions with full grids in every world.")
    V = []
    for pl in t19.PLANNERS:
        rr = [res[k] for k in sorted(res) if k[0] == pl]
        if not rr: continue
        t1 = np.mean([x for r in rr for x in r["t1"]]); P1 = np.median([r["P1"] for r in rr])
        k2 = np.mean([r["K2eq"] for r in rr]); ff = np.mean([r["fleet_fixed"] for r in rr]); sf = np.mean([r["split_fixed"] for r in rr])
        V.append((pl, "T1", t1 <= BARS["T1"], f"nominal fleet (Algorithm 2), split re-chosen in the actual channel: mean regret {t1*100:.2f}% <= {BARS['T1']*100:.1f}% "
                  f"(max {max(x for r in rr for x in r['t1'])*100:.1f}%; Algorithm 2's fleet = nominal-optimal fleet in {np.mean([r['KA_eq_KN'] for r in rr])*100:.0f}%)"))
        V.append((pl, "T2", P1 >= BARS["T2"], f"price of not knowing the channel P1: median {P1*100:.2f}% >= {BARS['T2']*100:.1f}% "
                  f"(mean {np.mean([r['P1'] for r in rr])*100:.2f}%, max {max(r['P1'] for r in rr)*100:.1f}%)"))
        V.append((pl, "T3", k2 >= BARS["T3"], f"two-stage robust fleet = nominal-optimal fleet in {k2*100:.0f}% >= {BARS['T3']*100:.0f}%"))
        V.append((pl, "T4", ff < sf, f"worst-case regret, fleet fixed / split re-chosen mean {ff*100:.2f}% < split fixed / fleet re-chosen mean {sf*100:.2f}%"))
    stab = collection_stability(col)
    for w in FADED:
        a, n = stab[w]
        V.append(("both", f"T5 {w}", n > 0 and a / n >= BARS["T5"], f"collection-optimal fleet unchanged from N: {a}/{n} ({a/max(n,1)*100:.0f}%) >= {BARS['T5']*100:.0f}%"))
    L = [head] + [f"{pl:15s} {v:6s} {'PASS' if ok else 'FAIL'}  {txt}" for pl, v, ok, txt in V] + L
    L.append(f"verdicts: {sum(ok for _, _, ok, _ in V)}/{len(V)} pass")
    L.append("secondary (not verdicts): screen-10 mean regret per world / nominal design mean regret per faded world")
    for pl in t19.PLANNERS:
        rr = [res[k] for k in sorted(res) if k[0] == pl]
        L.append(f"  {pl:15s} screen-10: " + ", ".join(f"{w} {np.mean([r['screen'][w] for r in rr])*100:.2f}%" for w in WORLDS))
        L.append(f"  {pl:15s} nominal:   " + ", ".join(f"{w} {np.mean([r['nominal'][w] for r in rr])*100:.2f}%" for w in FADED))
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
    with open(out.replace("_score.txt", "_choices.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "P1", "K2eq",
                                          "fleet_fixed", "split_fixed"] + [f"t1_{w}" for w in FADED])
        for k in sorted(res):
            r = res[k]; wr.writerow(list(k) + [round(r["P1"], 6), int(r["K2eq"]), round(r["fleet_fixed"], 6),
                                               round(r["split_fixed"], 6)] + [round(x, 6) for x in r["t1"]])


if __name__ == "__main__":
    cmd, part = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if cmd == "count": print(len(t19.jobs(part_params(part))), "simulations")
    elif cmd == "run": t19.run_all(t19.jobs(part_params(part)), files(part)[0], procs)
    elif cmd == "score": score(part, procs)
    elif cmd == "replay": score(part, procs, replay=True)

"""TWC held-out test 21: test 20 on more seeds (spread across sensor fields). Protocol: twc/HELDOUT21_SEEDS.md.
Simulation: heldout19_channels (work, jobs, run_all, load_runs), unchanged; per-question scoring: heldout20_twostage.question
and collection_stability, unchanged; bars: test 20's (heldout20_twostage.BARS), unchanged.
Seeds: part a (paper layout) 254, 255, 256; part b (measured Chicago layout) 257, 258, 259. One runs file per seed.
  python twc/heldout21_seeds.py run [a|b|all] --procs N     (resumable; a's seeds first)
  python twc/heldout21_seeds.py score a|b --procs N
Verdicts per part (32 in all):
  T1-T4 per planner, pooled over the three seeds, with test 20's definitions and bars (16)
  T5 per faded world, pooled over the three seeds (12)
  S1 per planner: T1's bar holds in each of the three seeds separately (4)
Secondary: per-seed values of T1-T4 for the three new seeds and test 20's seed, with the mean and a 95% t-interval
over the four seeds of each layout."""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import heldout20_twostage as h20

SEEDS = {"a": [254, 255, 256], "b": [257, 258, 259]}
T20SEED = {"a": 252, "b": 253}
BARS = h20.BARS
TCRIT = {3: 4.303, 4: 3.182}   # two-sided 95% t quantiles for n - 1 = 2, 3 degrees of freedom


def P_of(part, seed):
    P = dict(t19.PART[part]); P["SEEDS"] = [seed]; return P


def runs_path(part, seed): return os.path.join(HERE, f"heldout21{part}_s{seed}_runs.csv")


def run(parts, procs):
    for part in parts:
        for s in SEEDS[part]:
            print(f"== part {part} seed {s}", flush=True)
            t19.run_all(t19.jobs(P_of(part, s)), runs_path(part, s), procs)


def seed_results(part, seed, procs):
    from multiprocessing import Pool
    sim, col = t19.load_runs(P_of(part, seed), runs_path(part, seed))
    tasks = []
    for key in sorted(sim["N"]):
        if all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in h20.WORLDS):
            tasks.append((key, {w: sim[w][key] for w in h20.WORLDS}, {w: col[w][key[:7]] for w in h20.WORLDS}))
    with Pool(procs) as pool: res = dict(pool.imap_unordered(h20.question, tasks, chunksize=2))
    return res, h20.collection_stability(col)


def summarise(rr):
    return dict(T1=float(np.mean([x for r in rr for x in r["t1"]])), T2=float(np.median([r["P1"] for r in rr])),
                T3=float(np.mean([r["K2eq"] for r in rr])), FF=float(np.mean([r["fleet_fixed"] for r in rr])),
                SF=float(np.mean([r["split_fixed"] for r in rr])), n=len(rr))


def t20_seed(part):
    """Per-planner summaries for test 20's seed, from its committed choices file (same definitions)."""
    out = {}
    rows = list(csv.DictReader(open(os.path.join(HERE, f"heldout20{part}_choices.csv"))))
    for pl in t19.PLANNERS:
        rr = [dict(t1=[float(r[f"t1_{w}"]) for w in h20.FADED], P1=float(r["P1"]), K2eq=int(r["K2eq"]),
                   fleet_fixed=float(r["fleet_fixed"]), split_fixed=float(r["split_fixed"])) for r in rows if r["planner"] == pl]
        if rr: out[pl] = summarise(rr)
    return out


def score(part, procs):
    per = {}; stab_all = {w: [0, 0] for w in h20.FADED}; allres = {}
    for s in SEEDS[part]:
        res, stab = seed_results(part, s, procs); per[s] = res
        for w in h20.FADED:
            stab_all[w][0] += stab[w][0]; stab_all[w][1] += stab[w][1]
        for k, v in res.items(): allres[k] = v
    out = os.path.join(HERE, f"heldout21{part}_score.txt")
    L = [f"TWC held-out test 21{part} (seeds {SEEDS[part]}; test 20's design, scorer and bars); "
         f"{len(allres)} design questions with full grids in every world."]
    V = []
    for pl in t19.PLANNERS:
        rr = [allres[k] for k in sorted(allres) if k[0] == pl]
        if not rr: continue
        S = summarise(rr)
        V.append((pl, "T1", S["T1"] <= BARS["T1"], f"two-stage mean regret {S['T1']*100:.2f}% <= {BARS['T1']*100:.1f}%"))
        V.append((pl, "T2", S["T2"] >= BARS["T2"], f"price of not knowing the channel, median {S['T2']*100:.2f}% >= {BARS['T2']*100:.1f}%"))
        V.append((pl, "T3", S["T3"] >= BARS["T3"], f"robust fleet = nominal-optimal fleet in {S['T3']*100:.0f}% >= {BARS['T3']*100:.0f}%"))
        V.append((pl, "T4", S["FF"] < S["SF"], f"fleet fixed {S['FF']*100:.2f}% < split fixed {S['SF']*100:.2f}% (mean worst case)"))
        seeds_t1 = [summarise([per[s][k] for k in per[s] if k[0] == pl])["T1"] for s in SEEDS[part]]
        V.append((pl, "S1", all(x <= BARS["T1"] for x in seeds_t1),
                  "T1 bar in every seed: " + ", ".join(f"{s} {x*100:.2f}%" for s, x in zip(SEEDS[part], seeds_t1))))
    for w in h20.FADED:
        a, n = stab_all[w]
        V.append(("both", f"T5 {w}", n > 0 and a / n >= BARS["T5"], f"collection-optimal fleet unchanged from N: {a}/{n} ({a/max(n,1)*100:.0f}%) >= {BARS['T5']*100:.0f}%"))
    L += [f"{pl:15s} {v:6s} {'PASS' if ok else 'FAIL'}  {txt}" for pl, v, ok, txt in V]
    L.append(f"verdicts: {sum(ok for _, _, ok, _ in V)}/{len(V)} pass")
    L.append("secondary: per-seed values (test 20's seed included) and mean with 95% t-interval over the four seeds")
    t20 = t20_seed(part)
    for pl in t19.PLANNERS:
        rows = {s: summarise([per[s][k] for k in per[s] if k[0] == pl]) for s in SEEDS[part]}
        if pl in t20: rows[T20SEED[part]] = t20[pl]
        seeds = sorted(rows)
        for m, lab in (("T1", "two-stage regret"), ("T2", "price P1 (median)"), ("T3", "robust fleet = nominal"),
                       ("FF", "fleet fixed"), ("SF", "split fixed")):
            x = np.array([rows[s][m] for s in seeds]); n = len(x)
            half = TCRIT.get(n, 2.0) * x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            sc = 1 if m == "T3" else 100; u = "" if m == "T3" else "%"
            L.append(f"  {pl:15s} {lab:24s} " + ", ".join(f"{s}: {rows[s][m]*sc:.2f}{u}" for s in seeds)
                     + f"  | mean {x.mean()*sc:.2f}{u} +- {half*sc:.2f}{u}")
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
    with open(out.replace("_score.txt", "_choices.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "P1", "K2eq",
                                          "fleet_fixed", "split_fixed"] + [f"t1_{w}" for w in h20.FADED])
        for k in sorted(allres):
            r = allres[k]; wr.writerow(list(k) + [round(r["P1"], 6), int(r["K2eq"]), round(r["fleet_fixed"], 6),
                                                  round(r["split_fixed"], 6)] + [round(x, 6) for x in r["t1"]])


if __name__ == "__main__":
    cmd, part = sys.argv[1], sys.argv[2]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if cmd == "run": run(["a", "b"] if part == "all" else [part], procs)
    elif cmd == "score": score(part, procs)

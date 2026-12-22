"""Post hoc (22 Dec 2026): how much of a nominal-channel run is specific to that run? (DELIVERY_THEORY 10an)
The nominal channel has no randomness: one (instance, split, fleet) gives one number, and the event-driven fleet amplifies
small timing changes. Replicates: the same collection run with the access band multiplied by 1 + eps, eps in {+-0.1%,
+-0.2%} (the hover time changes by at most 0.2%; the mean-rate model's J_c by a similar relative amount, equal for all fleets
to first order). Collection age only, seen seeds (252 paper, 253 Chicago; both planners; all splits and fleets of test 20).
  python twc/nominal_replicates.py run a|b --procs 2     (resumable; nominal_replicates_{a,b}.csv)"""
import csv, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
EPS = [0.001, -0.001, 0.002, -0.002]
HEAD = ["planner", "layout", "M", "Emax", "K", "seed", "Wa", "ga", "eps", "J_c", "secs"]
SEED = {"a": 252, "b": 253}


def work(t):
    j, eps = t; world, pl, lay, M, E, K, s, Wa, ga, _ = j; t0 = time.time()
    r = t19.work((world, pl, lay, M, E, K, s, Wa * (1 + eps), ga, ()))[0]
    return [pl, lay, M, E, K, s, Wa, ga, eps, r["J_del"], round(time.time() - t0, 2)]


def run(part, procs):
    from multiprocessing import Pool
    P = dict(t19.PART[part]); P["SEEDS"] = [SEED[part]]; path = os.path.join(HERE, f"nominal_replicates_{part}.csv")
    key = lambda r: (r[0], r[1], int(r[4]), round(float(r[6]), 1), float(r[7]), float(r[8]))
    done = {key(r) for r in list(csv.reader(open(path)))[1:] if len(r) == len(HEAD)} if os.path.exists(path) else set()
    T = [(j, e) for e in EPS for j in t19.jobs(P) if j[0] == "N"]
    T = [t for t in T if (t[0][1], t[0][2], t[0][5], round(t[0][7], 1), float(t[0][8]), t[1]) not in done]
    print(len(T), "runs", flush=True)
    with open(path, "a", newline="") as f, Pool(procs) as pool:
        wr = csv.writer(f)
        if not done: wr.writerow(HEAD)
        for i, r in enumerate(pool.imap_unordered(work, T, chunksize=4)):
            wr.writerow(r); f.flush()
    print("RUN COMPLETE", flush=True)


if __name__ == "__main__":
    run(sys.argv[2], int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2)

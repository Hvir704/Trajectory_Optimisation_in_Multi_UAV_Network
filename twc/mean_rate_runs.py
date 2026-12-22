"""Post hoc (22 Dec 2026): is a channel's effect on the fleet its mean rate or its randomness? (DELIVERY_THEORY 10an)
World "M:w": the nominal, deterministic simulator with the access rate of every hover equal to channel w's effective rate
C1_eff (what the planners are given in w). The access band is replaced by the band Wa' at which the nominal rate Wa' log2(1 +
ga/Wa') equals C1_eff(w, Wa, K). N -> M:w is the mean-rate effect through the real planner; M:w -> w is the randomness of the
hover times. Collection age only; seen seeds 252 (a) and 253 (b); planners, splits and fleets of test 20.
  python twc/mean_rate_runs.py run a|b --worlds F10,U6,F6 --procs 2    (resumable; mean_rate_{a,b}.csv)"""
import csv, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
import channel_params as cp
HEAD = ["world", "planner", "layout", "M", "Emax", "K", "seed", "Wa", "ga", "C1eff", "Wa_eq", "J_c", "secs"]
SEED = {"a": 252, "b": 253}; _F = {}


def band_for(C, ga):
    lo, hi = 1e-3, 1e10                                    # W log2(1 + g/W) increases in W up to g/ln 2
    if C >= ga / math.log(2): raise ValueError("rate not reachable")
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if mid * math.log2(1 + ga / mid) < C: lo = mid
        else: hi = mid
    return hi


def work(t):
    w, (_, pl, lay, M, E, K, s, Wa, ga, _b) = t; t0 = time.time(); t19._setup()
    if (lay, M, E, s) not in _F:
        from theory_v3 import field
        _F[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
    p, F = _F[(lay, M, E, s)]
    C = cp.c1_model(t19.CH[w], Wa, ga, p, F, K); We = band_for(C, ga)
    r = t19.work(("N", pl, lay, M, E, K, s, We, ga, ()))[0]
    return [w, pl, lay, M, E, K, s, Wa, ga, C, We, r["J_del"], round(time.time() - t0, 2)]


def run(part, worlds, procs):
    from multiprocessing import Pool
    P = dict(t19.PART[part]); P["SEEDS"] = [SEED[part]]; path = os.path.join(HERE, f"mean_rate_{part}.csv")
    done = {(r[0], r[1], int(r[5]), round(float(r[7]), 1), float(r[8])) for r in list(csv.reader(open(path)))[1:] if len(r) == len(HEAD)} if os.path.exists(path) else set()
    T = [(w, j) for w in worlds for j in t19.jobs(P) if j[0] == "N"]
    T = [t for t in T if (t[0], t[1][1], t[1][5], round(t[1][7], 1), float(t[1][8])) not in done]
    print(len(T), "runs", flush=True)
    with open(path, "a", newline="") as f, Pool(procs) as pool:
        wr = csv.writer(f)
        if not done: wr.writerow(HEAD)
        for r in pool.imap_unordered(work, T, chunksize=4): wr.writerow(r); f.flush()
    print("RUN COMPLETE", flush=True)


if __name__ == "__main__":
    g = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    run(sys.argv[2], g("--worlds", "F10,U6,F6").split(","), int(g("--procs", "2")))

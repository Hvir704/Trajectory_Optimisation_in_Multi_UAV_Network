"""A reference that was MISSING (26 Dec 2026): staggered common split. Our designs put the backhaul slices of one station where the others upload; a designer can do that without any search: every station gets b backhaul slices of its own (b = 1 .. S // G), used for uploads
(form T) or left empty (form X) by all others, everything else uploads. b, the energy rule (by load; our start rule; the workload rule) and the fleets are tuned exactly as for C and C2. Post hoc on the 41 settings of test 28 and the 18 of its development.
python twc/check_staggered.py"""
import csv, json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np; from multiprocessing import Pool
import heldout28_fading as h
def maps(G, S, form):
    for b in range(1, S // G + 1):
        U = np.ones((G, S), int)
        for g in range(G):
            U[g, g * b:(g + 1) * b] = 2
            if form == "X": U[[j for j in range(G) if j != g], g * b:(g + 1) * b] = 0
        if (U == 1).sum(1).min() > 0: yield b, U
def staggered(n):
    from check_log_design import start, grid, J1; from check_log_reference import tune; from check_workload_rule import divide
    best = {}; us = [grid(n.m / n.m.sum())]
    for form in "TX":
        z = (np.inf, None)
        for b, U in maps(n.G, n.S, form):
            for u in us + [start(n, n.S - b, b)[0][1]]: r = tune(n, U, u); z = min(z, (r[0], r[1]), key=lambda t: t[0])
            for N in range(n.G, 6 * n.G + 1): K = np.minimum(divide(n.m.astype(float), N), 8); d = (U, K / K.sum(), K); z = min(z, (J1(n, d), d), key=lambda t: t[0])
        best[form] = z[1]
    return best
def job(k):
    import network_f as nf; from check_log_links import full
    n = nf.NetF(*k[1:]); r = {}
    for f, d in staggered(n).items(): J, ok = full(n, d); r[f] = (100 * np.log(J), int(ok), [np.asarray(x).tolist() for x in d])
    return k, r, n.runs
if __name__ == "__main__":
    print(__doc__)
    with Pool(2) as p: Z = p.map(job, h.REG + h.DEV, chunksize=1)
    json.dump(Z, open(os.path.join(HERE, "check_staggered_data.json"), "w")); S = {**h.load(os.path.join(HERE, "heldout28_runs.csv")), **h.load(os.path.join(HERE, "dev_t28_runs.csv"))}; key = lambda k: tuple(str(x) for x in k)
    for nm, q in (("test 28", Z[:len(h.REG)]), ("development", Z[len(h.REG):])):
        W = np.array([k[6] for k, _, _ in q]); g = lambda m: np.array([S[key(k)]["network", m][0] for k, _, _ in q]); T, X = (np.array([r[f][0] for _, r, _ in q]) for f in "TX"); old = np.min([g("C 0"), g("C2 0"), g("rule 0")], 0); st = np.minimum(T, X); new = np.minimum(old, st)
        print(f"{nm}, {len(q)} settings; 100 ln, mean / median | by band"); by = lambda x: f"{x.mean():+6.1f} / {np.median(x):+6.1f} | " + " ".join(f"{int(v/1e3)}: {x[W == v].mean():+.1f}" for v in sorted(set(W)))
        print("  staggered minus old reference      ", by(st - old), f"| T better than X in {int((T < X).sum())}; staggered better than the old reference in {int((st < old).sum())}; all served {sum(r['T'][1] for _, r, _ in q)}, {sum(r['X'][1] for _, r, _ in q)}")
        for m in ("one 40", "light 10", "grey 40", "grey 80", "grey 160", "tpe 160", "smac 160"): x = g(m) - new; print(f"  {m:9s} minus the NEW reference   ", by(x), f"| worse by more than 1 in {int((x > 1).sum())}, better in {int((x < 0).sum())}")

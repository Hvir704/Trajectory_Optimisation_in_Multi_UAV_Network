"""Headroom of a band split that changes over time (25 Dec 2026; exploratory, SEEN seeds 252, 253; nominal channel).
Genie: access AND backhaul each have the whole band W_t at all times. No split beta(t), whatever it depends on, gives either link more, so with the same planners the genie age estimates
the most that a dynamic split could reach (an estimate, not a proof: the planners' age is not exactly monotone in the access rate).
J* = best fixed (beta, K) of test 20's grid. Also: genie access only (whole band for access, backhaul as in the best fixed split's share) and genie backhaul only.
  python twc/check_dynamic_headroom.py > twc/check_dynamic_headroom.txt    (rows: check_dynamic_headroom_rows.csv)"""
import contextlib, csv, io, math, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import heldout19_channels as t19
from heldout24_upper import tasks, am


def job(a):
    import fast_uavj, fast_relay
    fast_uavj.install(); fast_relay.install(); t19._setup()
    pl, cell, K, s, W, ga, bhs = a
    with contextlib.redirect_stdout(io.StringIO()):
        o = t19.work(("N", pl, *cell, K, s, W, ga, [(W, 10 * math.log10(g / W), e) for g, e in bhs]))
    return (pl, *cell, K, s, W, ga), o[0]["J_del"], {b: r["J_del"] for b, r in zip(bhs, o[1:])}


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); rows = []
    for part, s, fn in (("a", 252, "heldout20a_runs.csv"), ("b", 253, "heldout20b_runs.csv")):
        P = dict(t19.PART[part], SEEDS=[s]); T = tasks(*t19.load_runs(P, os.path.join(HERE, fn))); Q = {k: (cu["N"], c["N"]) for k, cu, c in T}
        cell = next(iter(Q))[1:4]; Ks = sorted({q[1] for q in next(iter(Q.values()))[0]}); bhs = sorted({(k[7], k[8]) for k in Q})
        JB = [(pl, cell, K, s, W, ga, bhs) for pl in t19.PLANNERS for K in Ks for W in sorted({k[6] for k in Q}) for ga in sorted({k[5] for k in Q})]
        with Pool(2) as p: G = {k: (c, d) for k, c, d in p.imap_unordered(job, JB)}
        for k, (J, C) in Q.items():
            pl, lay, M, E, sd, ga, W, gb, env = k; b, K = am(J); js = J[(b, K)]; g = min((G[(pl, lay, M, E, k2, sd, W, ga)][1][(gb, env)], k2) for k2 in Ks); gc = min(G[(pl, lay, M, E, k2, sd, W, ga)][0] for k2 in Ks)
            rows.append([pl, lay, ga, W, gb, env, b, K, js, g[0], g[1], gc, 100 * (1 - g[0] / js), 100 * (js - C[(b, K)]) / js])
    with open(os.path.join(HERE, "check_dynamic_headroom_rows.csv"), "w", newline="") as fh: w = csv.writer(fh); w.writerow("planner layout ga Wt gb env beta K J_fixed J_genie K_genie Jc_genie headroom_pct penalty_pct".split()); w.writerows(rows)
    A = lambda f: np.array([r[12] for r in rows if f(r)])
    f = lambda n, x: print(f"{n:52s} n {len(x):3d}: headroom median {np.median(x):5.1f}%, mean {x.mean():5.1f}%, range {x.min():5.1f} to {x.max():5.1f}%; above 3% in {100*np.mean(x > 3):3.0f}%, above 10% in {100*np.mean(x > 10):3.0f}%")
    f("all", A(lambda r: True))
    for pl in t19.PLANNERS:
        for lay in ("paper", "real:chicago_aot"): f(f"{pl} {lay}", A(lambda r: r[0] == pl and r[1] == lay))
    for W in (2e5, 1e6):
        for ga in (1e7, 1e8, 1e9):
            for gb in (1e6, 1e7, 1e8, 1e10):
                x = A(lambda r: r[3] == W and r[2] == ga and r[4] == gb)
                if len(x): f(f"W_t {W/1e3:.0f} kHz, g_a {ga:.0e}, g_b {gb:.0e}", x)

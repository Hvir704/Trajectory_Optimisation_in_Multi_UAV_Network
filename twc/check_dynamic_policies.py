"""What can be reached with a band division that changes while the UAVs fly? (25 Dec 2026, exploratory, seen seeds, coupled probe simulator dyn/coupled.c.)
For every setting the best fleet K is taken for each policy: fixed split (ten splits); idle rule (an idle link's band goes to the other; ten splits when both are active, and 0.98);
price rule (all shares free, weight th = 1: nothing tuned; also th best of 5); price rule with equal backhaul shares; max-weight on backlogs (best of 5 weights); genie (whole band for both links).
  python twc/check_dynamic_policies.py > twc/check_dynamic_policies.txt     (rows: check_dynamic_policies_rows.csv)"""
import csv, os, sys
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from coupled import run, FIXED, IDLE, PRICE, PRICE_EQ, GENIE, MAXW
BS = (.1, .2, .3, .35, .4, .5, .6, .7, .8, .9); TH = (.25, .5, 1., 2., 4.); TW = (.1, .3, 1., 3., 10.)
CELLS = [("paper", 100, 1.5e6, (252, 254)), ("paper", 100, 2.17e6, (252, 254)), ("real:chicago_aot", 93, 3.46e6, (253, 257)), ("real:chicago_aot", 93, 5.0e6, (253, 257))]


def one(a):
    lay, M, E, s, W, ga, gb = a; Ks = range(2, 9); f = lambda pol, prm, key: min((run(lay, M, E, s, K, W, ga, gb, pol, **{key: x})["J"], K, x) for K in Ks for x in prm)
    r = dict(fixed=f(FIXED, BS, "b"), idle=f(IDLE, BS + (.98,), "b"), price1=f(PRICE, (1.,), "th"), price=f(PRICE, TH, "th"), priceeq1=f(PRICE_EQ, (1.,), "th"), maxw=f(MAXW, TW, "th"), genie=f(GENIE, (.5,), "b"))
    return a, r


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); T = [(l, M, E, s, W, ga, gb) for l, M, E, ss in CELLS for s in ss for W in (1e5, 2e5, 5e5, 1e6) for ga in (1e7, 1e8, 1e9) for gb in (1e6, 1e7, 1e8, 1e10)]
    import json; part = "/home/claude/out/dynpol.jsonl"; R = [(tuple(a), r) for a, r in map(json.loads, open(part))] if os.path.exists(part) else []; done = {a for a, _ in R}
    with Pool(2) as p, open(part, "a") as fh:
        for a, r in p.imap_unordered(one, [t for t in T if t not in done], chunksize=1): R.append((a, r)); fh.write(json.dumps([a, r]) + "\n"); fh.flush()
    R.sort(key=lambda x: T.index(x[0]))
    nm = list(R[0][1])
    with open(os.path.join(HERE, "check_dynamic_policies_rows.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow("layout M Emax seed W ga gb".split() + [f"{a}_{b}" for a in nm for b in ("J", "K", "par")]); w.writerows([list(a) + [x for n in nm for x in r[n]] for a, r in R])
    g = lambda n, f, ref="fixed": np.array([100 * np.log(r[n][0] / r[ref][0]) for a, r in R if f(a)])
    print(f"{len(R)} settings. Change of the age against the best fixed split (100 ln, negative = better): mean [median]; last: price rule (nothing tuned) against the best idle rule")
    def line(t, f):
        d = g("price1", f, "idle"); print(f"{t:44s} n {len(d):3d}: " + "; ".join(f"{n} {g(n, f).mean():6.1f} [{np.median(g(n, f)):6.1f}]" for n in nm[1:]) + f"; price1 - idle {d.mean():5.1f} [{np.median(d):5.1f}], better in {100*np.mean(d < 0):.0f}%")
    line("all", lambda a: True)
    for c in CELLS: line(f"{c[0]} {c[2]/1e6:.2f} MJ", lambda a: a[0] == c[0] and a[2] == c[2])
    for W in (1e5, 2e5, 5e5, 1e6): line(f"W {W/1e3:.0f} kHz", lambda a: a[4] == W)
    for ga in (1e7, 1e8, 1e9): line(f"g_a {ga:.0e}", lambda a: a[5] == ga)
    for gb in (1e6, 1e7, 1e8, 1e10): line(f"g_b {gb:.0e}", lambda a: a[6] == gb)
    from collections import Counter
    print("best split of the idle rule when both links are active:", dict(sorted(Counter(r["idle"][2] for _, r in R).items()))); print("best weight of the price rule:", dict(sorted(Counter(r["price"][2] for _, r in R).items())))
    print("fleet K, policy minus fixed:", {n: dict(sorted(Counter(r[n][1] - r["fixed"][1] for _, r in R).items())) for n in ("idle", "price1", "genie")})

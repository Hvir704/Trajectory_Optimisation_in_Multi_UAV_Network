"""Check round TWC (task 5): does the WSPT-SIC scheduler (check_delivery_converse2.relay_wspt) deliver each sensor's
samples in order? (The LP bounds in-order schemes only; an out-of-order achievable schedule is still a valid
achievable value, but is not covered by the bound.) Also re-checks the SIC rates against the MAC region.
  python twc/checks_twc/ck_wspt_order.py > twc/checks_twc/ck_wspt_order.txt"""
import os, sys, math
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from check_delivery_converse2 import sim_trace, penalty_weights, relay_wspt
from check_delivery_converse3 import questions
import delivery as dv
n = 0
for part, key, core, bh in questions():
    if key[7] not in (1e6, 1e7) or n >= 4: continue
    n += 1; sim = sim_trace(core); tr = sim.trace; vis = dv.visits(tr)
    v = penalty_weights(vis, sim.field.wi_base, sim.p.T_burnin, sim.p.T_horizon)
    out = relay_wspt(tr, sim.records, *bh, tuple(sim.p.home), vis, v, sic=True)
    by = defaultdict(list)
    for j, td, ta in out: by[j].append((ta, td))
    inv = sum(sum(1 for (a1, d1), (a2, d2) in zip(sorted(L), sorted(L)[1:]) if d2 < d1 - 1e-9) for L in by.values())
    print(f"{part} {key[0]:14s} gb {key[7]:.0e}: {len(out)} deliveries, consecutive out-of-order pairs per sensor: {inv}", flush=True)
# SIC rate check: rates of the decode order sum to the sum capacity and each subset is inside the region
rng = np.random.default_rng(0); worst = 0.0
for _ in range(2000):
    s = rng.lognormal(0, 2, size=rng.integers(2, 5)); order = list(range(len(s))); rng.shuffle(order)
    r = {k: math.log2(1 + s[k] / (1 + sum(s[k2] for k2 in order[i + 1:]))) for i, k in enumerate(order)}
    for m in range(1, 2 ** len(s)):
        S = [k for k in range(len(s)) if m >> k & 1]
        worst = max(worst, sum(r[k] for k in S) - math.log2(1 + sum(s[k] for k in S)))
print(f"SIC rates: max violation of any MAC subset constraint over 2000 random draws: {worst:.2e} (<= 0 means inside the region)")

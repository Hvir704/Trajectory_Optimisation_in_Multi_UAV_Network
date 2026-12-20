"""Independent loader for the held-out runs CSVs (check round TWC, 20 Dec 2026).
Written from the CSV headers only; imports no project scorer or verify script.
A design question is (planner, layout, M, Emax, seed, ga, Wt, gb, env); a grid point is (beta, K).
J = J_del of the 'relay' row, Jc = J_del of the 'collect' row with the same collection key."""
import math
from collections import defaultdict
import pandas as pd

BETAS10 = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def c1(Wa, ga):
    return Wa * math.log2(1.0 + ga / Wa)


def gb_of(snr_db, Wb):
    return 10 ** round(math.log10(10 ** (snr_db / 10.0) * Wb))


def load_sim1(path, gas, Wts, betas=BETAS10, mode="relay"):
    """tests 13-17 format (no world column; access identified by C1)."""
    d = pd.read_csv(path)
    # map (rounded C1, Wb) -> list of (beta, Wt, ga)
    acc = defaultdict(list)
    for ga in gas:
        for Wt in Wts:
            for b in betas:
                acc[(round(c1(b * Wt, ga), 1), round((1 - b) * Wt))].append((b, Wt, ga))
    accC = defaultdict(set)
    for ga in gas:
        for Wt in Wts:
            for b in betas:
                accC[round(c1(b * Wt, ga), 1)].add((b, Wt, ga))
    J = defaultdict(dict); Jc = defaultdict(dict); miss = 0
    col = {}
    for r in d[d["mode"] == "collect"].itertuples(index=False):
        col[(r.planner, r.layout, r.M, r.Emax, r.K, r.seed, round(r.C1, 1))] = r.J_del
    for r in d[d["mode"] == mode].itertuples(index=False):
        key = (round(r.C1, 1), round(r.Wb))
        if key not in acc:
            miss += 1; continue
        gb = gb_of(r.snr1km_db, r.Wb)
        for (b, Wt, ga) in acc[key]:
            q = (r.planner, r.layout, r.M, r.Emax, r.seed, ga, Wt, gb, r.env)
            J[q][(b, int(r.K))] = r.J_del
            Jc[q][(b, int(r.K))] = col.get((r.planner, r.layout, r.M, r.Emax, r.K, r.seed, round(r.C1, 1)))
    return J, Jc, miss


def load_worlds(path):
    """tests 18-21 format (world, Wa, ga columns)."""
    d = pd.read_csv(path)
    J = defaultdict(lambda: defaultdict(dict)); Jc = defaultdict(lambda: defaultdict(dict))
    col = {}
    for r in d[d["mode"] == "collect"].itertuples(index=False):
        col[(r.world, r.planner, r.layout, r.M, r.Emax, r.K, r.seed, r.Wa, r.ga)] = r.J_del
    for r in d[d["mode"] == "relay"].itertuples(index=False):
        Wt = r.Wa + r.Wb; b = round(r.Wa / Wt, 4); gb = gb_of(r.snr1km_db, r.Wb)
        q = (r.planner, r.layout, r.M, r.Emax, r.seed, r.ga, Wt, gb, r.env)
        J[r.world][q][(b, int(r.K))] = r.J_del
        Jc[r.world][q][(b, int(r.K))] = col[(r.world, r.planner, r.layout, r.M, r.Emax, r.K, r.seed, r.Wa, r.ga)]
    return J, Jc, d


def argmin(Jq):
    return min(sorted(Jq), key=lambda x: (Jq[x], x))


def regret(Jq, x):
    return Jq[x] / min(Jq.values()) - 1.0

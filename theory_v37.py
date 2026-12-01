"""theory_v37.py -- v3.7: Gao et al. (`gzz_rev`) sized from Gao's own offline plan.

theory_v36.py is unchanged (registered in test 7). v3.7 = v3.6 except for `gzz_rev`.

Why (diagnosis on test 7's data, THEORY_V3.md section 17): v3.6 models each of Gao's territories as a 2-opt depot tour
flown in sortie-sized runs and, when the territory fits, in ONE sortie. Gao's planner does not do that. Its offline plan
(gzz_planner.build_plan, dwell_mode "rev") packs each territory into round trips with a PLANNED dwell: the full buffer B/R
in the first pass, then min(lam T_1, B)/R with T_1 the first plan's cycle time, which still counts the full-buffer
dwells. The planned dwell is larger than the dwell the UAV meets, so territories that one sortie could cover are split
into two or three round trips, flown one per sortie. Each extra trip adds a depot round trip. On test 7's ring fields
at 3 MJ the measured revisit interval was 25% above v3.6's at the optimum and 46-63% above it one to three UAVs higher,
while Gao's own plan reproduced the measured revisit interval within 1-3% (ring M = 100, seed 140, K = 3-8).

v3.7 for Gao, per fleet size K (served set, stranding and gray-bracket exclusion as in theory_v35/v36):
  * Gao's plan is built exactly as the planner builds it (same CUKK generator, same ACO seeds, same planned dwell), from
    planner-side information only (positions, depot, nominal rate, buffer, link rate, per-UAV energy);
  * UAV k's cycle is its planned round trips (reachable sensors only) flown in sequence, one per sortie, with the dwell
    at the backlog of one cycle: T_k = F_k / (1 - H_k), F_k the planned flight time, H_k = n_k lam / R;
  * served age sum_k W_k T_k / 2 (cyclic visits, unweighted planner); a reachable sensor that the plan leaves out is
    counted as stranded.
No fitted constant. Exact argmin over K = 1..60 with a lower bound that skips plan building:
  T_k >= max(2 max_{i in S_k} r_i, MST(depot + S_k)) / (v (1 - H_k)) on the same CUKK territories (each trip that holds
  sensor i flies >= 2 r_i, and the trips together form a closed walk through the depot and S_k).
Second candidate c2 as in theory_v35 (best size whose stranded count differs by one), evaluated exactly.
Cost: one ACO plan per evaluated size (3-15 s each; about 10 sizes per instance).
"""
import os, pickle, dataclasses
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree


def _mst(P):
    """length of the minimum spanning tree over the points P (any closed walk through them is at least this long)"""
    if len(P) < 2: return 0.0
    D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
    return float(minimum_spanning_tree(D).sum())
import theory_v36
from theory_v35 import KMAX_TERR
from gzz_planner import build_plan, cukk_partition

PLAN_CACHE = None          # optional directory for built plans (research reruns); None = no disk cache


def _plan(p, F, K, seed, tag=None):
    fn = None if (PLAN_CACHE is None or tag is None) else os.path.join(PLAN_CACHE, f"{tag}_K{K}.pkl")
    if fn and os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    pK = dataclasses.replace(p, K=K)
    plan, info = build_plan(F.pos, pK.home, pK, K, seed, "rev")
    if fn:
        pickle.dump((plan, info["labels"]), open(fn, "wb"))
    return plan, info["labels"]


def _setup(p, F, K, horizon=None):
    U = (1 - p.rho) * p.Emax; Es = U / K; r = np.linalg.norm(F.pos - p.home, axis=1)
    keep = r <= p.v * (Es - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
    if keep.sum() < 1: return None
    j = int((~keep).sum())
    if j > 0 and np.any(r[~keep] <= p.v * Es / (2 * p.Pf)): return "gray"
    T = (p.T_horizon if horizon is None else horizon) - p.T_burnin
    return keep, j, p.T_burnin + T / 2, r


def _lower(p, F, K, seed, st):
    keep, j, ts, r = st; w = F.wi_base
    lab = cukk_partition(F.pos, p.home, K, np.random.default_rng(seed * 1_000_003 + 7919 * K + 17))
    tot = ts * w[~keep].sum()
    for k in np.unique(lab):
        idx = np.where((lab == k) & keep)[0]
        if len(idx) == 0: continue
        Hk = len(idx) * p.lam_bits / p.R
        if Hk >= 1: return np.inf
        tot += w[idx].sum() * (max(2 * r[idx].max(), _mst(np.vstack([p.home, F.pos[idx]]))) / p.v / (1 - Hk)) / 2
    return tot


def _value(p, F, K, seed, st, tag=None):
    keep, j, ts, r = st; w = F.wi_base
    plan, lab = _plan(p, F, K, seed, tag)
    tot = ts * w[~keep].sum(); covered = np.zeros(len(r), bool)
    for trips in plan:
        trips = [[i for i in tr if keep[i]] for tr in trips]; idx = [i for tr in trips for i in tr]
        if not idx: continue
        fl = sum(np.linalg.norm(np.diff(np.vstack([p.home, F.pos[tr], p.home]), axis=0), axis=1).sum()
                 for tr in trips if tr) / p.v
        u = np.unique(idx); covered[u] = True
        Hk = len(u) * p.lam_bits / p.R
        if Hk >= 1: return None
        tot += w[u].sum() * fl / (1 - Hk) / 2
    tot += ts * w[keep & ~covered].sum()                       # reachable but left out of the plan: stranded
    return tot


def gao_curve(p, F, seed, Kmax=KMAX_TERR, tag=None, horizon=None):
    """({K: (J, j)} at the sizes evaluated exactly, K_hat, j_hat, c2)."""
    st, lb = {}, {}
    for K in range(1, Kmax + 1):
        x = _setup(p, F, K, horizon)
        if x is None: break
        if isinstance(x, str): continue
        st[K] = x; lb[K] = _lower(p, F, K, seed, x)
    cu = {}; best = np.inf
    for K in sorted(lb, key=lb.get):
        if lb[K] > best: break
        v = _value(p, F, K, seed, st[K], tag)
        if v is None: continue
        cu[K] = (v, st[K][1]); best = min(best, v)
    K = min(cu, key=lambda q: cu[q][0]); j = cu[K][1]
    if K >= Kmax - 1:
        raise RuntimeError(f"Gao plan surrogate optimum at the scan limit K={K}")
    other = [q for q in st if abs(st[q][1] - j) == 1]
    b2 = min([cu[q][0] for q in cu if q in other] or [np.inf])
    for q in sorted(other, key=lb.get):
        if q in cu: continue
        if lb[q] > b2: break
        v = _value(p, F, q, seed, st[q], tag)
        if v is not None:
            cu[q] = (v, st[q][1]); b2 = min(b2, v)
    oth = [(cu[q][0], q) for q in cu if q in other]
    return cu, int(K), int(j), (int(min(oth)[1]) if oth else None)


def rule(p, F, rc, Pb, planner, seed, key=None, horizon=None, tag=None):
    """(K_hat, j_hat, c2): v3.7 for gzz_rev, theory_v36.rule otherwise."""
    if planner != "gzz_rev":
        return theory_v36.rule(p, F, rc, Pb, planner, seed, key=key, horizon=horizon)
    cu, K, j, c2 = gao_curve(p, F, seed, tag=tag, horizon=horizon)
    return K, j, c2

"""theory_v36.py -- v3.6: the territorial surrogate of theory_v35 extended to two published territorial methods.

theory_v35.py is unchanged (it is registered in tests 5 and 6). v3.6 = v3.5 plus two entries in the territorial table,
each fed the method's OWN starting partition and its own visit pattern:
  * Gao et al. (TWC 2023), adapted as `gzz_rev`: CUKK-means territories (k-means whose centroids include the depot),
    computed exactly as gzz_planner.build_plan does (same seeded generator: instance seed and K), cyclic visits
    (unweighted AoI, one round trip per sortie).
  * Liu et al. (IoT-J 2022), adapted as `liu_mpga`: the improved global k-means that seeds Liu's genetic algorithm
    (liu_mpga.improved_kmeans), cyclic visits (each UAV patrols its segment). The GA then improves the partition, so this
    is an approximation, as C4's two starting partitions are for C4.
Per territory the cycle-time model, the one-sortie case, stranding, gray-bracket exclusion and the K scan (<= 60) are
those of theory_v35 (`_territory_age`). The visit order inside a territory is the nearest-neighbour + 2-opt depot tour
(rr_planner.tour_order); Gao's ant-colony trips and Liu's GA order are not modelled.
Not covered: Asghar et al. (class-based persistent coverage); a retrospective check found no reliable gain.

Design history: built on the published methods' retrospective data (seeds 1-12, 216 deployments; THEORY_V3.md section
16), after tests 1-6. Evidence only from a fresh registered test.
"""
import numpy as np
import theory_v35
from theory_v35 import _territory_age, SHARED, TERRITORIAL as TERR35, KMAX_TERR
from rr_planner import tour_order

TERRITORIAL = dict(TERR35)
TERRITORIAL.update({"gzz_rev": (("cukk",), "cyclic"), "liu_mpga": (("ikm",), "cyclic")})
PART_CACHE = {}


def labels(pos, home, K, kind, seed):
    if kind in ("kmeans", "sector"):
        from rr_planner import _kmeans
        from cyclic_sched import sector_labels
        return _kmeans(pos, K, seed=0) if kind == "kmeans" else sector_labels(pos, home, K)
    if kind == "cukk":
        from gzz_planner import cukk_partition
        return cukk_partition(pos, home, K, np.random.default_rng(seed * 1_000_003 + 7919 * K + 17))
    if kind == "ikm":
        from liu_mpga import improved_kmeans
        return improved_kmeans(pos, home, K)
    raise ValueError(kind)


def partition(pos, home, K, kind, seed, key=None):
    ck = None if key is None else key + (K, kind)
    if ck is not None and ck in PART_CACHE: return PART_CACHE[ck]
    lab = np.asarray(labels(pos, home, K, kind, seed))
    out = []
    for k in np.unique(lab):
        idx = np.where(lab == k)[0]
        out.append(idx[tour_order(pos[idx], home)] if len(idx) else idx)
    if ck is not None: PART_CACHE[ck] = out
    return out


def territorial_curve(p, F, planner, seed, Kmax=KMAX_TERR, key=None, horizon=None):
    kinds, alloc = TERRITORIAL[planner]
    U = (1 - p.rho) * p.Emax; pos = F.pos
    r = np.linalg.norm(pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = (p.T_horizon if horizon is None else horizon) - Tb
    curve = {}
    for K in range(1, Kmax + 1):
        Es = U / K
        keep = r <= p.v * (Es - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
        if keep.sum() < 1: break
        j = int((~keep).sum())
        if j > 0 and np.any(r[~keep] <= p.v * Es / (2 * p.Pf)): continue     # gray-bracket exclusion
        stranded = (Tb + T / 2) * w[~keep].sum()
        best = None
        for kind in kinds:
            served = 0.0
            for order in partition(pos, p.home, K, kind, seed, key):
                o = np.array([i for i in order if keep[i]], int)
                if len(o) == 0: continue
                a = _territory_age(p, pos, r, w, lam, o, Es, alloc)
                if a is None: served = None; break
                served += a
            if served is not None and (best is None or served < best): best = served
        if best is not None: curve[K] = (best + stranded, j)
    return curve


def rule(p, F, rc, Pb, planner, seed, key=None, horizon=None):
    """(K_hat, j_hat, c2) as in theory_v35.rule; `seed` is the instance seed (Gao's partition generator uses it)."""
    if planner in SHARED or planner in TERR35:
        return theory_v35.rule(p, F, rc, Pb, planner, key=key, horizon=horizon)
    cu = territorial_curve(p, F, planner, seed, key=key, horizon=horizon)
    K = min(cu, key=lambda q: cu[q][0]); j = cu[K][1]
    if K >= KMAX_TERR - 1:
        raise RuntimeError(f"territorial optimum at the scan limit K={K}: raise KMAX_TERR")
    other = [(v[0], q) for q, v in cu.items() if abs(v[1] - j) == 1]
    return int(K), int(j), (int(min(other)[1]) if other else None)

"""theory_v35.py -- v3.5 fleet-sizing rule: one surrogate per coordination model.

theory_v3.py and theory_v34.py stay byte-identical to their registered versions; this module adds two things.

(a) SHARED FIELD (planners whose UAVs may serve any sensor: the annealer `sa`, the tour patrol `rr_tour`).
    The v3.4 surrogate (served set by full-buffer reach, gray-bracket exclusion, crowding-corrected hop) with the hop
    solved at its fixed point. The map d -> f(d) = d_S / sqrt(1 - min(cap, (K - 1) n(d) / (2 |S|))) is non-increasing
    in d (n(d) falls as the hop grows), so f(d) - d is strictly decreasing and has exactly one root on
    [d_S, d_S / sqrt(1 - cap)]; it is found by bisection (80 halvings). theory_v34.py ran 20 plain iterations, which
    land on a 2-cycle where |f'| > 1 (THEORY_V3.md section 14). Nothing else changes: same cap 0.9, same hover share,
    same n >= 1 floor.

(b) FIXED TERRITORIES (planners in which UAV k serves only its own sensor set S_k: the cluster patrol
    `cluster_patrol`, C4 `cyc`). The pooled visit rate of v3 assumes any UAV can take any sensor; here each territory
    is a separate queue. UAV k cycles through the depot tour of S_k (the planner's own tour order) in sortie-sized
    runs. With usable energy per UAV E_s = U / K, H_k = sum_{i in S_k} lam_i / R (share of the UAV's time spent
    hovering, by data conservation), P*_k = Pf + (Ph - Pf) H_k and an instant battery swap:
      - one sortie covers the territory with energy to spare (E_1 <= E_s): the UAV flies the closed tour and relaunches,
          C_k = (2 r_ends + D_k) / (v (1 - H_k)),
        r_ends = mean distance of the tour's first and last sensor to the depot, D_k = open path length through S_k,
        E_1 = Pf C_k (1 - H_k) + Ph H_k C_k;
      - otherwise the budget binds. The productive share of a sortie is phi_k = 1 - t_k P*_k / E_s, with
        t_k = 2 rbar_k / v and rbar_k the mean depot distance over S_k (runs start and end anywhere on the tour).
        A share phi_k - H_k of the time is spent on hops, so the cycle time is
          C_k = (Lambda_k - m_k Lambda_k / n_k) / (v (phi_k - H_k)).
        Here Lambda_k is the closed loop through S_k, and m_k = C_k P*_k / E_s is the number of sorties per cycle;
        each sortie boundary removes one hop. C_k is solved as a fixed point in m_k.
    Served age: cyclic visits (cluster patrol) W_k C_k / 2 with W_k = sum w; C4's frequency classes approximate the
    square-root allocation, (sum sqrt w)^2 C_k / (2 n_k). Sensors beyond full-buffer reach r_reach(K) are skipped
    and cost (T_b + T/2) w_i, as in v3; they stay in the partition, so a territory may hold no reachable sensor and
    its UAV is idle. Gray set: the planners skip a sensor on its ESTIMATED backlog at arrival
    (dyn_env dwell_est = min((age + f max(T_s, t_c)) lam, B) / R, f the elapsed fraction), not on a full buffer, so a sensor between
    full-buffer reach and flight-only reach v E_s / (2 Pf) is served while its visits are frequent and lost after one
    long gap. Its status is not predictable from the field, so -- as v3.3 does for the shared field -- a fleet size
    with such a sensor is not a candidate (gray-bracket exclusion). At the remaining sizes the surrogate's stranded
    count equals the measured never-served count in 99.5% (C4) / 99.9% (cluster patrol) of swept sizes on tests 1-4.
    Partition: the planner's own initial partition, computed exactly as the planner does: k-means with seed 0
    (rr_planner._kmeans) for the cluster patrol; for C4, which designs from both a k-means and an equal-count
    angular-sector start and deploys the better, the surrogate takes the lower of the two per K.
    No commute estimate (r_c, P_bar) is used: everything comes from the field, the weights and the airframe.

The local check (localcheck.py's procedure) applies unchanged: c1 = the rule's size, c2 = the surrogate's best size
at an adjacent stranding level; fly c +- 1 for both.

Design history (THEORY_V3.md section 15): designed on held-out tests 1-4 (seeds 13-57) after they were run, and
checked on seeds 1-12. Every number about it is on seen data until a fresh registered test.
"""
import math
import numpy as np
import theory_v3
from theory_v3 import tour_len
from rr_planner import _kmeans, tour_order
from cyclic_sched import sector_labels

SHARED = {"sa", "rr_tour"}
TERRITORIAL = {"cluster_patrol": (("kmeans",), "cyclic"), "cyc": (("kmeans", "sector"), "sqrt")}
KMAX_TERR = 60
CAP = 0.9


# ---------------------------------------------------------------------------------------------------- (a) shared field
def _fixed_point(f, d0, hi):
    lo = d0
    if f(lo) - lo <= 0: return lo
    if f(hi) - hi >= 0: return hi
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if f(m) - m > 0: lo = m
        else: hi = m
    return 0.5 * (lo + hi)


def shared_curve(p, F, rc, Pb, Kmax=200, key=None, horizon=None):
    """{K: (J, j)} of the v3.4 surrogate with the crowding hop at its fixed point (gray-bracket exclusion)."""
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v
    r = np.linalg.norm(F.pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = (p.T_horizon if horizon is None else horizon) - Tb
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    tours = {}; curve = {}
    for K in range(1, Kmax + 1):
        reach = p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K)): continue
        if j not in tours:
            ck = None if key is None else key + (j,)
            if ck is not None and ck in theory_v3.TOUR_CACHE: tl = theory_v3.TOUR_CACHE[ck]
            else:
                tl = tour_len(F.pos[keep], p.home)
                if ck is not None: theory_v3.TOUR_CACHE[ck] = tl
            tours[j] = tl / keep.sum()
        S_n = int(keep.sum()); H = lam[keep].sum() / p.R; dS = tours[j]
        h = min(max(H / max(Phi(K), 1e-9), 0.0), 0.95)
        n_of = lambda d: max((U / K - p.Pf * tc) / (Pb * (d / p.v) / (1 - h)), 1.0)
        f = lambda d: dS / math.sqrt(1 - min(CAP, (K - 1) * n_of(d) / (2 * S_n)))
        d = _fixed_point(f, dS, dS / math.sqrt(1 - CAP))
        g = p.v * (Phi(K) - H) / d
        if g <= 0:
            if K > 1 and Phi(K) < Phi(K - 1): break
            continue
        pi = r[keep] / r[keep].mean()
        served = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * g)
        curve[K] = (served + (Tb + T / 2) * w[~keep].sum(), j)
    return curve


# ------------------------------------------------------------------------------------------------ (b) fixed territories
PART_CACHE = {}


def partition(pos, home, K, kind, key=None):
    """the planner's territories at fleet size K, each as its depot-tour order (as rr_planner / cyclic_sched build them)"""
    ck = None if key is None else key + (K, kind)
    if ck is not None and ck in PART_CACHE: return PART_CACHE[ck]
    lab = _kmeans(pos, K, seed=0) if kind == "kmeans" else sector_labels(pos, home, K)
    out = []
    for k in range(K):
        idx = np.where(lab == k)[0]
        out.append(idx[tour_order(pos[idx], home)] if len(idx) else idx)
    if ck is not None: PART_CACHE[ck] = out
    return out


def _territory_age(p, pos, r, w, lam, o, Es, alloc):
    """served age of one territory (sensor ids o in tour order); None if infeasible (hover or commute eats the budget)"""
    n = len(o); P = pos[o]; home = p.home
    D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())
    loop = D + float(np.linalg.norm(P[-1] - P[0])); dk = loop / n
    Hk = lam[o].sum() / p.R
    if Hk >= 1: return None
    Ps = p.Pf + (p.Ph - p.Pf) * Hk
    r_ends = 0.5 * (r[o[0]] + r[o[-1]])
    C1 = (2 * r_ends + D) / p.v / (1 - Hk)
    if p.Pf * C1 * (1 - Hk) + p.Ph * Hk * C1 <= Es:
        Ck = C1                                                   # one sortie covers the territory
    else:
        phi = 1 - (2 * r[o].mean() / p.v) * Ps / Es
        if phi - Hk <= 0: return None
        m = 2.0
        for _ in range(200):
            Ck = max(loop - m * dk, 1e-9) / (p.v * (phi - Hk))
            m_new = max(Ck * Ps / Es, 1.0)
            if abs(m_new - m) < 1e-9: break
            m = 0.5 * (m + m_new)
    return (w[o].sum() * Ck / 2) if alloc == "cyclic" else (np.sqrt(w[o]).sum() ** 2 * Ck / (2 * n))


def territorial_curve(p, F, planner, Kmax=KMAX_TERR, key=None, horizon=None):
    """{K: (J, j)} of the territorial surrogate for `planner` (a key of TERRITORIAL)."""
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
            for order in partition(pos, p.home, K, kind, key):
                o = np.array([i for i in order if keep[i]], int)
                if len(o) == 0: continue                          # idle UAV: its territory holds no reachable sensor
                a = _territory_age(p, pos, r, w, lam, o, Es, alloc)
                if a is None: served = None; break
                served += a
            if served is not None and (best is None or served < best): best = served
        if best is not None: curve[K] = (best + stranded, j)
    return curve


# ---------------------------------------------------------------------------------------------------------- the rule
def curve(p, F, rc, Pb, planner, key=None, horizon=None):
    if planner in SHARED: return shared_curve(p, F, rc, Pb, key=key, horizon=horizon)
    if planner in TERRITORIAL: return territorial_curve(p, F, planner, key=key, horizon=horizon)
    raise ValueError(f"v3.5 has no coordination model for planner {planner!r}")


def rule(p, F, rc, Pb, planner, key=None, horizon=None):
    """(K_hat, j_hat, c2): the rule's fleet size, its stranded count, and the local check's second candidate."""
    cu = curve(p, F, rc, Pb, planner, key=key, horizon=horizon)
    K = min(cu, key=lambda q: cu[q][0]); j = cu[K][1]
    if planner in TERRITORIAL and K >= KMAX_TERR - 1:
        raise RuntimeError(f"territorial optimum at the scan limit K={K}: raise KMAX_TERR")
    other = [(v[0], q) for q, v in cu.items() if abs(v[1] - j) == 1]
    return int(K), int(j), (int(min(other)[1]) if other else None)

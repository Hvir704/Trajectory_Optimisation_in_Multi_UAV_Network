"""Frequency reuse with co-channel interference (probe 6, TWC feasibility; exploratory, not registered).

Link: band W = C1 / log2(1 + SNR0) split into S equal sub-bands; UAV k's territory gets sub-band colour c_k (greedy
max-min distance between co-channel territory centroids). A sensor uploading to the UAV hovering h above it, while a
set A of other sensors upload on the same sub-band, gets
    r = (W/S) log2(1 + S SNR0 / (1 + S SNR0 I)),   I = sum_{j in A} g(|p_j - p_i|),   g(d) = (h^2/(h^2 + d^2))^(alpha/2)
(full transmit power in the sub-band: noise and interference both concentrate by S). S = 1: full reuse of the whole
band; S = K: one sub-band per UAV, no interference (= the 'reserved' scheme, (W/K) log2(1 + K SNR0)).
Mean field (surrogate): territory k' is uploading a fraction q_k' of the time (q_k' = collected_k' / R_k', solved as
a fixed point with the surrogate); the uploading sensor is uniform over the territory. R_k = 1 / E[1/r] by Monte Carlo
over activity and positions (dwell is bits / rate, so the harmonic mean is the planner's rate).
"""
import copy, math
import numpy as np


def gain(d, h=100.0, alpha=2.0):
    return (h * h / (h * h + d * d)) ** (alpha / 2)


def colour(cents, S, home):
    """greedy colouring: territories in order of depot distance; each takes the colour whose nearest co-channel
    centroid is farthest (an unused colour first)."""
    K = len(cents); S = min(S, K)
    order = np.argsort(np.linalg.norm(cents - home, axis=1), kind="stable")
    col = -np.ones(K, int)
    for k in order:
        best, bd = 0, -1.0
        for c in range(S):
            m = col == c
            d = np.inf if not m.any() else float(np.linalg.norm(cents[m] - cents[k], axis=1).min())
            if d > bd + 1e-9: best, bd = c, d
        col[k] = best
    return col


def rate_fn(W, S, snr0, I):
    return (W / S) * np.log2(1.0 + S * snr0 / (1.0 + S * snr0 * I))


def meanfield_rates(pos, parts, col, S, q, W, snr0, h=100.0, alpha=2.0, n_mc=600, seed=0):
    """per-territory planner rate R_k = 1/E[1/r] given activity probabilities q (len K)."""
    rng = np.random.default_rng(seed)
    K = len(parts); S = min(S, K); R = np.full(K, np.nan)
    for k in range(K):
        if len(parts[k]) == 0: continue
        co = [kk for kk in range(K) if kk != k and col[kk] == col[k] and len(parts[kk]) and q[kk] > 0]
        if not co:
            R[k] = float(rate_fn(W, S, snr0, 0.0)); continue
        i = rng.choice(parts[k], n_mc)
        I = np.zeros(n_mc)
        for kk in co:
            act = rng.random(n_mc) < q[kk]
            j = rng.choice(parts[kk], n_mc)
            I += act * gain(np.linalg.norm(pos[j] - pos[i], axis=1), h, alpha)
        R[k] = float(1.0 / np.mean(1.0 / rate_fn(W, S, snr0, I)))
    return R


def c4_curve_reuse(p, F, S_list, C1, snr0, planner="cyc", Kmax=None, key=None, h=100.0, alpha=2.0, iters=30):
    """{S: {K: (J, stranded, collected_frac, mean R)}} from the overflow-aware territorial surrogate with per-territory
    reuse rates (fixed point in the activity q)."""
    import theory_v35 as v35
    from surrogate_c4_ovf import territory
    kinds, alloc = v35.TERRITORIAL[planner]
    Kmax = Kmax or v35.KMAX_TERR
    U = (1 - p.rho) * p.Emax; pos = F.pos
    r = np.linalg.norm(pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb; W = C1 / math.log2(1 + snr0); Lam = lam.sum()
    out = {S: {} for S in S_list}
    for K in range(1, Kmax + 1):
        Es = U / K
        for S in S_list:
            if S > K: continue
            best = None
            for kind in kinds:
                parts = v35.partition(pos, p.home, K, kind, key)
                cents = np.array([pos[o].mean(axis=0) if len(o) else p.home for o in parts])
                col = colour(cents, S, p.home)
                q = np.array([min(0.99, lam[o].sum() / C1) for o in parts])   # start: uncontended activity
                res = None
                for it in range(iters):
                    Rk = meanfield_rates(pos, parts, col, S, q, W, snr0, h, alpha, seed=it)
                    served = coll = 0.0; qn = np.zeros(K); ok = True
                    Ri = np.full(len(r), np.inf)
                    for k, o in enumerate(parts):
                        if len(o): Ri[o] = Rk[k]
                    keep = r <= p.v * (Es - p.Ph * p.B_bits / Ri) / (2 * p.Pf)
                    for k, o in enumerate(parts):
                        oo = np.array([i for i in o if keep[i]], int)
                        if len(oo) == 0: continue
                        qq = copy.copy(p); qq.R = Rk[k]
                        a = territory(qq, pos, r, w, lam, oo, Es, alloc)
                        if a is None: ok = False; break
                        served += a[0]; coll += a[1]; qn[k] = min(0.99, a[1] / Rk[k])
                    if not ok: res = None; break
                    res = (served, coll, keep, float(np.nanmean(Rk)))
                    if np.max(np.abs(qn - q)) < 2e-3: break
                    q = 0.5 * (q + qn)
                if res is None: continue
                served, coll, keep, Rm = res
                if keep.sum() < 1: continue
                J = served + (Tb + T / 2) * w[~keep].sum()
                if best is None or J < best[0]: best = (J, int((~keep).sum()), coll / Lam, Rm)
            if best is not None: out[S][K] = best
        if all(out[S] and K > max(out[S]) + 6 for S in S_list if S <= K): break
    return out


def plan_rate(pos, home, K, S, C1, snr0, lam_bits, h=100.0, alpha=2.0, iters=30):
    """ex-ante planner rate under reuse: k-means territories (theory_v35.partition), activity fixed point
    q_k = min(0.99, n_k lam / R_k); returns the load-weighted harmonic mean Lambda / sum_k (n_k lam / R_k)."""
    import theory_v35 as v35
    parts = v35.partition(pos, home, K, "kmeans")
    cents = np.array([pos[o].mean(axis=0) if len(o) else home for o in parts])
    col = colour(cents, S, home); W = C1 / math.log2(1 + snr0)
    load = np.array([len(o) * lam_bits for o in parts], float)
    q = np.minimum(0.99, load / C1)
    for it in range(iters):
        R = meanfield_rates(pos, parts, col, S, q, W, snr0, h, alpha, seed=it)
        R = np.where(np.isfinite(R), R, C1)
        qn = np.minimum(0.99, load / R)
        if np.max(np.abs(qn - q)) < 2e-3: break
        q = 0.5 * (q + qn)
    return float(load.sum() / (load / R).sum())


def sim_colours(sim, S):
    """colouring of the UAVs from the planner's actual territories (C4: planner.state['seq']); k mod S otherwise."""
    st = getattr(sim.planner, "state", None)
    K = sim.p.K
    if not st or st.get("seq") is None: return np.arange(K) % S
    pos = sim.field.pos
    cents = np.array([pos[sorted(set(sq))].mean(axis=0) if len(sq) else sim.p.home for sq in st["seq"]])
    return colour(cents, S, sim.p.home)

"""Probe 7: age of information at the DESTINATION (a ground station at the depot), computed post hoc from a dyn_env
trace (DynParams.trace = True). Exploratory, twc-explore only.

The simulator's objective is age at collection: A_i(t) = t - (time of the last visit to i). At the destination the
freshest sample of sensor i is the one collected at visit time t_v (the backlog is drained at the start of the
visit), and it counts only once it has been DELIVERED:  A_i^del(t) = t - max{ t_v : visit delivered by t }.
Delivery modes:
  collect  -- delivered at the visit (reproduces the simulator's J_age; used as a check)
  carry    -- delivered when the UAV lands (data ferrying)
  relay    -- forwarded in flight to the ground station at the depot over a backhaul band W_b shared by all UAVs
              (one receiver, so no spatial reuse): n UAVs with queued data each get an equal share,
              r_k = (W_b / n) log2(1 + n SNR_b(d_k)) (FDMA, full power in the share); FIFO per UAV; whatever is
              still queued at landing is delivered at landing. Data becomes forwardable when its upload ends.
Backhaul SNR: SNR_b(d) = SNR_1km * (1000^2 + dh^2) / (d^2 + dh^2) * 10^(-eta(theta)/10), dh = UAV height - mast
height, eta = expected excess loss of Al-Hourani et al. (IEEE WCL 2014) at elevation theta (0 for free space).
The access side (sensor -> UAV) and the flight are not affected by the backhaul: backhaul transmit power (~0.1-1 W)
is negligible against propulsion (~200 W), and the planner is backhaul-unaware.
"""
import math
import numpy as np

ENV = {"fs": None, "suburban": (4.88, 0.43, 0.1, 21.0), "urban": (9.61, 0.16, 1.0, 20.0),
       "dense": (12.08, 0.11, 1.6, 23.0)}


def snr_b(d, snr_1km_db, env="fs", h=100.0, h_gs=10.0):
    dh = h - h_gs
    s = 10 ** (snr_1km_db / 10) * (1e6 + dh * dh) / (d * d + dh * dh)
    e = ENV[env]
    if e is None: return s
    a, b, eL, eN = e
    th = np.degrees(np.arctan2(dh, np.maximum(d, 1e-9)))
    pl = 1.0 / (1.0 + a * np.exp(-b * (th - a)))
    # excess relative to the LoS free-space reference at 1 km
    th1 = math.degrees(math.atan2(dh, 1000.0)); pl1 = 1.0 / (1.0 + a * math.exp(-b * (th1 - a)))
    ex = pl * eL + (1 - pl) * eN - (pl1 * eL + (1 - pl1) * eN)
    return s * 10 ** (-ex / 10)


def age_J(deliv, M, w, Tb, T):
    """sum_i w_i * time-average over [Tb, T] of (t - g_i(t)); deliv = list of (sensor, t_del, t_gen); g starts at 0."""
    per = [[] for _ in range(M)]
    for j, td, tg in deliv:
        per[j].append((td, tg))
    tot = 0.0
    for j in range(M):
        ev = sorted(per[j]); g = 0.0; t = 0.0; acc = 0.0
        for td, tg in ev + [(T, None)]:
            td = min(td, T)
            a, b = max(t, Tb), max(td, Tb)
            if b > a: acc += (b * b - a * a) / 2 - g * (b - a)
            t = max(t, td)
            if tg is not None: g = max(g, tg)
            if t >= T: break
        tot += w[j] * acc
    return tot / (T - Tb)


def visits(trace):
    return [v for v in trace["visit"] if v[3] is not None]


def collect(trace):
    return [(v[1], v[2], v[2]) for v in trace["visit"]]


def carry(trace, records):
    lands = {}
    for r in records: lands.setdefault(r.drone, []).append(r.t_land)
    for k in lands: lands[k] = np.array(sorted(lands[k]))
    out = []
    for k, j, ta, tu, bits in visits(trace):
        L = lands.get(k)
        if L is None: continue
        i = np.searchsorted(L, tu - 1e-9)
        if i < len(L): out.append((j, float(L[i]), ta))
    return out


def relay(trace, records, Wb, snr_1km_db, env="fs", h=100.0, home=(0.0, 0.0), dt=2.0, T_end=None, stats=None):
    """time-stepped shared backhaul; returns deliveries (sensor, t_del, t_gen)."""
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs)
    T_end = T_end or max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt)
    # positions and airborne masks per UAV
    pos = {}; air = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        d = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        pos[k] = d
        m = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    lands = {k: sorted(r.t_land for r in recs if r.drone == k) for k in range(K)}
    vis = sorted(visits(trace), key=lambda v: v[3])
    q = {k: [] for k in range(K)}              # FIFO of [bits_left, sensor, t_gen]
    out = []; vi = 0; li = {k: 0 for k in range(K)}
    busy = 0.0
    for it, t in enumerate(grid[:-1]):
        while vi < len(vis) and vis[vi][3] <= t:
            k, j, ta, tu, bits = vis[vi]; q[k].append([max(bits, 1.0), j, ta]); vi += 1
        for k in range(K):                      # landings in (t - dt, t]: flush
            while li[k] < len(lands[k]) and lands[k][li[k]] <= t:
                tl = lands[k][li[k]]
                for c in q[k]: out.append((c[1], tl, c[2]))
                q[k] = []; li[k] += 1
        act = [k for k in range(K) if q[k] and k in air and air[k][it]]
        if not act: continue
        n = len(act); busy += dt
        for k in act:
            r = (Wb / n) * math.log2(1.0 + n * float(snr_b(pos[k][it], snr_1km_db, env, h)))
            cap = r * dt; tcur = t
            while q[k] and cap > 0:
                c = q[k][0]
                if c[0] <= cap:
                    tcur += c[0] / r; cap -= c[0]; out.append((c[1], tcur, c[2])); q[k].pop(0)
                else:
                    c[0] -= cap; cap = 0.0
    for k in range(K):
        for c in q[k]: out.append((c[1], T_end, c[2]))
    if stats is not None: stats["busy_frac"] = busy / max(grid[-1], 1e-9)
    return out

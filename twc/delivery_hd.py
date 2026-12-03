"""Half-duplex variant of the backhaul (development / test 11). delivery.py is registered and left unchanged; this module
imports its helpers and adds relay_hd."""
import math
import numpy as np
from delivery import snr_b, visits


def relay_hd(trace, records, Wb, snr_1km_db, env="fs", h=100.0, home=(0.0, 0.0), dt=2.0, T_end=None, stats=None):
    """as delivery.relay, but half duplex: a UAV does not transmit in a time step that overlaps one of its uploads
    (arrival to upload end), and it does not count among the UAVs sharing the band in that step."""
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
    hov = {k: np.zeros(len(grid), bool) for k in range(K)}
    for k, j, ta, tu, bits in visits(trace):
        a = int(np.floor(ta / dt)); b = int(np.ceil(tu / dt))
        hov[k][max(a, 0):min(b, len(grid))] = True        # steps [t, t + dt) that overlap [ta, tu]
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
        act = [k for k in range(K) if q[k] and k in air and air[k][it] and not hov[k][it]]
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


"""Backhaul scheduler variants for the in-flight relay (exploratory; twc/delivery.py stays as registered).
policy:
  equal   -- every UAV with queued data gets W_b/n with full power in its share (as delivery.relay)
  maxage  -- the single UAV whose head-of-line sample is oldest (smallest t_gen) gets the whole band
  bestrate-- the single UAV with the highest SNR gets the whole band
Usage (post hoc on probe-7 traces): python twc/delivery_sched.py TRACE_DIR OUT.csv"""
import csv, glob, gzip, math, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import delivery as dv


def relay_sched(trace, records, Wb, snr_1km_db, env="fs", h=100.0, home=(0.0, 0.0), dt=2.0, policy="equal"):
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs); T_end = max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); pos = {}; air = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        pos[k] = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    lands = {k: sorted(r.t_land for r in recs if r.drone == k) for k in range(K)}
    vis = sorted(dv.visits(trace), key=lambda v: v[3])
    q = {k: [] for k in range(K)}; out = []; vi = 0; li = {k: 0 for k in range(K)}
    for it, t in enumerate(grid[:-1]):
        while vi < len(vis) and vis[vi][3] <= t:
            k, j, ta, tu, bits = vis[vi]; q[k].append([max(bits, 1.0), j, ta]); vi += 1
        for k in range(K):
            while li[k] < len(lands[k]) and lands[k][li[k]] <= t:
                tl = lands[k][li[k]]
                for c in q[k]: out.append((c[1], tl, c[2]))
                q[k] = []; li[k] += 1
        act = [k for k in range(K) if q[k] and k in air and air[k][it]]
        if not act: continue
        if policy == "equal":
            sel = act; n = len(act)
        elif policy == "maxage":
            sel = [min(act, key=lambda k: q[k][0][2])]; n = 1
        elif policy == "bestrate":
            sel = [max(act, key=lambda k: float(dv.snr_b(pos[k][it], snr_1km_db, env, h)))]; n = 1
        else:
            raise ValueError(policy)
        for k in sel:
            r = (Wb / n) * math.log2(1.0 + n * float(dv.snr_b(pos[k][it], snr_1km_db, env, h)))
            cap = r * dt; tcur = t
            while q[k] and cap > 0:
                c = q[k][0]
                if c[0] <= cap:
                    tcur += c[0] / r; cap -= c[0]; out.append((c[1], tcur, c[2])); q[k].pop(0)
                else:
                    c[0] -= cap; cap = 0.0
    for k in range(K):
        for c in q[k]: out.append((c[1], T_end, c[2]))
    return out


if __name__ == "__main__":
    tdir, outp = sys.argv[1], sys.argv[2]
    CFG = [(1e5, 10.0, "fs"), (1e5, 20.0, "fs"), (1e6, 0.0, "fs"), (1e6, 0.0, "urban")]
    with open(outp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["layout", "M", "Emax", "K", "seed", "Wb", "snr1km_db", "env", "policy", "J_del"])
        for f in sorted(glob.glob(os.path.join(tdir, "*_2000000.pkl.gz"))):
            lay, M, E, K, s, _ = os.path.basename(f).split("_")
            d = pickle.load(gzip.open(f)); M_ = len(d["w"])
            for wb, s1, env in CFG:
                for pol in ("equal", "maxage", "bestrate"):
                    dl = relay_sched(d["trace"], d["records"], wb, s1, env, home=tuple(d["home"]), policy=pol)
                    w.writerow([lay, M, E, K, s, wb, s1, env, pol, dv.age_J(dl, M_, d["w"], d["Tb"], d["T"])])
            fh.flush(); print(os.path.basename(f), flush=True)

"""Backhaul scheduler variants for the in-flight relay (exploratory; twc/delivery.py stays as registered).
policy:
  equal   -- every UAV with queued data gets W_b/n with full power in its share (as delivery.relay)
  maxage  -- the single UAV whose head-of-line sample is oldest (smallest t_gen) gets the whole band
  bestrate-- the single UAV with the highest SNR gets the whole band
  agew    -- age-weighted concurrent FDMA: shares alpha_k maximise sum_k u_k alpha_k W_b log2(1 + S_k / alpha_k),
             sum alpha_k = 1, full power in each share; u_k = destination-age reduction per bit of UAV k's
             head-of-line chunk, w_j max(t_gen - last delivered t_gen of sensor j, 0) / remaining bits (floor 1e-12)
  agewq   -- as agew with u_k averaged over UAV k's whole queue (sum of gains / sum of bits)
  sumrate -- as agew with u_k = 1 (maximum instantaneous sum rate)
Usage (post hoc on probe-7 traces): python twc/delivery_sched.py TRACE_DIR OUT.csv"""
import csv, glob, gzip, math, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import delivery as dv


_XG = np.logspace(-8, 10, 4000)
_GG = np.log2(1 + _XG) - _XG / ((1 + _XG) * math.log(2))    # d/d alpha of alpha log2(1 + S/alpha), x = S/alpha


def agew_shares(u, S, iters=40):
    """argmax sum u_k a_k log2(1 + S_k/a_k) s.t. sum a_k = 1 (concave; KKT: u_k g(S_k/a_k) = mu, g increasing).
    Bracket: a_k <= 1 gives mu >= max u_k g(S_k); some a_k >= 1/n gives mu <= max u_k g(n S_k)."""
    u = np.maximum(np.asarray(u, float), 1e-300); S = np.asarray(S, float); n = len(u)
    lo = math.log(np.max(u * np.interp(S, _XG, _GG))); hi = math.log(np.max(u * np.interp(n * S, _XG, _GG)))
    for _ in range(iters):
        mu = 0.5 * (lo + hi)
        if np.sum(S / np.interp(math.exp(mu) / u, _GG, _XG)) > 1: lo = mu
        else: hi = mu
    a = S / np.interp(math.exp(hi) / u, _GG, _XG)
    return a / a.sum()


def relay_sched(trace, records, Wb, snr_1km_db, env="fs", h=100.0, home=(0.0, 0.0), dt=2.0, policy="equal", w=None,
                shadow=None):
    """shadow = (sigma_dB, d_corr_m, seed): log-normal shadowing on each UAV's backhaul, Gudmundson AR(1) along its
    flown path (correlation exp(-dd/d_corr)), independent across UAVs; None = no shadowing."""
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs); T_end = max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); pos = {}; air = {}; shf = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        gx, gy = np.interp(grid, tt, xx), np.interp(grid, tt, yy)
        pos[k] = np.hypot(gx - home[0], gy - home[1])
        if shadow is not None:
            sig, dc, sd = shadow; rng = np.random.default_rng([int(sd), k])
            step = np.r_[0.0, np.hypot(np.diff(gx), np.diff(gy))]; rho = np.exp(-step / dc)
            z = rng.standard_normal(len(grid)); x = np.empty(len(grid)); x[0] = z[0]
            for i in range(1, len(grid)): x[i] = rho[i] * x[i - 1] + math.sqrt(1 - rho[i] ** 2) * z[i]
            shf[k] = 10 ** (sig * x / 10)
        m = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    snrk = lambda k, it: float(dv.snr_b(pos[k][it], snr_1km_db, env, h)) * (shf[k][it] if k in shf else 1.0)
    lands = {k: sorted(r.t_land for r in recs if r.drone == k) for k in range(K)}
    vis = sorted(dv.visits(trace), key=lambda v: v[3])
    q = {k: [] for k in range(K)}; out = []; vi = 0; li = {k: 0 for k in range(K)}
    last = {}                                   # sensor -> newest delivered t_gen (agew policies)

    def emit(j, td, tg):
        out.append((j, td, tg)); last[j] = max(last.get(j, 0.0), tg)
    for it, t in enumerate(grid[:-1]):
        while vi < len(vis) and vis[vi][3] <= t:
            k, j, ta, tu, bits = vis[vi]; q[k].append([max(bits, 1.0), j, ta]); vi += 1
        for k in range(K):
            while li[k] < len(lands[k]) and lands[k][li[k]] <= t:
                tl = lands[k][li[k]]
                for c in q[k]: emit(c[1], tl, c[2])
                q[k] = []; li[k] += 1
        act = [k for k in range(K) if q[k] and k in air and air[k][it]]
        if not act: continue
        if policy == "equal":
            sel = act; n = len(act)
        elif policy == "maxage":
            sel = [min(act, key=lambda k: q[k][0][2])]; n = 1
        elif policy == "bestrate":
            sel = [max(act, key=lambda k: snrk(k, it))]; n = 1
        elif policy in ("agew", "agewq", "sumrate"):
            sel = act; n = None
            gain = lambda c: w[c[1]] * max(c[2] - last.get(c[1], 0.0), 0.0)   # age at the GS starts from t = 0
            if policy == "sumrate": u = [1.0] * len(act)
            elif policy == "agew": u = [max(gain(q[k][0]) / q[k][0][0], 1e-12) for k in act]
            else: u = [max(sum(gain(c) for c in q[k]) / sum(c[0] for c in q[k]), 1e-12) for k in act]
            S = [snrk(k, it) for k in act]
            al = dict(zip(act, agew_shares(u, S) if len(act) > 1 else [1.0]))
        else:
            raise ValueError(policy)
        for k in sel:
            if n is None:
                a = al[k]; r = a * Wb * math.log2(1.0 + snrk(k, it) / a)
                if r <= 0: continue
            else:
                r = (Wb / n) * math.log2(1.0 + n * snrk(k, it))
            cap = r * dt; tcur = t
            while q[k] and cap > 0:
                c = q[k][0]
                if c[0] <= cap:
                    tcur += c[0] / r; cap -= c[0]; emit(c[1], tcur, c[2]); q[k].pop(0)
                else:
                    c[0] -= cap; cap = 0.0
    for k in range(K):
        for c in q[k]: emit(c[1], T_end, c[2])
    return out


if __name__ == "__main__":
    tdir, outp = sys.argv[1], sys.argv[2]
    CFG = [(1e5, 10.0, "fs"), (1e5, 20.0, "fs"), (1e6, 0.0, "fs"), (1e6, 0.0, "urban")]
    POLS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["equal", "maxage", "bestrate"]
    with open(outp, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["layout", "M", "Emax", "K", "seed", "Wb", "snr1km_db", "env", "policy", "J_del"])
        for f in sorted(glob.glob(os.path.join(tdir, "*_2000000.pkl.gz"))):
            lay, M, E, K, s, _ = os.path.basename(f).split("_")
            d = pickle.load(gzip.open(f)); M_ = len(d["w"])
            for wb, s1, env in CFG:
                for pol in POLS:
                    dl = relay_sched(d["trace"], d["records"], wb, s1, env, home=tuple(d["home"]), policy=pol, w=d["w"])
                    w.writerow([lay, M, E, K, s, wb, s1, env, pol, dv.age_J(dl, M_, d["w"], d["Tb"], d["T"])])
            fh.flush(); print(os.path.basename(f), flush=True)

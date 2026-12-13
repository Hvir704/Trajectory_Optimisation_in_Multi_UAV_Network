"""Fading and interference channel for the TWC model (test 18 and its development probe). New file; changes no
registered code. Three channel "worlds":
  N   nominal: the paper's model (fixed access rate per hover, deterministic backhaul path loss), as in tests 3-17.
  F   fading:  access - per-hover log-normal shadowing (sigma_a dB, independent per hover, constant during it) and
               Rician small-scale fading averaged within the hover (coherence time << hover), K-factor of the
               vertical link K(pi/2); backhaul - Rician small-scale fading with an elevation-dependent K-factor
               (Azari et al., IEEE TCOM 2018: K(theta) = k0 exp((2/pi) ln(k90/k0) theta), k0 = 5 dB, k90 = 15 dB),
               averaged within each 2 s step, times log-normal shadowing (sigma_b dB) correlated along the path
               (Gudmundson, 50 m decorrelation; AR(1) in distance flown).
  FI  F plus co-channel interference on the access band: every UAV reuses the whole access band; a UAV uploading
      from sensor j sees the sensors uploading to the other UAVs at that moment, each at the same transmit power,
      with free-space line-of-sight path loss (worst case; no excess loss, no shadowing on interference links) and
      mean power over fast fading. Processor sharing in dyn_env re-times every upload when any upload starts or ends.
Rates (bits/s):
  access   r = W_a E_G[ log2(1 + x S G / (1 + x I)) ],  x = g_a / W_a,  S ~ 10^(N(0, sigma_a^2)/10),  G Rician(K_a)
  backhaul r = (W_b / n) E_G[ log2(1 + n SNR_b(d) S_b(t) G) ]
The model ("effective rates") replaces the access rate by its harmonic mean over the per-hover shadowing (mean hover
time = bits x E[1/r]) and the backhaul rate by its arithmetic mean over fading and shadowing (both vary fast along a
sortie). Interference enters the model at its mean, I_k = sum_{k'} h_k' mean_{i in o_k, j in o_k'} H^2/(H^2 + |x_i -
x_j|^2), with h_k' the hover fraction of territory k'; fixed point over the h's."""
import math
import numpy as np

K0_DB, K90_DB = 5.0, 15.0           # Azari et al. 2018, numerical section
SIG_A, SIG_B = 6.0, 6.0             # dB, access per-hover shadowing; backhaul shadowing
DCORR = 50.0                        # m, Gudmundson decorrelation distance
H_UAV, H_GS = 100.0, 10.0
KA_DB = K90_DB                      # access link is vertical (UAV hovers over the sensor)
_NQ = 256
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(16)


def k_of_theta_db(theta):
    """Rician K-factor (dB) at elevation theta (rad): linear in theta in dB between K0_DB and K90_DB."""
    return K0_DB + (K90_DB - K0_DB) * np.clip(theta, 0.0, math.pi / 2) / (math.pi / 2)


_GQ = {}


def g_quantiles(kdb):
    """Midpoint quantiles of the Rician power gain G (E[G] = 1) with K-factor kdb (dB), rounded to 0.25 dB."""
    key = round(float(kdb) * 4) / 4
    if key not in _GQ:
        from scipy.stats import ncx2
        K = 10 ** (key / 10); u = (np.arange(_NQ) + 0.5) / _NQ
        _GQ[key] = ncx2.ppf(u, df=2, nc=2 * K) / (2 * (K + 1))
    return _GQ[key]


def erg(y, kdb):
    """E_G[log2(1 + y G)] for array y >= 0, Rician K-factor kdb (scalar)."""
    y = np.asarray(y, float); G = g_quantiles(kdb)
    return np.log2(1.0 + y[..., None] * G).mean(-1)


def shadow_nodes(sig_db):
    """Gauss-Hermite nodes and weights for S = 10^(Z/10), Z ~ N(0, sig^2)."""
    return 10 ** (math.sqrt(2) * sig_db * _GH_X / 10), _GH_W / math.sqrt(math.pi)


# ---------------------------------------------------------------- tables for the backhaul (speed)
_LY = np.linspace(-4, 10, 1401)     # log10 y grid
_KT = np.arange(K0_DB, K90_DB + 0.01, 0.5)
_TAB = None


def _table():
    global _TAB
    if _TAB is None:
        _TAB = np.array([erg(10 ** _LY, k) for k in _KT])
    return _TAB


def erg_fast(y, kdb):
    """Table interpolation of erg (bilinear in log10 y and K dB); y outside [1e-4, 1e10] uses the exact tails."""
    T = _table(); y = np.atleast_1d(np.asarray(y, float)); kdb = np.broadcast_to(np.asarray(kdb, float), y.shape)
    ly = np.log10(np.maximum(y, 1e-300))
    out = np.empty_like(y)
    lo = ly < _LY[0]; hi = ly > _LY[-1]; mid = ~(lo | hi)
    if lo.any(): out[lo] = y[lo] / math.log(2)                 # log2(1+yG) ~ yG/ln2, E[G] = 1
    if hi.any(): out[hi] = np.array([float(erg(v, k)) for v, k in zip(y[hi], kdb[hi])])
    if mid.any():
        fy = (ly[mid] - _LY[0]) / (_LY[1] - _LY[0]); iy = np.minimum(fy.astype(int), len(_LY) - 2); ty = fy - iy
        fk = (np.clip(kdb[mid], _KT[0], _KT[-1]) - _KT[0]) / 0.5; ik = np.minimum(fk.astype(int), len(_KT) - 2); tk = fk - ik
        a = T[ik, iy] * (1 - ty) + T[ik, iy + 1] * ty; b = T[ik + 1, iy] * (1 - ty) + T[ik + 1, iy + 1] * ty
        out[mid] = a * (1 - tk) + b * tk
    return out


def theta_b(d):
    return np.arctan2(H_UAV - H_GS, np.maximum(d, 1e-9))


def backhaul_erg(y, d, sig_db=SIG_B):
    """Mean over fast fading and log-normal shadowing of log2(1 + y S G) at horizontal distance d (arrays)."""
    S, w = shadow_nodes(sig_db); y = np.asarray(y, float); kd = k_of_theta_db(theta_b(np.asarray(d, float)))
    return sum(wi * erg_fast(y * si, kd) for si, wi in zip(S, w))


_TABS = {}


def backhaul_erg_fast(y, d, sig_db=SIG_B):
    """Table version of backhaul_erg (bilinear in log10 y and K dB over the same grids as erg_fast); used by the model."""
    if sig_db not in _TABS:
        S, w = shadow_nodes(sig_db); Y = 10 ** _LY
        _TABS[sig_db] = np.array([sum(wi * erg_fast(Y * si, np.full(len(Y), k)) for si, wi in zip(S, w)) for k in _KT])
    T = _TABS[sig_db]; y = np.atleast_1d(np.asarray(y, float)); d = np.broadcast_to(np.asarray(d, float), y.shape)
    kdb = k_of_theta_db(theta_b(d)); ly = np.log10(np.maximum(y, 1e-300))
    out = np.empty_like(y); mid = (ly >= _LY[0]) & (ly <= _LY[-1])
    if (~mid).any(): out[~mid] = backhaul_erg(y[~mid], d[~mid], sig_db)
    if mid.any():
        fy = (ly[mid] - _LY[0]) / (_LY[1] - _LY[0]); iy = np.minimum(fy.astype(int), len(_LY) - 2); ty = fy - iy
        fk = (np.clip(kdb[mid], _KT[0], _KT[-1]) - _KT[0]) / 0.5; ik = np.minimum(fk.astype(int), len(_KT) - 2); tk = fk - ik
        a = T[ik, iy] * (1 - ty) + T[ik, iy + 1] * ty; b = T[ik + 1, iy] * (1 - ty) + T[ik + 1, iy + 1] * ty
        out[mid] = a * (1 - tk) + b * tk
    return out


# ---------------------------------------------------------------- access: effective rate (model)
def access_rate(Wa, x, S, I=0.0):
    """In-hover access rate at shadowing S and mean interference I (x = g_a / W_a)."""
    return Wa * erg_fast(x * np.asarray(S, float) / (1.0 + x * I), KA_DB)


def c1_eff_F(Wa, ga, sig_db=SIG_A):
    """Harmonic mean over per-hover shadowing of the in-hover ergodic access rate (no interference)."""
    S, w = shadow_nodes(sig_db); r = access_rate(Wa, ga / Wa, S)
    return 1.0 / float((w / r).sum())


def interference_matrix(pos, parts, H=H_UAV):
    """Mean over sensor pairs of H^2 / (H^2 + |x_i - x_j|^2) between territories (diagonal 0)."""
    n = len(parts); A = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b or not len(parts[a]) or not len(parts[b]): continue
            D2 = ((pos[parts[a]][:, None, :] - pos[parts[b]][None, :, :]) ** 2).sum(-1)
            A[a, b] = float((H * H / (H * H + D2)).mean())
    return A


def c1_eff_FI(Wa, ga, lam, parts, A, sig_db=SIG_A, iters=60):
    """Fleet effective access rate with mean interference; returns (C1_eff, per-territory rates, hover fractions)."""
    S, w = shadow_nodes(sig_db); x = ga / Wa; n = np.array([len(o) for o in parts], float)
    C = np.full(len(parts), c1_eff_F(Wa, ga, sig_db))
    for _ in range(iters):
        h = np.minimum(lam * n / C, 0.95); I = A @ h
        Cn = np.array([1.0 / float((w / access_rate(Wa, x, S, Ik)).sum()) for Ik in I])
        if np.max(np.abs(Cn / C - 1)) < 1e-6: C = Cn; break
        C = 0.5 * (C + Cn)
    h = np.minimum(lam * n / C, 0.95)
    return float(lam * n.sum() / (lam * n / C).sum()), C, h


# ---------------------------------------------------------------- simulator hooks
def install_access(sim, world, Wa, ga, rng, sig_db=SIG_A):
    """Switch dyn_env to processor-sharing uploads with per-hover shadowing (F) and interference (FI)."""
    import types
    p = sim.p
    p.link_model = "reuse"; p.link_S = 1; p.link_W = Wa; p.link_snr0 = ga / Wa; p.link_h = H_UAV; p.link_alpha = 2.0
    x = ga / Wa; shade = {}; inter = (world == "FI")
    sim._fade_log = []

    def rate_reuse(self, k, j, others):
        if k not in self._up:                    # a new upload is being started (or checked against the reserve)
            shade[k] = float(10 ** (rng.normal(0.0, sig_db) / 10))
            self._fade_log.append(shade[k])
        I = 0.0
        if inter:
            pj = self.field.pos[j]
            for kk, jj in others.items():
                if kk == k: continue
                d2 = float(((self.field.pos[jj] - pj) ** 2).sum())
                I += H_UAV ** 2 / (H_UAV ** 2 + d2)
        return float(access_rate(Wa, x, shade[k], I)[0])
    sim._rate_reuse = types.MethodType(rate_reuse, sim)


# ---------------------------------------------------------------- backhaul with fading (post hoc on the trace)
def shadow_paths(trace, records, rng, dt=2.0, T_end=None, sig_db=SIG_B):
    """Per-UAV backhaul shadowing on the 2 s grid: log-normal (sig_db), AR(1) in distance flown with correlation
    exp(-step / DCORR). One realisation per collection run, shared by every backhaul configuration of that run
    (shadowing belongs to the path, not to the link budget)."""
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs)
    T_end = T_end or max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); out = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        X = np.interp(grid, tt, xx); Y = np.interp(grid, tt, yy)
        rho = np.exp(-np.r_[0.0, np.hypot(np.diff(X), np.diff(Y))] / DCORR)
        z = rng.normal(0.0, 1.0, len(grid)); a = np.sqrt(1 - rho ** 2); s = np.empty(len(grid)); s[0] = z[0]; prev = z[0]
        for i in range(1, len(grid)):
            prev = rho[i] * prev + a[i] * z[i]; s[i] = prev
        out[k] = 10 ** (sig_db * s / 10)
    return out


def relay_fade(trace, records, Wb, snr_1km_db, env, shd, home=(0.0, 0.0), dt=2.0, T_end=None, stats=None, h=H_UAV):
    """delivery.relay with the rate (W_b/n) E_G[log2(1 + n SNR_b(d) S_b G)] per step: Rician K(theta) averaged within
    the step, S_b = shd[k] (shadow_paths). Same FIFO, sharing and landing flush as delivery.relay."""
    import delivery as dv
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs)
    T_end = T_end or max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt)
    pos = {}; air = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        pos[k] = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    snr = {k: dv.snr_b(pos[k], snr_1km_db, env, h) * shd[k] for k in pos}
    kdb = {k: k_of_theta_db(theta_b(pos[k])) for k in pos}
    rate_arr = {}

    def rate(k, n, it):
        if (k, n) not in rate_arr: rate_arr[(k, n)] = (Wb / n) * erg_fast(n * snr[k], kdb[k])
        return float(rate_arr[(k, n)][it])
    lands = {k: sorted(r.t_land for r in recs if r.drone == k) for k in range(K)}
    vis = sorted(dv.visits(trace), key=lambda v: v[3])
    q = {k: [] for k in range(K)}
    out = []; vi = 0; li = {k: 0 for k in range(K)}; busy = 0.0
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
        n = len(act); busy += dt
        for k in act:
            r = rate(k, n, it)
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

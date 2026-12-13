"""Parameterised fading channel for test 19 (channel-parameter sweep). New file; channel_fade.py (registered with test
18) is unchanged and is the special case Channel() with the defaults below (checked in channel_params_tests.py).
A Channel fixes: shadowing sigma_a (access, per hover) and sigma_b (backhaul, AR(1) along the path, 50 m); the Rician
K-factor of the vertical access link (ka_db) and of the backhaul, K(theta) = k0 + (k90 - k0) theta/(pi/2) in dB
(Azari et al. 2018 form); zero-median (default) or unit-mean shadowing; and co-channel interference on the access band:
None, "fs" (free-space line of sight, test 18's worst case) or "urban" (each interference link also loses the mean
urban excess loss of Al-Hourani et al. at its elevation, relative to the vertical signal link)."""
import math
from dataclasses import dataclass
from typing import Optional
import numpy as np

H_UAV, H_GS, DCORR = 100.0, 10.0, 50.0
_NQ = 256
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(16)
_LY = np.linspace(-4, 10, 1401)
_KT = np.arange(-10.0, 20.01, 0.5)


@dataclass(frozen=True)
class Channel:
    sig_a: float = 6.0
    sig_b: float = 6.0
    ka_db: float = 15.0
    k0_db: float = 5.0
    k90_db: float = 15.0
    unit_mean: bool = False
    interference: Optional[str] = None


_GQ = {}


def g_quantiles(kdb):
    key = round(float(kdb) * 4) / 4
    if key not in _GQ:
        from scipy.stats import ncx2
        K = 10 ** (key / 10); u = (np.arange(_NQ) + 0.5) / _NQ
        _GQ[key] = ncx2.ppf(u, df=2, nc=2 * K) / (2 * (K + 1))
    return _GQ[key]


def erg(y, kdb):
    y = np.asarray(y, float); G = g_quantiles(kdb)
    return np.log2(1.0 + y[..., None] * G).mean(-1)


_TAB = None


def _table():
    global _TAB
    if _TAB is None: _TAB = np.array([erg(10 ** _LY, k) for k in _KT])
    return _TAB


def _interp(T, y, kdb):
    y = np.atleast_1d(np.asarray(y, float)); kdb = np.broadcast_to(np.asarray(kdb, float), y.shape)
    ly = np.log10(np.maximum(y, 1e-300)); out = np.empty_like(y)
    lo = ly < _LY[0]; hi = ly > _LY[-1]; mid = ~(lo | hi)
    if lo.any(): out[lo] = y[lo] / math.log(2)
    if hi.any(): out[hi] = np.array([float(erg(v, k)) for v, k in zip(y[hi], kdb[hi])])
    if mid.any():
        fy = (ly[mid] - _LY[0]) / (_LY[1] - _LY[0]); iy = np.minimum(fy.astype(int), len(_LY) - 2); ty = fy - iy
        fk = (np.clip(kdb[mid], _KT[0], _KT[-1]) - _KT[0]) / 0.5; ik = np.minimum(fk.astype(int), len(_KT) - 2); tk = fk - ik
        a = T[ik, iy] * (1 - ty) + T[ik, iy + 1] * ty; b = T[ik + 1, iy] * (1 - ty) + T[ik + 1, iy + 1] * ty
        out[mid] = a * (1 - tk) + b * tk
    return out


def erg_fast(y, kdb): return _interp(_table(), y, kdb)


def shadow_scale(ch, sig):
    return math.exp(-0.5 * (sig * math.log(10) / 10) ** 2) if ch.unit_mean else 1.0


def shadow_nodes(ch, sig):
    return 10 ** (math.sqrt(2) * sig * _GH_X / 10) * shadow_scale(ch, sig), _GH_W / math.sqrt(math.pi)


def k_of_theta_db(ch, theta):
    return ch.k0_db + (ch.k90_db - ch.k0_db) * np.clip(theta, 0.0, math.pi / 2) / (math.pi / 2)


def theta_b(d): return np.arctan2(H_UAV - H_GS, np.maximum(d, 1e-9))


_TABS = {}


def backhaul_erg_fast(ch, y, d):
    key = (ch.sig_b, ch.unit_mean)
    if key not in _TABS:
        S, w = shadow_nodes(ch, ch.sig_b); Y = 10 ** _LY
        _TABS[key] = np.array([sum(wi * erg_fast(Y * si, np.full(len(Y), k)) for si, wi in zip(S, w)) for k in _KT])
    return _interp(_TABS[key], y, k_of_theta_db(ch, theta_b(np.asarray(d, float))))


def access_rate(ch, Wa, x, S, I=0.0):
    return Wa * erg_fast(x * np.asarray(S, float) / (1.0 + x * I), ch.ka_db)


def c1_eff_F(ch, Wa, ga):
    S, w = shadow_nodes(ch, ch.sig_a); r = access_rate(ch, Wa, ga / Wa, S)
    return 1.0 / float((w / r).sum())


def _excess_db(theta_deg, env="urban"):
    import delivery as dv
    a, b, eL, eN = dv.ENV[env]
    pl = 1.0 / (1.0 + a * np.exp(-b * (theta_deg - a)))
    return pl * eL + (1 - pl) * eN


def coupling(ch, d2):
    """Interference power of a sensor at squared horizontal distance d2 from the UAV, relative to the UAV's own
    sensor directly below it."""
    g = H_UAV ** 2 / (H_UAV ** 2 + d2)
    if ch.interference == "urban":
        th = np.degrees(np.arctan2(H_UAV, np.sqrt(d2)))
        g = g * 10 ** (-(_excess_db(th) - _excess_db(90.0)) / 10)
    return g


def interference_matrix(ch, pos, parts):
    n = len(parts); A = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            if a == b or not len(parts[a]) or not len(parts[b]): continue
            D2 = ((pos[parts[a]][:, None, :] - pos[parts[b]][None, :, :]) ** 2).sum(-1)
            A[a, b] = float(coupling(ch, D2).mean())
    return A


def c1_eff_FI(ch, Wa, ga, lam, parts, A, iters=60):
    S, w = shadow_nodes(ch, ch.sig_a); x = ga / Wa; n = np.array([len(o) for o in parts], float)
    C = np.full(len(parts), c1_eff_F(ch, Wa, ga))
    for _ in range(iters):
        h = np.minimum(lam * n / C, 0.95); I = A @ h
        Cn = np.array([1.0 / float((w / access_rate(ch, Wa, x, S, Ik)).sum()) for Ik in I])
        if np.max(np.abs(Cn / C - 1)) < 1e-6: C = Cn; break
        C = 0.5 * (C + Cn)
    return float(lam * n.sum() / (lam * n / C).sum())


def install_access(sim, ch, Wa, ga, rng):
    import types
    p = sim.p
    p.link_model = "reuse"; p.link_S = 1; p.link_W = Wa; p.link_snr0 = ga / Wa; p.link_h = H_UAV; p.link_alpha = 2.0
    x = ga / Wa; shade = {}; scale = shadow_scale(ch, ch.sig_a)

    def rate_reuse(self, k, j, others):
        if k not in self._up:
            shade[k] = float(10 ** (rng.normal(0.0, ch.sig_a) / 10)) * scale
        I = 0.0
        if ch.interference:
            pj = self.field.pos[j]
            for kk, jj in others.items():
                if kk == k: continue
                I += float(coupling(ch, float(((self.field.pos[jj] - pj) ** 2).sum())))
        return float(access_rate(ch, Wa, x, shade[k], I)[0])
    sim._rate_reuse = types.MethodType(rate_reuse, sim)


def shadow_paths(ch, trace, records, rng, dt=2.0, T_end=None):
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs)
    T_end = T_end or max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); out = {}; scale = shadow_scale(ch, ch.sig_b)
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        X = np.interp(grid, tt, xx); Y = np.interp(grid, tt, yy)
        rho = np.exp(-np.r_[0.0, np.hypot(np.diff(X), np.diff(Y))] / DCORR)
        z = rng.normal(0.0, 1.0, len(grid)); a = np.sqrt(1 - rho ** 2); s = np.empty(len(grid)); s[0] = z[0]; prev = z[0]
        for i in range(1, len(grid)):
            prev = rho[i] * prev + a[i] * z[i]; s[i] = prev
        out[k] = 10 ** (ch.sig_b * s / 10) * scale
    return out


def relay_fade(ch, trace, records, Wb, snr_1km_db, env, shd, home=(0.0, 0.0), dt=2.0, T_end=None, stats=None):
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
    snr = {k: dv.snr_b(pos[k], snr_1km_db, env, H_UAV) * shd[k] for k in pos}
    kdb = {k: k_of_theta_db(ch, theta_b(pos[k])) for k in pos}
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
            r = rate(k, n, it); cap = r * dt; tcur = t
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


# ---------------------------------------------------------------- model (copy of delay_fade with a Channel)
def penalty(ch, p, F, K, C1, J_served, Wb, gb, env="fs"):
    import delivery as dv
    import theory_v35 as v35
    from delay_rbm import mean_rbm
    U = (1 - p.rho) * p.Emax; lam = p.lam_bits; w = F.wi_base; M = len(w)
    H = M * lam / C1; Pbar = p.Pf + (p.Ph - p.Pf) * min(H / K, 0.95); Ts = U / (K * Pbar)
    bbar = max(min(lam * 2 * J_served / max(w.sum(), 1e-9), p.B_bits), 1.0); s1 = 10 * math.log10(gb / Wb)
    terr = []
    for o in v35.partition(F.pos, p.home, K, "kmeans"):
        if not len(o): continue
        d = np.linalg.norm(F.pos[o] - p.home, axis=1); rc = float(np.linalg.norm(F.pos[o].mean(axis=0) - p.home))
        fc = min(2 * rc / p.v / Ts, 0.9); P = F.pos[o]
        D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum()) if len(o) > 1 else 0.0
        Hk = min(lam * len(o) / C1, 0.95); r_ends = 0.5 * (d[0] + d[-1]); Tk = min(Ts, (2 * r_ends + D) / p.v / (1 - Hk))
        terr.append((lam * len(o), float(w[o].sum()), d, rc, fc, Tk))
    u = (np.arange(16) + 0.5) / 16
    lg = lambda n, d: backhaul_erg_fast(ch, n * dv.snr_b(d, s1, env), d)

    def rate(t, n):
        _, _, d, rc, fc, _ = t
        r_s = (Wb / n) * lg(n, d); r_c = (Wb / n) * lg(n, u * rc)
        return fc * float(np.mean(r_c)) + (1 - fc) * float(np.mean(r_s)), 1.0 / np.mean(1.0 / r_s)

    def delay(a, c_drain, c_chunk, b, var_b, T, ns=48):
        s = (np.arange(ns) + 0.5) * T / ns; qq = mean_rbm(a - c_drain, a * var_b, s)
        return float(np.mean(np.minimum(qq / c_drain + b / c_chunk, T - s)))
    n = 1.0
    for _ in range(60):
        cc = [rate(t, n) for t in terr]; nn = max(1.0, float(sum(min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc))))
        if abs(nn - n) < 1e-3: break
        n = 0.5 * (n + nn)
    nk = [n] * len(terr)
    for _ in range(60):
        cc = [rate(t, x) for t, x in zip(terr, nk)]; rho = [min(1.0, t[0] / ci[0]) for t, ci in zip(terr, cc)]
        new = [1.0 + sum(rho) - r for r in rho]
        if max(abs(a - b) for a, b in zip(new, nk)) < 1e-3: break
        nk = [0.5 * (a + b) for a, b in zip(new, nk)]
    cc = [rate(t, x) for t, x in zip(terr, nk)]; up = bbar / C1
    return sum(t[1] * (delay(t[0], ci[0], ci[1], bbar, bbar, t[5]) + up) for t, ci in zip(terr, cc))


_A = {}


def c1_model(ch, Wa, ga, p, F, K):
    if ch is None: return Wa * math.log2(1 + ga / Wa)
    if not ch.interference: return c1_eff_F(ch, Wa, ga)
    import theory_v35 as v35
    key = (id(F.pos), K, ch.interference)
    if key not in _A:
        parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        _A[key] = (parts, interference_matrix(ch, F.pos, parts))
    parts, A = _A[key]
    return c1_eff_FI(ch, Wa, ga, p.lam_bits, parts, A)

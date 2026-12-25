"""Several ground stations WITH FADING in the main event simulator (new code, 25 Dec 2026; without fading: event_stations.py, frozen by test 27). As there, but every hover has its own log-normal shadowing (6 dB) and upload rate, so upload times differ
from visit to visit and the planner knows only the mean rate; backhaul with path-correlated shadowing and elevation-dependent Rician fading (dyn/evtnet_f.c). Interference on the uploads enters the flights through one mean interference level per
station, found by iteration: fly, average the interfered rates on the laid-over traces, solve for the level that gives the same upload time, fly again (3 flights after the first)."""
import contextlib, ctypes, io, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw, dyn_env as de, delivery as dv, channel_fade as cf, event_stations as es
from cyclic_sched import build_cyclic_planner
from rr_planner import build_cluster_planner
L = ctypes.CDLL(os.path.join(HERE, "dyn", "libevtnet_f.so")); F_, I_, D_ = es.F_, es.I_, es.D_; i_, d_ = ctypes.c_int, ctypes.c_double
L.evtnet_f.argtypes = [i_, i_, d_, i_, i_, F_, F_, I_, I_, D_, D_, I_, d_, d_, d_, d_, d_, d_, I_, D_, D_, D_, D_, d_, ctypes.c_ulong, D_, D_, D_]; TAB = np.ascontiguousarray(cf._table(), float)


def rate(n, na, S, I): w = n.W / n.S; return na * w * cf.erg_fast(np.atleast_1d(S) * n.ga / (na * w) / (1 + I), 15.0)
_S, _W = cf.shadow_nodes(6.0)
harm = lambda n, na, I: 1 / float((_W / rate(n, na, _S, I)).sum())


def fly(n, g, u, K, na, I, planner, seed):
    o = np.where(n.a == g)[0]; p = es.P(M=len(o), K=int(K), Emax=n.p.Emax * u, layout="paper", coord_mode="exclude", L=2 * np.hypot(*(n.X[o] - n.c[g]).T).mean() / .7652, belief_mode="prior", event_corr_q=0.0, replan_mode="launch", R=harm(n, na, I), trace=True, link_model="reuse", link_W=n.W)
    p._home = np.array(n.c[g]); pl = build_cyclic_planner() if planner == "cyc" else build_cluster_planner(); sim = de.DynSim(p, pl, seed=1000 * seed + g); f = sim.field; f.pos = n.X[o].copy(); f.wi_base = n.w[o].copy(); pl.bind_sim(sim)
    cnt = {}; cur = {}; sv = []
    def rr(k, j, others):
        """rate of the hover of UAV k over sensor j: drawn at arrival (UAV not yet uploading), kept until the upload ends"""
        if k not in others: z = np.random.default_rng([seed, g, int(j), cnt.get(j, 0)]).standard_normal(); cnt[j] = cnt.get(j, 0) + 1; s = 10 ** (0.6 * z); cur[k] = (s, float(rate(n, na, s, I)[0]))
        return cur[k][1]
    sim._rate_reuse = rr; q = sim.trace["visit"]
    class V(list):
        def append(s, v): sv.append(cur[v[0]][0]); list.append(s, v)
    sim.trace["visit"] = V(q)
    with contextlib.redirect_stdout(io.StringIO()): sim.run()
    return o, sim, sv


def simulate(n, d, planner="cluster_patrol", seed=1, its=3, dt=1.0):
    use, u, K = d; G, w = n.G, n.W / n.S; na = (np.asarray(use) == 1).sum(1); I = np.zeros(G); T = n.p.T_horizon; ch = 0.
    for it in range(its + 1):
        S = [fly(n, g, u[g], K[g], na[g], I[g], planner, seed) for g in range(G)]; nt = int(max(r.t_land for _, s, _ in S for r in s.records) / dt) + 2; grid = np.arange(nt) * dt; x, y, act, st, v0, te, bits, land, vis, sh = [], [], [], [], [0], [], [], [], [], []
        for g, (o, s, sv) in enumerate(S):
            for k in range(s.p.K):
                ls = np.array(sorted(t for q, t in s.trace["land"] if q == k)); wp = sorted(list(s.trace["wp"].get(k, [])) + [(r.t_launch, *s.p.home) for r in s.records if r.drone == k]) or [(0., *s.p.home)]; q = np.array(wp, float); a = np.full(nt, -1, np.int32)
                x.append(np.interp(grid, q[:, 0], q[:, 1])); y.append(np.interp(grid, q[:, 0], q[:, 2])); st.append(g)
                for v, z in zip(s.trace["visit"], sv):
                    if v[0] != k or v[3] is None: continue
                    a[int(np.ceil(v[2] / dt)):int(np.ceil(v[3] / dt))] = len(vis); i = np.searchsorted(ls, v[3] - 1e-9); vis.append((g, int(o[v[1]]), v[2])); te.append(v[3]); bits.append(v[4]); land.append(ls[i] if i < len(ls) else 1e9); sh.append(z)
                act.append(a); v0.append(len(vis))
        f = lambda z, t: np.ascontiguousarray(z, t); nv = len(vis); rb, td = np.zeros(nv), np.zeros(nv); bits, sh = f(bits, float), f(sh, float)
        L.evtnet_f(len(st), nt, dt, G, n.S, f(x, np.float32), f(y, np.float32), f(st, np.int32), f(act, np.int32), f(n.c[:, 0], float), f(n.c[:, 1], float), f(use, np.int32), w, n.ga, n.gb, 8100.0, n.hu ** 2, n.gx, f(v0, np.int32), f(te, float), bits, f(land, float), sh, 6.0, 7919 * seed + 13, TAB, rb, td)
        vg = np.array([v[0] for v in vis])
        if it == its: break
        N = I.copy()
        for g in range(G):
            q = (vg == g) & (rb > 0)
            if not q.any(): continue
            tgt = (bits[q] / rb[q]).sum(); h = lambda i: (bits[q] / rate(n, na[g], sh[q], i)).sum(); lo, hi = 0.0, 1e4
            for _ in range(40): m = np.sqrt((lo + 1e-3) * (hi + 1e-3)) - 1e-3; lo, hi = (m, hi) if h(m) < tgt else (lo, m)
            N[g] = lo
        ch = float(max(abs(np.log(harm(n, na[g], N[g]) / harm(n, na[g], I[g]))) for g in range(G))); I = N
    J = np.zeros(G); last = np.zeros(len(n.w))
    for v in vis: last[v[1]] = max(last[v[1]], v[2])
    for g in range(G): J[g] = dv.age_J([(vis[i][1], td[i], vis[i][2]) for i in np.where(vg == g)[0]], len(n.w), np.where(n.a == g, n.w, 0.), n.p.T_burnin, T)
    return J, None, ch, int((last <= n.p.T_burnin / 2).sum())


if __name__ == "__main__":
    import time, network_f as nf
    from check_log_design import start
    print(__doc__); r = []
    for lay in (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)):
        for W in (2e5, 1e6):
            n = nf.NetF(*lay, 3, W, 1e8, 1e8); d, _ = start(n); o = np.mean([n.run(d, q)[0] for q in range(8)], 0)[:, 0].sum(); o0 = np.mean([nw.Net.run(n, d, q)[0] for q in range(8)], 0)[:, 0].sum()
            for pl in ("cluster_patrol", "cyc"): t = time.time(); J, _, ch, un = simulate(n, d, pl); J0 = es.simulate(n, d, pl)[0]; r.append((pl, 100 * np.log(J.sum() / o), 100 * np.log(J.sum() / J0.sum()), 100 * np.log(o / o0))); print(f"{lay[0]:17s} W {W/1e3:4.0f} {pl:14s}: event simulator against network_f.c {r[-1][1]:+.1f}; effect of fading: event {r[-1][2]:+.1f}, network {r[-1][3]:+.1f}; last rate change {ch:.4f}, unserved {un}, {time.time()-t:.1f} s")

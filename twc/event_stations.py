"""Several ground stations in the main event simulator (new code, 25 Dec 2026). Every station flies its own dyn_env.DynSim (event-driven, reserve, departure checks, sensor data rates 0.5-1.5 x the mean and UNKNOWN to the planner) with
planner cluster_patrol or cyc (C4, the authors' own) on its own sensors, with its energy share and fleet. The flight traces of all stations are laid over each other; dyn/evtnet.c computes interference, upload rates and deliveries.
DynSim flies at one upload rate per station, so the rate is found by iteration: fly, average the interfered rate over the bits uploaded, fly again (3 flights after the first); the last change of the rate is returned."""
import contextlib, ctypes, dataclasses, io, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw, dyn_env as de, delivery as dv, fast_uavj
from cyclic_sched import build_cyclic_planner
from rr_planner import build_cluster_planner
fast_uavj.install()
L = ctypes.CDLL(os.path.join(HERE, "dyn", "libevtnet.so")); F_, I_, D_ = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float32, np.int32, np.float64)); i_, d_ = ctypes.c_int, ctypes.c_double
L.evtnet.argtypes = [i_, i_, d_, i_, i_, F_, F_, I_, I_, D_, D_, I_, d_, d_, d_, d_, d_, d_, I_, D_, D_, D_, D_, D_]


class P(de.DynParams):
    _home = None
    @property
    def home(s): return s._home


def fly(n, g, u, K, R, planner, seed):
    o = np.where(n.a == g)[0]; p = P(M=len(o), K=int(K), Emax=n.p.Emax * u, layout="paper", coord_mode="exclude", L=2 * np.hypot(*(n.X[o] - n.c[g]).T).mean() / .7652, belief_mode="prior", event_corr_q=0.0, replan_mode="launch", R=R, trace=True)
    p._home = np.array(n.c[g]); pl = build_cyclic_planner() if planner == "cyc" else build_cluster_planner(); sim = de.DynSim(p, pl, seed=1000 * seed + g); f = sim.field; f.pos = n.X[o].copy(); f.wi_base = n.w[o].copy(); pl.bind_sim(sim)
    with contextlib.redirect_stdout(io.StringIO()): sim.run()
    return o, sim


def simulate(n, d, planner="cluster_patrol", seed=1, its=3, dt=1.0):
    """per station: age at the station, age at collection; largest change of the upload rate in the last iteration; sensors not visited after half the burn-in"""
    use, u, K = d; G, w = n.G, n.W / n.S; na = (np.asarray(use) == 1).sum(1); R = np.array([na[g] * w * np.log2(1 + n.ga / (na[g] * w)) for g in range(G)]); R0 = n.run(d, 0)[0][:, 8]; R = np.minimum(R, R0); T = n.p.T_horizon; ch = 0.
    for it in range(its + 1):
        S = [fly(n, g, u[g], K[g], R[g], planner, seed) for g in range(G)]; nt = int(max(r.t_land for _, s in S for r in s.records) / dt) + 2; grid = np.arange(nt) * dt; x, y, act, st, v0, te, bits, land, vis = [], [], [], [], [0], [], [], [], []
        for g, (o, s) in enumerate(S):
            for k in range(s.p.K):
                wp = sorted(s.trace["wp"].get(k, [])); ls = np.array(sorted(t for q, t in s.trace["land"] if q == k)); recs = [r for r in s.records if r.drone == k]; V = [v for v in s.trace["visit"] if v[0] == k and v[3] is not None]; a = np.full(nt, -1, np.int32)
                wp = sorted(wp + [(r.t_launch, *s.p.home) for r in recs]) or [(0., *s.p.home)]; q = np.array(wp, float); x.append(np.interp(grid, q[:, 0], q[:, 1])); y.append(np.interp(grid, q[:, 0], q[:, 2])); st.append(g)
                for v in V: a[int(np.ceil(v[2] / dt)):int(np.ceil(v[3] / dt))] = len(vis); i = np.searchsorted(ls, v[3] - 1e-9); vis.append((g, int(o[v[1]]), v[2])); te.append(v[3]); bits.append(v[4]); land.append(ls[i] if i < len(ls) else 1e9)
                act.append(a); v0.append(len(vis))
        f = lambda z, t: np.ascontiguousarray(z, t); nv = len(vis); rb, td = np.zeros(nv), np.zeros(nv); bits = f(bits, float)
        L.evtnet(len(st), nt, dt, G, n.S, f(x, np.float32), f(y, np.float32), f(st, np.int32), f(act, np.int32), f(n.c[:, 0], float), f(n.c[:, 1], float), f(use, np.int32), w, n.ga, n.gb, 8100.0, n.hu ** 2, n.gx, f(v0, np.int32), f(te, float), bits, f(land, float), rb, td)
        vg = np.array([v[0] for v in vis]); 
        if it == its: break
        N = R.copy()
        for g in range(G): q = (vg == g) & (rb > 0); N[g] = bits[q].sum() / (bits[q] / rb[q]).sum() if q.any() else R[g]
        ch = float(np.abs(np.log(N / R)).max()); R = N
    J = np.zeros(G); Jc = np.zeros(G); last = np.zeros(len(n.w))
    for v in vis: last[v[1]] = max(last[v[1]], v[2])
    for g in range(G): q = np.where(vg == g)[0]; m = np.where(n.a == g, n.w, 0.); J[g] = dv.age_J([(vis[i][1], td[i], vis[i][2]) for i in q], len(n.w), m, n.p.T_burnin, T); Jc[g] = dv.age_J([(vis[i][1], vis[i][2], vis[i][2]) for i in q], len(n.w), m, n.p.T_burnin, T)
    return J, Jc, ch, int((last <= n.p.T_burnin / 2).sum())


if __name__ == "__main__":
    import time
    from check_log_design import start, J1
    for lay in (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253)):
        n = nw.Net(*lay, 3, 2e5, 1e8, 1e8); d, _ = start(n); o = np.mean([n.run(d, r)[0] for r in range(8)], 0)
        for pl in ("cluster_patrol", "cyc"):
            t = time.time(); J, Jc, ch, un = simulate(n, d, pl); print(lay[0], pl, "K", d[2], "J", J.round(-2), "Jc", Jc.round(-2), "| network.c J", o[:, 0].round(-2), "Jc", o[:, 1].round(-2), f"| last rate change {ch:.4f}, unserved {un}, {time.time()-t:.1f} s")

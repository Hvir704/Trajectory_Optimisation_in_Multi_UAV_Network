"""Net with fading (dyn/network_f.c): same class as network.Net, so every planner and competitor runs on it unchanged. rep = tour start AND channel draw (rep 0 for choices, 1-7 for scores)."""
import ctypes, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); sys.path[:0] = [HERE, TWC, os.path.dirname(TWC)]
import numpy as np, network as nw, channel_fade as cf
L = ctypes.CDLL(os.path.join(HERE, "libnetwork_f.so")); a = list(nw.L.network.argtypes); L.network_f.argtypes = a[:15] + [nw.D] + a[15:]
TAB = np.ascontiguousarray(cf._table(), float); assert TAB.shape == (21, 1401)


class NetF(nw.Net):
    def __init__(s, *k, sa=6.0, sb=6.0, ric=1, chan=0, **kw): super().__init__(*k, **kw); s.sa, s.sb, s.ric, s.chan = sa, sb, ric, chan
    def run(s, d, rep=0, ns=0, mb=1.0, ma=1.0, hu=None):
        use, u, K = d; use = np.ascontiguousarray(use, np.int32); st = []; start = [0]; t = []
        for g in range(s.G):
            for q in s.tours(g, int(K[g]), rep): st.append(g); t += list(q); start.append(len(t))
        p = s.p; par = np.array([p.v, p.Pf, p.Ph, p.lam_bits, p.B_bits, p.T_horizon, p.T_burnin, s.W, s.ga, s.gb, 8100.0, s.dt, (s.hu if hu is None else hu) ** 2, s.gx, mb, ma, 1 + rep + 100 * s.chan, s.sa, s.sb, s.ric], float); n = len(st); snap = np.zeros(max(ns, 1) * n * 4); out = np.zeros(s.G * 13); uo = np.zeros(n * 10); s.uo = uo; s.runs += 1
        e = L.network_f(len(s.w), n, s.G, s.S, s.X[:, 0].copy(), s.X[:, 1].copy(), s.w, np.array(st, np.int32), np.array(start, np.int32), np.array(t, np.int32), s.c[:, 0].copy(), s.c[:, 1].copy(), np.array([s.U * u[g] / K[g] for g in range(s.G)]), use, par, TAB, ns, snap, out, uo)
        assert e == 0, e; return out.reshape(s.G, 13), (np.array(st), snap.reshape(-1, n, 4), uo.reshape(n, 10))

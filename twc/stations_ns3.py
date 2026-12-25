"""Python side of ns3sim/stations_ns3.cc: class NetNS has the interface of network.Net, so that designs can be scored on ns-3 and the log-priced method can run on it unchanged. rep = tour start and random run. tau: longest packet in s; chan: 0 free space, 1 exponent 2.2 with
Nakagami fading per packet. n.extra: per station share of lost packets, mean upload rate, mean backhaul rate while sending, share of time in which the station receives."""
import os, subprocess, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
EXE = os.path.join(HERE, "ns3sim", "stations_ns3")


class NetNS(nw.Net):
    def __init__(s, *k, tau=.5, chan=0, **kw): super().__init__(*k, **kw); s.tau, s.chan = tau, chan
    def run(s, d, rep=0, ns=0, **kw):
        use, u, K = np.asarray(d[0]), np.asarray(d[1]), np.asarray(d[2]); p = s.p; tr = [(g, q) for g in range(s.G) for q in s.tours(g, int(K[g]), rep)]; f = lambda a: " ".join(repr(float(x)) for x in np.ravel(a))
        t = [f"{s.G} {s.S} {len(tr)} {len(s.w)}", f([p.v, p.Pf, p.Ph, p.lam_bits, p.B_bits, p.T_horizon, p.T_burnin, s.W, s.ga, s.gb, s.hu - 90, s.hu, s.gx, s.tau]), f"{s.chan} {rep} {ns}", f(s.c), " ".join(str(int(x)) for x in use.ravel()), f(np.c_[s.X, s.w])] + [f"{g} {float(s.U * u[g] / K[g])!r} {len(q)} " + " ".join(str(int(i)) for i in q) for g, q in tr]
        o = subprocess.run([EXE], input="\n".join(t), capture_output=True, text=True); assert o.returncode == 0, o.stderr[-500:]; s.runs += 1; L = [l.split() for l in o.stdout.splitlines()]; get = lambda c: np.array([[float(x) for x in l[1:]] for l in L if l[0] == c])
        S, U, Z = get("S"), get("U"), get("Z"); st = np.array([g for g, _ in tr]); out = np.zeros((s.G, 13)); s.uo = U.ravel()
        for g in range(s.G): x = U[st == g]; T = x[:, :3].sum(); out[g] = [S[g, 0], S[g, 1], *(x[:, :3].sum(0) / max(T, 1)), x[:, 5].sum(), x[:, 6].sum(), 0, S[g, 4], S[g, 5], x[:, 9].sum(), K[g], S[g, 2]]
        s.extra = S[:, 3:]; return out, (st, Z.reshape(-1, len(tr), 4), U)

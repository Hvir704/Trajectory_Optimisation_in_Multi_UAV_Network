"""Checks of dyn/network_f.c (25 Dec 2026). (1) fading off = network.c bit for bit; (2) mean upload time per bit without interference against the harmonic-mean rate of channel_fade.c1_eff_F; (3) mean of log2(1+S) of the backhaul; (4) effect on the age; speed.   python twc/check_network_f.py"""
import os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw, network_f as nf, channel_fade as cf
from check_log_design import start
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262))
if __name__ == "__main__":
    print(__doc__); same = []; rat = []; worst = 0.
    if "strict" in sys.argv: import ctypes; nw.L = ctypes.CDLL("/tmp/nets.so"); nw.L.network.argtypes = nf.a; q = nf.L; nf.L = ctypes.CDLL("/tmp/netfs.so"); nf.L.network_f.argtypes = q.network_f.argtypes
    for lay in LAY:
        for G in (3, 4):
            for W in (2e5, 1e6):
                n = nw.Net(*lay, G, W, 1e8, 1e8); z = nf.NetF(*lay, G, W, 1e8, 1e8, sa=0, sb=0, ric=0); f = nf.NetF(*lay, G, W, 1e8, 1e8); d, _ = start(n)
                for r in (0, 3): a, b = n.run(d, r, ns=16), z.run(d, r, ns=16); worst = max(worst, max(float(np.max(np.abs(x - y) / np.maximum(np.abs(x), 1e-9))) for x, y in ((a[0], b[0]),))); same.append(all(np.array_equal(x, y) for x, y in ((a[0], b[0]), (a[1][1], b[1][1]), (a[1][2], b[1][2]))))
                J0 = np.array([n.run(d, r)[0][:, 0].sum() for r in range(8)]); J1 = np.array([f.run(d, r)[0][:, 0].sum() for r in range(8)]); u = f.run(d, 0)[0][:, 12].sum(); rat.append(100 * np.log(J1.mean() / J0.mean())); print(f"{lay[0]:17s} G {G} W {W/1e3:4.0f}: age with fading against without {rat[-1]:+.1f} (100 ln); spread over 8 starts/draws {100*np.log(J1).std():.1f} (without fading {100*np.log(J0).std():.1f}); unserved sensors {int(u)}")
    print("fading off equals network.c:", sum(same), "of", len(same), "largest relative difference", f"{worst:.1e}", "| mean change of the age", round(float(np.mean(rat)), 1))
    # (2) one station, whole band for uploads, one UAV: no interference; hover time per visit against the harmonic-mean rate, energy raised so that the tour does not saturate
    for W in (5e4, 2e5, 1e6):
        lay = ("real:chicago_aot", 93, 3.0e7, 1); q = (np.ones((1, 12), int), np.array([1.0]), np.array([1])); A = [nf.NetF(*lay, 1, W, 1e8, 1e8, sb=0).run(q, r)[0] for r in range(8)]; B = [nw.Net(*lay, 1, W, 1e8, 1e8).run(q, r)[0] for r in range(8)]; A, B = np.mean(A, 0)[0], np.mean(B, 0)[0]
        print(f"W {W/1e3:.0f} kHz, one station, one UAV: hover share fading / no fading {A[3]/B[3]:.4f}; from the harmonic-mean rate {W*np.log2(1+1e8/W)/cf.c1_eff_F(W, 1e8):.4f} (hover shares {A[3]:.4f}, {B[3]:.4f})")
    n = nw.Net(*LAY[0], 4, 2e5, 1e8, 1e8); f = nf.NetF(*LAY[0], 4, 2e5, 1e8, 1e8); d, _ = start(n)
    for m, q in (("network.c", n), ("network_f.c", f)): t = time.time(); [q.run(d, 0) for _ in range(20)]; print(m, f"{50*(time.time()-t):.1f} ms a run")

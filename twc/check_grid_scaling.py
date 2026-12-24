"""How the cost of one design question grows with the number of sensors M (25 Dec 2026; timing only, used seed 1, nominal channel, one core).
Synthetic layout; energy 15 kJ per sensor and fleet K = M/25, so load and energy per UAV stay fixed. A grid point = one collection run + one backhaul run (heldout19_channels.work).
Grid: 10 splits x fleets 2..2K. Screened search: one curve over the fleets (b = 0.9) + ten points. Coordinate descent is not timed. Model: heldout23_layout.surface over the same grid.
  python twc/check_grid_scaling.py [--c] > twc/check_grid_scaling.txt      (--c: bit-identical C loops)"""
import contextlib, io, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19
from heldout23_layout import surface
from theory_v3 import field
if __name__ == "__main__":
    if "--c" in sys.argv:
        import fast_uavj, fast_relay
        fast_uavj.install(); fast_relay.install()
    print(__doc__.split("\n")[0], "| C loops" if "--c" in sys.argv else "| plain Python", flush=True); t19._setup(); W, ga, gb = 1e6, 1e8, 1e8; sink = io.StringIO()
    for M in (100, 200, 400, 800):
        E, K = 1.5e4 * M, M // 25; Ks = list(range(2, 2 * K + 1)); p, F = field("paper", M, E, t19.side("paper"), 1); c = {(b / 10, k): 1.0 for b in range(1, 11) for k in Ks}
        import theory_v35 as v35
        J = {(b, k): 1.0 for b in t19.BETAS for k in Ks} if hasattr(t19, "BETAS") else {(b, k): 1.0 for b in (.1, .2, .3, .35, .4, .5, .6, .7, .8, .9) for k in Ks}
        t = time.time()
        with contextlib.redirect_stdout(sink): surface(p, F, {q: 3600.0 for q in J}, J, W, ga, gb, "fs", None)
        tm = time.time() - t; n = len(J)
        for pl in t19.PLANNERS:
            s = []
            for b in (0.3, 0.7):
                wb = (1 - b) * W; t = time.time()
                with contextlib.redirect_stdout(sink): t19.work(("N", pl, "paper", M, E, K, 1, b * W, ga, [(wb, __import__("math").log10(gb / wb) * 10, "fs")]))
                s.append(time.time() - t)
            a = sum(s) / 2; print(f"M {M:4d} K {K:3d} {pl:15s} {a:7.2f} s per grid point; grid {n:4d} points {a*n/60:8.1f} min; screened {len(Ks)+10:3d} runs {(a*(len(Ks)+10)+tm)/60:7.1f} min (model {tm:5.1f} s); ratio {a*n/(a*(len(Ks)+10)+tm):4.1f}", flush=True)

"""Decompose the fixed-vs-shared age gap on one instance from the sortie records (diagnostic only)."""
import sys, os, math
import numpy as np
REPO = sys.argv[1]; sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "twc"))
import run_link, run_grid

def go(lay, M, E, K, s, link, C1):
    row = run_link.work((lay, M, E, K, s, link, C1, 20.0, "ps", 1200))
    return row

if __name__ == "__main__":
    lay, M, E, K, s, C1 = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7])
    for link in ("fixed", "shared_ps"):
        keep = {}
        orig = run_link.work
        def hook_capture(sim, _k=keep): _k["sim"] = sim
        # run through run_link (same settings), then read the sim kept in run_link._LAST via a wrapper
        old_pop = run_link._LAST.pop
        row = None
        class Grab(dict):
            def pop(self, k, *a):
                v = dict.pop(self, k, *a); keep["sim"] = v; return v
        run_link._LAST = Grab()
        row = run_link.work((lay, M, E, K, s, link, C1, 20.0, "c1" if link == "fixed" else "ps", 1200))
        sim = keep["sim"]; p = sim.p
        recs = [r for r in sim.records if r.t_launch >= p.T_burnin]
        T = p.T_horizon - p.T_burnin
        visits = sum(r.n_visited for r in recs)
        hop = sum(r.tour_len for r in recs) / max(sum(max(r.n_visited - 1, 0) for r in recs), 1)
        dwell = np.mean([r.dwell_time / max(r.n_visited, 1) for r in recs])
        Ts = np.mean([r.t_land - r.t_launch for r in recs]); left = np.mean([p.E_usable - r.energy_used for r in recs])
        print(f"{link:9s} J {row['J']:.4e} | visits/h {visits / T * 3600:7.1f} | stops/sortie {visits / len(recs):5.1f} | "
              f"hop {hop:6.0f} m | dwell/stop {dwell:6.1f} s | T_s {Ts:6.0f} s | energy left at landing {left / 1e3:6.1f} kJ "
              f"of {p.E_usable / 1e3:.0f} | commute/sortie {np.mean([r.commute_time for r in recs]):5.0f} s | "
              f"breach {row['breach_frac']:.2f} trunc {row['trunc_frac']:.2f} never {row['n_never']}", flush=True)
        cv2 = []; ex = []; w = sim.field.wi_base
        for i, iv in enumerate(sim._vis_int):
            x = np.array(iv[1:])                       # drop the left-censored first interval
            if len(x) >= 3: cv2.append(x.var() / x.mean() ** 2); ex.append((w[i], x.mean(), (x ** 2).mean() / (2 * x.mean())))
        ex = np.array(ex)
        print(f"          inter-visit CV^2 median {np.median(cv2):.3f} mean {np.mean(cv2):.3f} | w-weighted mean interval "
              f"{(ex[:, 0] * ex[:, 1]).sum() / ex[:, 0].sum():6.0f} s | w-weighted E[X^2]/2E[X] {(ex[:, 0] * ex[:, 2]).sum() / ex[:, 0].sum():6.0f} s", flush=True)

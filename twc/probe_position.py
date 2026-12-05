"""Probe (seen data: test-12 seed 216; development only): is backhaul-aware positioning worth a paper section?
Optimistic bound: each UAV transmits, whenever it is farther from the GS than its territory's nearest visited sensor,
at the rate it would have at that sensor's distance, and moving there costs nothing (no time, no energy, collection
unchanged). The age gain of this oracle at the best split bounds what repositioning within a territory can give.
Rerun of C4, M = 100, g_a = 1e8, three layouts, W_t {200 kHz, 1 MHz}, each at the test-12 optimal fleet size, all ten
splits; relay post-processed with the real and the oracle distances for g_b {1e4, 1e6, 1e8}.
Usage: python twc/probe_position.py OUT.txt"""
import inspect, math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import run_grid
import delivery as dv
src = inspect.getsource(dv.relay).replace("def relay(", "def relay_oracle(", 1)
src = src.replace("        pos[k] = d\n", "        pos[k] = np.minimum(d, DCAP.get(k, np.inf))\n", 1)
assert "DCAP" in src
ns = dict(vars(dv)); DCAP = {}; ns["DCAP"] = DCAP; exec(src, ns); relay_oracle = ns["relay_oracle"]
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]; GB = [1e4, 1e6, 1e8]; GA = 1e8; SEED = 216
CASES = [("core", 2e5, 5), ("core", 1e6, 5), ("paper", 2e5, 4), ("paper", 1e6, 5), ("ring", 2e5, 3), ("ring", 1e6, 4)]
c1 = lambda Wt, b: b * Wt * math.log2(1 + GA / (b * Wt))
out = open(sys.argv[1], "w")
def say(s): print(s, flush=True); out.write(s + "\n"); out.flush()
say("J_del real / oracle by split; gain = 1 - min_beta J_oracle / min_beta J_real (fleet fixed at the test-12 optimum)")
for lay, Wt, K in CASES:
    res = {gb: {} for gb in GB}; t0 = time.time()
    for b in B:
        box = {}
        def hook(sim, C1=c1(Wt, b)):
            sim.p.R = C1; sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
        run_grid._SIM_HOOK = hook
        run_grid.one((lay, 100, 1.5e6, K, SEED, "exclude", "launch", 0, 0.0, "prior", 0.0, "cyc", 12600.0, 43200.0, 1200))
        sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records; w = F.wi_base
        DCAP.clear()
        for v in tr["visit"]:
            d = float(np.hypot(*(F.pos[v[1]] - np.asarray(p.home))))
            DCAP[v[0]] = min(DCAP.get(v[0], np.inf), d)
        Wb = (1 - b) * Wt
        for gb in GB:
            s1 = round(10 * math.log10(gb / Wb), 3)
            Jr = dv.age_J(dv.relay(tr, recs, Wb, s1, "fs", home=tuple(p.home)), F.M, w, p.T_burnin, p.T_horizon)
            Jo = dv.age_J(relay_oracle(tr, recs, Wb, s1, "fs", home=tuple(p.home)), F.M, w, p.T_burnin, p.T_horizon)
            res[gb][b] = (Jr, Jo)
    for gb in GB:
        r = res[gb]; br = min(B, key=lambda b: r[b][0]); bo = min(B, key=lambda b: r[b][1])
        say(f"{lay} Wt {Wt:.0e} K {K} gb {gb:.0e}: best real beta {br} J {r[br][0]:.0f} | best oracle beta {bo} J {r[bo][1]:.0f} | "
            f"gain {(1 - r[bo][1] / r[br][0]) * 100:.2f}% | oracle gain at real best split {(1 - r[br][1] / r[br][0]) * 100:.2f}% | {time.time() - t0:.0f} s")

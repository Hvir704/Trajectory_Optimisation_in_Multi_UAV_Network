"""Probe (seen data: test-12 seed 216; development only): the transmitter-count lemma. In the simulator's backhaul
(delivery.relay, unchanged logic, instrumented copy) measure, per UAV j, its activity rho_j = share of its airborne
steps in which it transmits; the time-average number of transmitters n_bar (mean |active| over steps with any UAV
airborne); the count a transmitting UAV sees, E_seen = mean |active| over (UAV, step) pairs with that UAV active; and
the independence prediction 1 + sum_{j != k} rho_j averaged over the same pairs. If transmissions were independent
the last two would agree; the overall time average n (what delay_rbm2 used) is the comparison.
Usage: python twc/probe_ncount.py OUT.txt"""
import inspect, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import run_grid
import delivery as dv
src = inspect.getsource(dv.relay).replace("def relay(", "def relay_rec(", 1)
src = src.replace("        act = [k for k in range(K) if q[k] and k in air and air[k][it]]\n",
                  "        act = [k for k in range(K) if q[k] and k in air and air[k][it]]\n"
                  "        REC.append((tuple(act), tuple(k for k in range(K) if k in air and air[k][it])))\n", 1)
assert "REC.append" in src
ns = dict(vars(dv)); REC = []; ns["REC"] = REC; exec(src, ns); relay_rec = ns["relay_rec"]
GA = 1e8; SEED = 216
CASES = [("core", 1e6, 5), ("paper", 2e5, 4), ("ring", 1e6, 4), ("core", 2e5, 8), ("paper", 1e6, 7)]
c1 = lambda Wt, b: b * Wt * math.log2(1 + GA / (b * Wt))
out = open(sys.argv[1], "w")
def say(s): print(s, flush=True); out.write(s + "\n"); out.flush()
say("per case: rho range | n_bar (time average) | E_seen (count seen by a transmitter) | independence prediction | ratio seen/pred")
allr = []
for lay, Wt, K in CASES:
    for b in (0.3, 0.6, 0.9):
        box = {}
        def hook(sim, C1=c1(Wt, b)):
            sim.p.R = C1; sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
        run_grid._SIM_HOOK = hook
        run_grid.one((lay, 100, 1.5e6, K, SEED, "exclude", "launch", 0, 0.0, "prior", 0.0, "cyc", 12600.0, 43200.0, 1200))
        sim = box["sim"]; p = sim.p; tr, recs = sim.trace, sim.records
        for gb in (1e6, 1e8):
            Wb = (1 - b) * Wt; s1 = round(10 * math.log10(gb / Wb), 3); REC.clear()
            relay_rec(tr, recs, Wb, s1, "fs", home=tuple(p.home))
            ids = sorted({k for _, airb in REC for k in airb})
            nair = {k: sum(k in airb for _, airb in REC) for k in ids}
            rho = {k: sum(k in act for act, _ in REC) / max(nair[k], 1) for k in ids}
            steps = [(act, airb) for act, airb in REC if airb]
            nbar = float(np.mean([len(act) for act, _ in steps]))
            seen = [len(act) for act, _ in steps for k in act]
            pred = [1 + sum(rho[j] for j in airb if j != k) for act, airb in steps for k in act]
            if not seen: continue
            r = np.mean(seen) / np.mean(pred); allr.append(r)
            say(f"{lay} Wt {Wt:.0e} K {K} beta {b} gb {gb:.0e}: rho {min(rho.values()):.2f}-{max(rho.values()):.2f} | n_bar {nbar:.2f} | "
                f"E_seen {np.mean(seen):.2f} | pred {np.mean(pred):.2f} | seen/pred {r:.3f} | seen/n_bar {np.mean(seen) / max(nbar, 1e-9):.2f}")
say(f"seen/pred over {len(allr)} cases: median {np.median(allr):.3f}, range {min(allr):.3f}-{max(allr):.3f}")

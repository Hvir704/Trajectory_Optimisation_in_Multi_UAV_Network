"""Probe 9 (exploratory, seen seeds 1-2): does the optimal access/backhaul split move across realistic link budgets,
and does any fixed split survive? Sensor link budget g_a in {1e7, 1e8, 1e9} Hz (received SNR x bandwidth at the hover
point: about 0, 10, 20 dBm sensors), backhaul g_b at 1 km in {1e7, 1e8, 1e9, 1e10} Hz (free space, 10 m mast).
C4 and cluster patrol; cells and K grids as tests 4-6; W_t {200 kHz, 1 MHz}; beta grid as before.
Spawn-safe (delivery_runner); resumable; edge extension as in tests 4-6.
  python twc/probe9_linkbudget.py run --procs N
  python twc/probe9_linkbudget.py analyse"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [1, 2]                     # seen (probe 7b); no held-out seed is used
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GAS = [1e7, 1e8, 1e9]; GBS = [1e7, 1e8, 1e9, 1e10]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
ENV = "fs"
RUNS = os.path.join(HERE, "probe9_runs.csv")


def c1_of(Wt, beta, ga): Wa = beta * Wt; return Wa * math.log2(1 + ga / Wa)


def c1_groups():
    g = {}
    for ga in GAS:
        for Wt in WTS:
            for b in BETAS:
                Wb = (1 - b) * Wt
                g.setdefault(round(c1_of(Wt, b, ga), 1), set()).update(
                    (round(Wb, 1), round(10 * math.log10(gb / Wb), 3), ENV) for gb in GBS)
    return {k: sorted(v) for k, v in g.items()}


def jobs(extra=None):
    out = []
    for pl in PLANNERS:
        for C1, bhs in sorted(c1_groups().items()):
            for lay, M, E in CELLS:
                for s in SEEDS:
                    ks = KGRID[(lay, M)] if extra is None else extra.get((pl, lay, M, s), [])
                    for K in ks: out.append((pl, lay, M, E, K, s, C1, tuple(bhs)))
    return out


def load_runs():
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS, newline="")):
        inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for ga in GAS:
            for Wt in WTS:
                for b in BETAS:
                    if abs(c1_of(Wt, b, ga) - C1) / C1 > 1e-6: continue
                    if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                    elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                        gb = 10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"])))
                        sim[inst + (ga, Wt, float(gb))][(b, K)] = float(r["J_del"])
    return sim, col


def edges():
    sim, _ = load_runs(); extra = {}
    for (pl, lay, M, s, ga, Wt, gb), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "run":
        import delivery_runner as dr
        dr.run_all(jobs(), RUNS, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            dr.run_all(jobs(ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "count":
        j = jobs(); print(len(j), "jobs;", len(c1_groups()), "access rates")

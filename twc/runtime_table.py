"""Run-time table (19 Dec 2026): wall-clock cost of a design question for each method, on one core of the sandbox.
Cost of a simulated grid point = recorded seconds of its simulation job (collection run plus the delivery of every
backhaul option of that access setting; an upper bound for one question) in test 20's nominal world, by planner and
layout. Runs per method: mean distinct grid points simulated per question in test 16 (heldout16{a,b}_choices.csv).
Model cost of the screened search: measured time of heldout19_channels.screen on test 20's nominal questions.
  python twc/runtime_table.py > twc/runtime_table.txt"""
import csv, os, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19

METHODS = [("exhaustive", "exhaustive grid"), ("screen10", "screened search (Alg. 2)"), ("coord", "coordinate descent"),
           ("random40", "random search, 40"), ("bo20", "Bayesian optimisation, 20"), ("alg1", "model-only rule (Alg. 1)")]


def main():
    print(__doc__.split("\n")[0])
    secs = defaultdict(list)
    for part, lay in (("a", "paper"), ("b", "chicago")):
        for r in csv.DictReader(open(os.path.join(HERE, f"heldout20{part}_runs.csv"))):
            if r["world"] == "N" and r["mode"] == "collect": secs[(r["planner"], part)].append(float(r["secs"]))
    print("seconds per simulated grid point (test 20, world N, sandbox core): " + "; ".join(
        f"{pl} {part}: median {np.median(v):.1f}, mean {np.mean(v):.1f}" for (pl, part), v in sorted(secs.items())))
    runs = defaultdict(list)
    for part in ("a", "b"):
        for r in csv.DictReader(open(os.path.join(HERE, f"heldout16{part}_choices.csv"))):
            for m, _ in METHODS:
                if f"runs_{m}" in r and r[f"runs_{m}"] != "": runs[(r["planner"], m)].append(float(r[f"runs_{m}"]))
    # model cost of the screen
    t19._setup()
    from theory_v3 import field
    P = dict(t19.PART["a"]); P["SEEDS"] = [252]
    sim, col = t19.load_runs(P, os.path.join(HERE, "heldout20a_runs.csv"))
    keys = sorted(sim["N"])[:12]; ts = []; FC = {}
    for key in keys:
        pl, lay, M, E, s, ga, Wt, gb, env = key
        if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, t19.side(lay), s)
        p, F = FC[(lay, M, E, s)]
        t0 = time.process_time(); t19.screen(p, F, sim["N"][key], col["N"][key[:7]], Wt, ga, gb, env, None)
        ts.append(time.process_time() - t0)
    print(f"model ranking inside the screened search: median {np.median(ts):.2f} s CPU per question ({len(ts)} questions)")
    print("\nmethod                        planner         runs (test 16)   est. minutes per question (paper / Chicago)")
    for m, lab in METHODS:
        for pl in ("cyc", "cluster_patrol"):
            v = runs.get((pl, m))
            if not v: continue
            n = np.mean(v); extra = np.median(ts) if m == "screen10" else 0.0
            ests = [(n * np.mean(secs[(pl, part)]) + extra) / 60 for part in ("a", "b")]
            print(f"{lab:29s} {pl:15s} {n:7.1f}          {ests[0]:6.1f} / {ests[1]:6.1f}")
    print("\nNote: alg1's runs are its collection runs (no GS-side simulation); the table charges them at the same cost per "
          "point, an upper bound since they need no delivery computation.")


if __name__ == "__main__":
    main()

"""check_decision_margin.py on test 23's runs (post hoc, 23 Dec 2026): unevenness of the channel's effect against the nominal margin, fleet and split.
  python twc/check_margin_t23.py > twc/check_margin_t23.txt"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, check_decision_margin as m
LA = ("real:metr_la", 151, 3.04e6); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))})
m.SOURCES = [("t23", "c", "heldout23_runs.csv", 262)]


def rule(D):
    import numpy as np
    a = np.array([r for k, v in D.items() if k[2] == "fleet" for r in v]); print("\nnominal fleet margin as an advance test on test 23")
    for lo, hi in ((0, .02), (.02, .05), (.05, .10), (.10, .20), (.20, 9)):
        q = a[(a[:, 3] >= lo) & (a[:, 3] < hi)]
        if len(q): print(f"   margin {100*lo:.0f}-{100*min(hi, 1):.0f}%: {len(q)} pairs; fleet moves {100*q[:,5].mean():.1f}%; loss mean {100*q[:,4].mean():.2f}%, max {100*q[:,4].max():.2f}%")


m.rule = rule; m.main()

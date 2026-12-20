"""Check round TWC: the post hoc numbers of Sec. 'Fleet before deployment, split on site' on test 19's grids
(check_robust_design.txt): minimax single design, nominal design, fleet fixed / split fixed worst cases.
  python twc/checks_twc/ck_robust19.py > twc/checks_twc/ck_robust19.txt"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ck_load import load_worlds, argmin, regret
W = ["N", "F3", "F6", "F10", "R0", "U6", "IU"]
P1 = []; NOM = []; FF = []; SF = []
for part in "ab":
    J, Jc, _ = load_worlds(os.path.join(TWC, f"heldout19{part}_runs.csv"))
    for q in sorted(J["N"]):
        if not all(q in J[w] and len(J[w][q]) == len(J["N"][q]) for w in W): continue
        X = sorted(J["N"][q]); R = {w: {x: regret(J[w][q], x) for x in X} for w in W}
        bN, KN = argmin(J["N"][q])
        P1.append(min(max(R[w][x] for w in W) for x in X)); NOM.append(max(R[w][(bN, KN)] for w in W))
        FF.append(max(min(R[w][x] for x in X if x[1] == KN) for w in W)); SF.append(max(min(R[w][x] for x in X if x[0] == bN) for w in W))
a = lambda v: f"mean {100*np.mean(v):.2f}%, median {100*np.median(v):.2f}%, max {100*np.max(v):.1f}%"
print(f"test 19 ({len(P1)} questions): minimax single design {a(P1)}; nominal design worst case {a(NOM)}; "
      f"nominal fleet, split re-chosen {a(FF)}; nominal split, fleet re-chosen {a(SF)}; P1 <= nominal/4 in "
      f"{100*np.mean(np.array(P1) >= np.array(NOM)/4):.0f}% of questions (P1 >= NOM/4)")

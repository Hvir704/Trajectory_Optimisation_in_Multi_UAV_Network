"""Post hoc on test 22 (after scoring): the two-stage design with an on-site stage that knows only the channel's effective rate. Fleet = the
nominal optimum K_N; split = argmin_b J_E:w(b, K_N) (ten deterministic runs at the effective rate) against the best split at K_N in the
channel itself (test 20-21's second stage) and the nominal split.
  python twc/posthoc_t22_twostage.py > twc/posthoc_t22_twostage.txt"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout22_effrate as h22
print(__doc__.split("\n")[0])
for part in "ab":
    sim, col = h22.load(part, False)
    for pl in t19.PLANNERS:
        A = []
        for k in sorted(x for x in sim["N"] if x[0] == pl):
            N = sim["N"][k]; bN, KN = min(N, key=lambda q: (N[q], q)); Bs = [q[0] for q in N if q[1] == KN]
            for w in t19.FADED:
                J = sim[w][k]; lo = min(J.values()); E = sim["E:" + w][k]; bE = min(Bs, key=lambda b: (E[(b, KN)], b))
                A.append((J[(bN, KN)] / lo - 1, J[(bE, KN)] / lo - 1, min(J[(b, KN)] for b in Bs) / lo - 1))
        a = 100 * np.array(A); print(f"   {part} {pl:15s} {len(a)} pairs, mean (max) regret: nominal design {a[:,0].mean():.2f}% ({a[:,0].max():.1f}); nominal fleet + split from the effective rate "
                                     f"{a[:,1].mean():.2f}% ({a[:,1].max():.1f}); nominal fleet + best split in the channel {a[:,2].mean():.2f}% ({a[:,2].max():.1f})")

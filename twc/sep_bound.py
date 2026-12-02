"""Separability bound regret <= L^2 / (2 kappa) (DELIVERY_THEORY section 9) checked on test-7 data (both planners).
At beta*: R(K) = J_del - J_collect (simulated), J_c = J_collect; window [min(K_c, K*) - 3, max(K_c, K*) + 3] of the K grid;
L = largest |R(K') - R(K)| / |K' - K| over adjacent grid points; kappa = smallest 2 (J_c(K) - J_c(K_c)) / (K - K_c)^2.
Output sep_bound.txt."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import heldout7_delivery as h7
sim, col = h7.load_runs(); out = []; skip = 0
for key, cu in sim.items():
    if len({b for b, _ in cu}) < 6: continue
    c = col[key[:6]]; q = min(cu, key=cu.get); b = q[0]; Js = cu[q]
    ks = sorted(k for bb, k in c if bb == b and (b, k) in cu)
    Kc = min(ks, key=lambda k: c[(b, k)]); R = lambda k: cu[(b, k)] - c[(b, k)]
    lo, hi = min(Kc, q[1]), max(Kc, q[1]); win = [k for k in ks if lo - 3 <= k <= hi + 3]
    if len(win) < 2: skip += 1; continue
    L = max(abs(R(y) - R(x)) / (y - x) for x, y in zip(win, win[1:]))
    kap = min(2 * (c[(b, k)] - c[(b, Kc)]) / (k - Kc) ** 2 for k in win if k != Kc)
    out.append(((cu[(b, Kc)] - Js) / Js, L * L / (2 * kap) / Js if kap > 0 else np.inf))
o = np.array(out); reg, bd = o[:, 0], o[:, 1]
lines = [f"test 7, {len(o)} instance-configs ({skip} skipped: fewer than two K values at beta*)",
         f"separability regret mean {reg.mean() * 100:.2f}%, max {reg.max() * 100:.1f}%",
         f"bound holds in {np.mean(bd >= reg - 1e-12) * 100:.1f}% of configurations",
         f"bound < 1%: {np.mean(bd < 0.01) * 100:.0f}% of configurations, mean regret there {reg[bd < 0.01].mean() * 100:.2f}%",
         f"bound >= 5%: {np.mean(bd >= 0.05) * 100:.0f}%, mean regret there {reg[bd >= 0.05].mean() * 100:.2f}%"]
open(os.path.join(HERE, "sep_bound.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

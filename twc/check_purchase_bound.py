"""Numerical check of the purchase-cost propositions (DELIVERY_THEORY 10au; paper prop:buy), on random ages and on the seen grids of tests 19-24.
V_w(K): age in channel w with the best split; V_0 nominal; d_w = ln V_w - ln V_0; v_w(Kb) = ln[min_{K<=Kb} V_w / min_K V_w]; C(Kb) = rho Kb + E v_w(Kb);
K_rho = argmin ln V_0(K) + rho K; m_rho(K) = [ln V_0(K) + rho K] - [ln V_0(K_rho) + rho K_rho] >= 0.
(a) value of the UAV that raises the purchase from Kb-1 to Kb: s = [min_{K<Kb} ln V_w(K) - ln V_w(Kb)]^+; zero unless a best fleet of the channel is >= Kb ... checked as s <= v(Kb-1) 1{K* >= Kb}
(b) excess cost C(K_rho) - min C <= E max_K [d_w(K_rho) - d_w(K) - m_rho(K)]^+
(c) the additional UAV is never worth buying at price rho when E [d_w(K_rho) - d_w(K_rho+1) - m_rho(K_rho+1)]^+ = 0; in general s_w(K_rho+1) - rho <= d_w(K_rho) - d_w(K_rho+1) - m_rho(K_rho+1) where s > 0
  python twc/check_purchase_bound.py > twc/check_purchase_bound.txt"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]


def check(L0, L, rho):
    """L0: ln V_0 over K = 1..n, L: channels x n. Returns slack of (b), excess, and violations of (a) and (c)."""
    n = len(L0); K = np.arange(1, n + 1); v = np.minimum.accumulate(L, axis=1) - L.min(1, keepdims=True); C = rho * K + v.mean(0); p = L0 + rho * K; k = int(np.argmin(p)); m = p - p[k]; d = L - L0
    ex = C[k] - C.min(); bound = np.maximum(d[:, [k]] - d - m, 0).max(1).mean(); s = v[:, :-1] - v[:, 1:]; ks = L.argmin(1); bad = 0
    for j in range(1, n):
        run = L[:, :j].min(1); bad += (np.abs(s[:, j - 1] - np.maximum(run - L[:, j], 0)) > 1e-9).sum() + (s[:, j - 1] > v[:, j - 1] * (ks >= j) + 1e-9).sum()
    if k + 1 < n: t = d[:, k] - d[:, k + 1] - m[k + 1]; q = s[:, k] > 1e-12; bad += ((s[:, k] - rho)[q] > t[q] + 1e-9).sum()
    return bound - ex, ex, bound, bad


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); rng = np.random.default_rng(1); w = 1e9; bad = pos = 0; N = 200000
    for _ in range(N):
        n = rng.integers(2, 10); L0 = rng.normal(0, rng.choice([.01, .1, 1]), n); L = L0 + rng.normal(0, rng.choice([.01, .1, 1]), (rng.integers(1, 7), n)); s, e, b, x = check(L0, L, rng.choice([0, .005, .02, .1, .5])); w = min(w, s); bad += x; pos += e > 1e-12
    print(f"random ages: {N} cases, smallest slack of (b) {w:.2e}, violations of (a), (c) {bad}; excess cost positive in {pos}")
    from check_spare_value import questions, sources
    import heldout19_channels as t19
    Q = questions(sources())
    for rho in (0.5, 1, 2, 5, 10):
        A = []; bad = 0
        for _, _, KN, V in Q:
            Ks = sorted(V["N"]); s, e, b, x = check(np.array([V["N"][K] for K in Ks]), np.array([[V[c][K] for K in Ks] for c in t19.FADED]), rho / 100); A.append((100 * s, 100 * e, 100 * b)); bad += x
        A = np.array(A); print(f"tests 19-24, {len(A)} questions, rho {rho:4.1f}: excess cost mean {A[:,1].mean():.2f} max {A[:,1].max():.1f}; bound mean {A[:,2].mean():.2f} max {A[:,2].max():.1f}; smallest slack {A[:,0].min():.2e}; violations {bad}; bound zero in {100*np.mean(A[:,2] < 1e-9):.0f}%")

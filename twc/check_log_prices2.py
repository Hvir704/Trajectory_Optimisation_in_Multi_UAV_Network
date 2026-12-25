"""Prices of energy and access band read from one run, per territory (25 Dec 2026, exploratory, seen seeds): why does the station-average version fail? Finite differences of size e (ln steps +-e) averaged over 8 tour starts,
against sum_k J_c,k c_k/f_k (energy) and sum_k J_c,k (h_k + c_k s_k)/f_k (access); c_k = commute time LESS the tour legs skipped by going home, f_k = 1 - h_k - c_k. Split by whether every sensor stays within reach (sortie energy >= 2 r_max P_f/v + P_h B/C_1) over the whole step."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)); ES = (.08, .2, .35)
def job(a):
    lay, W, K, na, uf = a; n = nw.Net(*lay, 3, W, 1e8, 1e8); p = n.p; use = np.zeros((3, 12), int); rows = []
    for g in range(3): use[g, 4 * g:4 * g + na] = 1; use[g, 4 * g + na:4 * g + 4] = 2
    def r(u=1., mb=1., ma=1.):
        z = [n.run((use, np.full(3, uf * u / 3), [K] * 3), k, mb=mb, ma=ma, hu=1e-9) for k in range(8)]; return np.mean([q[0] for q in z], 0), np.mean([q[1][2] for q in z], 0), z[0][1][0]
    o, uo, st = r(); T = uo[:, :3] / uo[:, :3].sum(1, keepdims=True); f, h, c = T.T; sk = uo[:, 8] / uo[:, :3].sum(1); cn = np.maximum(c - sk, 0); fn = np.maximum(1 - h - cn, 1e-3); s = (p.Ph - p.Pf) * h / (p.Pf + (p.Ph - p.Pf) * h); pu = uo[:, 4] * cn / fn; pa = uo[:, 4] * (h + cn * s) / fn
    rm = np.array([np.hypot(*(n.X[n.a == g] - n.c[g]).T).max() for g in range(3)]); need = lambda ca, g: 2 * rm[g] * p.Pf / p.v + p.Ph * p.B_bits / ca
    for e in ES:
        A = r(u=np.exp(e))[0], r(u=np.exp(-e))[0]; B = r(ma=np.exp(e))[0], r(ma=np.exp(-e))[0]
        for g in range(3):
            q = st == g; Eb = n.U * uf / 3 / K; ok = Eb * np.exp(-e) >= need(o[g, 8], g) and Eb >= need(o[g, 8] * np.exp(-e), g); J = o[g, 1]
            rows.append((e, ok, 100 * (A[1][g, 1] - A[0][g, 1]) / (2 * e * J), 100 * (B[1][g, 1] - B[0][g, 1]) / (2 * e * J), 100 * pu[q].sum() / J, 100 * pa[q].sum() / J, Eb / need(o[g, 8], g), uo[q, 7].sum() / max(o[g, 10], 1)))
    return rows
if __name__ == "__main__":
    print(__doc__); J = [(l, W, K, na, uf) for l in LAY for W in (2e5, 1e6) for K in (2, 3) for na in (2, 3) for uf in (1., 1.8)]
    with Pool(2) as P: R = np.array([x for r in P.imap(job, J) for x in r], float)
    for e in ES:
        for ok in (1, 0):
            q = (R[:, 0] == e) & (R[:, 1] == ok)
            if q.sum() < 5: continue
            for nm, i in (("energy", 2), ("access", 3)): a, b = R[q, i], R[q, i + 2]; print(f"step +-{e:.2f} {'all in reach' if ok else 'some out of reach':17s} n {q.sum():3d} {nm}: measured median {np.median(a):6.1f}, price {np.median(b):6.1f}, ratio of sums {b.sum()/a.sum():5.2f}, corr {np.corrcoef(a,b)[0,1]:5.2f}, mean |diff| {np.abs(a-b).mean():5.1f}")
    print("energy left at landing, median share %.2f" % np.median(R[:, 7]))

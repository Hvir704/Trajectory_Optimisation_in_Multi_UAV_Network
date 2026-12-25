"""Prediction of the gain of staggering from ONE aligned run, with the queue REPLAYED instead of priced (26 Dec 2026, post hoc, pairs of check_stag_value.py). In an aligned map no slice carries uploads at one station and backhaul at another, so the backhaul never touches the flights: visits, uploads and landings
of the log stay as they are, and the logged queues can be served again at phi times the logged rates. (Implemented as a run of the same design with all backhaul rates times phi, which does exactly that.) phi and the change of the upload time come from the logged positions, as in dyn/planner.c.
Compared: power law R phi^(-P/R) of the planner; replay. 100 ln.   python twc/check_stag_replay.py"""
import os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import csv, numpy as np, network as nw
from stag import smap
from check_log_design import start
def rates(n, st, Z, U, sa=None, sh=None):
    """mean upload time per bit and mean n/r per station over the snapshots for band map U; sa, sh: scaling of the other stations' backhaul and upload activity"""
    G, S = U.shape; ws = n.W / S; na, nb = (U == 1).sum(1), (U == 2).sum(1); sa = np.ones(G) if sa is None else sa; sh = np.ones(G) if sh is None else sh; A = [[] for _ in range(G)]; B = [[] for _ in range(G)]; one = np.arange(len(st))
    for z in Z:
        P, hov, q = z[:, :2], z[:, 2] > 0, z[:, 3] > 0; d2s = ((P[:, None] - n.c[None]) ** 2).sum(2); nq = np.array([(q & (st == g)).sum() for g in range(G)]); IB, IS = np.zeros((G, G)), np.zeros((G, G))
        for j in range(G): IB[:, j] = (n.gb * (1e6 + 8100) / (d2s[(st == j) & q] + 8100)).sum(0) / ws; IS[:, j] = (n.gx * n.ga * n.hu ** 2 / (d2s[(st == j) & hov] + n.hu ** 2)).sum(0) / ws
        D = np.maximum(((P[:, None] - P[None]) ** 2).sum(2), 1e4)
        for k in np.where(hov)[0]:
            g = st[k]; I = np.ones(S)
            for j in range(G):
                o = (st == j) & (one != k)
                if j != g and nb[j]: I += (U[j] == 2) * sa[j] / nb[j] * (n.gb * 1e6 / D[k][o & q]).sum() / ws
                I += (U[j] == 1) * (sh[j] / na[j]) * (n.ga * n.hu ** 2 / (((P[k] - P) ** 2).sum(1)[o & hov].clip(1e4) + n.hu ** 2)).sum() / ws
            A[g].append(1 / (ws * np.log2(1 + n.ga / (na[g] * ws) / I)[U[g] == 1].sum()))
        for k in np.where(q)[0]:
            g = st[k]; I = np.ones(S)
            for j in range(G):
                if j != g: I += (U[j] == 2) * (sa[j] / nb[j] * IB[g, j]) + (U[j] == 1) * (sh[j] / na[j] * IS[g, j])
            B[g].append(nq[g] / (ws * np.log2(1 + nq[g] * n.gb * (1e6 + 8100) / (d2s[k, g] + 8100) / (nb[g] * ws) / I)[U[g] == 2].sum()))
    iso = [1 / (a * ws * np.log2(1 + n.ga / (a * ws))) for a in na]; return np.array([np.mean(a) if a else i for a, i in zip(A, iso)]), np.array([1 / np.mean(b) if b else np.nan for b in B])
def replay(n, d0, U1, r):
    out, (st, Z, uo) = r; G = n.G; x0, r0 = rates(n, st, Z, d0[0]); act = np.array([Z[:, st == g, 3].mean() for g in range(G)]); sa = sh = np.ones(G)
    for _ in range(2): x1, r1 = rates(n, st, Z, U1, sa, sh); r1 = np.where(np.isnan(r1), r0, r1); sh = np.minimum(x1 / x0, 3); sa = np.minimum(1, act * r0 / r1) / np.maximum(act, .02); sa = np.where(np.isnan(sa), 1, sa)
    p = n.p; om = (p.Ph - p.Pf) / p.Pf; lg = nw.log_of(n, r)[8].reshape(-1, 8); J = 0; phi = np.where(np.isnan(r1 / r0), 1, r1 / r0)
    for g in range(G):
        x = x1[g] / x0[g]; o = n.run(d0, 0, mb=phi[g])[0]; Rn = o[g, 0] - o[g, 1]; Jc = Jn = 0
        for q in lg[st == g]:
            if q[3] <= 0: continue
            h1 = q[1] * x; c1 = q[2] * (1 + om * h1) / (1 + om * q[1]); f1 = 1 - h1 - c1
            if f1 < .03: return np.nan, phi
            Jc += q[3]; Jn += q[3] * q[0] / f1
        J += Jn + Rn * Jn / Jc
    return J, phi
if __name__ == "__main__":
    print(__doc__); K = []
    for t in (26, 27):
        for r in csv.DictReader(open(os.path.join(HERE, f"heldout{t}_runs.csv"))):
            k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"]))
            if k not in K: K.append(k)
    Z = []
    for k in K:
        n = nw.Net(*k)
        for b in range(1, 12 // n.G + 1):
            d0, ok = start(n, 12 - b, b); U1 = smap(n.G, 12, b); r = n.run(d0, 0, ns=64)
            if r[0][:, 12].any(): continue
            J = r[0][:, 0].sum(); p = nw.predict(n, nw.log_of(n, r), d0, (U1, d0[1], d0[2])).sum(); w, phi = replay(n, d0, U1, r); q = n.run((U1, d0[1], d0[2]), 0)[0]
            if q[:, 12].any() or p > 1e17: continue
            Z.append((n.G, k[5], b, 100 * np.log(p / J), 100 * np.log(w / J), 100 * np.log(q[:, 0].sum() / J), np.median(phi)))
    Z = np.array(Z); np.savetxt(os.path.join(HERE, "check_stag_replay_data.csv"), Z, delimiter=",", header="G,W,b,price,replay,simulated,phi", comments="", fmt="%.4f")
    for nm, q in (("all", Z[:, 0] > 0), ("200 kHz", Z[:, 1] == 2e5), ("1 MHz", Z[:, 1] == 1e6)):
        x = Z[q & ~np.isnan(Z[:, 4])]; f = lambda i: f"mean {x[:, i].mean():+.1f}, correlation {np.corrcoef(x[:, i], x[:, 5])[0, 1]:.2f}, mean |error| {np.abs(x[:, i] - x[:, 5]).mean():.1f}, sign right {np.mean(np.sign(x[:, i]) == np.sign(x[:, 5])):.2f}"; print(f"{nm}: n {len(x)}; simulated mean {x[:, 5].mean():+.1f}; price: {f(3)}; replay: {f(4)}; median phi {np.median(x[:, 6]):.1f}")

"""Do the prices read from ONE run predict how age responds? (25 Dec 2026, exploratory, seen seeds.) Single stations of the G = 3, 4 settings run in isolation (all slices own band share), finite differences of +-8% averaged over the 8 tour
starting points. Prices (per unit of ln): energy: J_c c/f; access rate: J_c (h + c s)/f, s = (Ph-Pf)h/(Pf+(Ph-Pf)h); backhaul rate: P, the pathwise derivative from the delivered chunks. f, h, c: shares of time touring, hovering, commuting."""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262))
if __name__ == "__main__":
    print(__doc__); e = 0.08; rows = []
    for lay in LAY:
        for W in (2e5, 1e6):
            n = nw.Net(*lay, 3, W, 1e8, 1e8); p = n.p
            for K in (2, 3):
                for na in (2, 3):
                    use = np.zeros((3, 12), int)
                    for g in range(3): use[g, 4 * g:4 * g + na] = 1; use[g, 4 * g + na:4 * g + 4] = 2
                    r = lambda u=1., mb=1., ma=1.: np.mean([n.run((use, np.full(3, u / 3), [K] * 3), k, mb=mb, ma=ma, hu=1e-9)[0] for k in range(8)], 0)
                    o = r(); fd = lambda c, **kw: (r(**{k: 1 + v for k, v in kw.items()})[:, c] - r(**{k: 1 / (1 + v) for k, v in kw.items()})[:, c]) / (2 * np.log(1 + e))
                    eu, ea, eb = fd(1, u=e), fd(1, ma=e), fd(0, mb=e); eU, eA = fd(0, u=e), fd(0, ma=e)
                    f, h, c = o[:, 2], o[:, 3], o[:, 4]; s = (p.Ph - p.Pf) * h / (p.Pf + (p.Ph - p.Pf) * h); J, Jc = o[:, 0], o[:, 1]
                    for g in range(3): rows.append((lay[0], W, K, na, g, *(-100 * np.array([eu[g] / Jc[g], ea[g] / Jc[g], eb[g] / J[g], eU[g] / J[g], eA[g] / J[g]])), 100 * c[g] / f[g], 100 * (h[g] + c[g] * s[g]) / f[g], 100 * o[g, 5] / J[g], 100 * (1 - Jc[g] / J[g])))
    R = np.array([r[5:] for r in rows]); names = ("energy -> collection age", "access -> collection age", "backhaul -> station age")
    for i, nm in enumerate(names):
        a, b = R[:, i], R[:, 5 + i]; print(f"{nm:28s}: measured elasticity (%) median {np.median(a):5.1f} IQR {np.percentile(a,25):.1f}-{np.percentile(a,75):.1f}; price median {np.median(b):5.1f}; ratio of sums {b.sum()/a.sum():.2f}; correlation {np.corrcoef(a,b)[0,1]:.2f}; mean |difference| {np.abs(a-b).mean():.1f}")
    print("energy -> station age measured median %.1f, access -> station age %.1f; delivery share of the age median %.0f%%" % (np.median(R[:, 3]), np.median(R[:, 4]), np.median(R[:, 8]))); pass
    for r in rows[::4]: print(r[0][:12], int(r[1] / 1e3), *r[2:5], "measured U A B %5.1f %5.1f %5.1f | U,A on J %5.1f %5.1f | price %5.1f %5.1f %5.1f | delivery %3.0f" % r[5:])

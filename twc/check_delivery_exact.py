"""Post hoc (20 Dec 2026): how loose is the "completion >= mean bit time" relaxation of the delivery LP? (DELIVERY_THEORY 10aj)
The LP converse (10ag-10ah) charges each chunk the mean delivery time of its bits. Here, on small groups of chunks,
the same problem is solved with exact completion times by a MILP and compared with the LP and with achievable schedules.
Group bound. Split the chunks of a question into groups. For any delivery scheme, its schedule restricted to one group
is feasible for that group alone with the whole capacity, so sum_g min_g <= minimum over schemes of the whole penalty.
Each group's minimum is bounded below by
  LP   : as 10ah (polymatroid MAC region per 30 s slot, Prop 16 times, release at t_u, landing), completion >= mean
         bit time (slot start times);
  MILP : same constraints, plus binaries u_{c,s} = "chunk c complete by the end of slot s", cumulative bits of c by
         the end of s >= b_c u_{c,s}, u monotone in s, u = 1 at the landing slot, and z_c >= end(s) (1 - u_{c,s})
         (completion is after every slot that ends before it completes). Same slot discretisation as the LP, so
         MILP - LP isolates the mean-time relaxation.
Achievable on the group alone (other chunks removed): age-priority (v/b) with SIC and with FDMA, continuous time.
Inside the MILP times are relative to the group's first upload and bits are in Mbit (unscaled, HiGHS returned
"optimal" values above a feasible schedule's; 10ak). The bound used is HiGHS's dual bound.
Groups: windows of G consecutive chunks (by upload time) inside the scoring window; 6 windows per question, at g_b =
1e6 and 1e7 on the test-20 questions. Reports per group the achievable penalty over the MILP and over the LP.
  python twc/check_delivery_exact.py > twc/check_delivery_exact.txt
  python twc/check_delivery_exact.py extra NQ NGROUPS > twc/check_delivery_exact_extra.txt"""
import math, os, sys, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from check_delivery_converse import lower_bound_deliveries
from check_delivery_converse2 import sim_trace, penalty_weights, relay_wspt
from check_delivery_converse3 import questions

SL = 30.0; G = 12; NWIN = 6


def setup(sim, Wb, s1, env):
    import delivery as dv
    p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records; w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    home = tuple(p.home); dt = 2.0
    recs_s = sorted(recs, key=lambda r: r.t_launch); K = 1 + max(r.drone for r in recs_s)
    T_end = max(r.t_land for r in recs_s); grid = np.arange(0.0, T_end + dt, dt)
    snr = {}
    for k in range(K):
        wp = sorted(tr["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        d = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs_s:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        snr[k] = np.where(m, dv.snr_b(d, s1, env), 0.0)
    ks = sorted(snr); nk = len(ks); SN = np.array([snr[k][:-1] for k in ks])
    nslot = int(math.ceil(T_end / SL)); sidx = np.minimum((grid[:-1] // SL).astype(int), nslot - 1)
    masks = np.arange(1, 2 ** nk); bitm = ((masks[:, None] >> np.arange(nk)[None, :]) & 1).astype(float)
    capS = np.stack([np.bincount(sidx, weights=row, minlength=nslot) for row in Wb * np.log2(1 + bitm @ SN) * dt])
    lands = {k: np.array(sorted(r.t_land for r in recs_s if r.drone == k)) for k in range(K)}
    vis = dv.visits(tr); v = penalty_weights(vis, w, Tb, T)
    lb1 = lower_bound_deliveries(tr, recs, Wb, s1, env, home)
    return dict(tr=tr, recs=recs, home=home, Tb=Tb, T=T, T_end=T_end, ks=ks, kpos={k: n for n, k in enumerate(ks)},
                bitm=bitm, capS=capS, lands=lands, vis=vis, v=v, lb1=lb1, Wb=Wb, s1=s1, env=env)


def group_bound(D, idx, integer, debug=False):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import coo_matrix
    vis, v, T, Tb = D["vis"], D["v"], D["T"], D["Tb"]
    nvar = 0; cost = []; integ = []; lo = []; hi = []
    R = []; C = []; V = []; bl = []; bu = []
    xk = defaultdict(list); const = 0.0; zmap = []
    # scaling (HiGHS returned a value above a feasible point's on unscaled data): times relative to t_ref, bits in Mbit
    t_ref = min(vis[i][3] for i in idx); BS = 1e6
    def var(c=0.0, i=0, l=0.0, h=np.inf):
        nonlocal nvar
        cost.append(c); integ.append(i); lo.append(l); hi.append(h); nvar += 1; return nvar - 1
    def row(cols, vals, l, h):
        r = len(bl); R.extend([r] * len(cols)); C.extend(cols); V.extend(vals); bl.append(l); bu.append(h)
    for i in idx:
        k, j, ta, tu, bits = vis[i]
        L = D["lands"][k]; li = np.searchsorted(L, tu - 1e-9); tl = float(L[li]) if li < len(L) else D["T_end"]
        b = max(bits, 1.0) / BS; s0 = int(tu // SL); s1i = int(tl // SL)
        # slots s0..s1i: the landing slot is included when the UAV is still airborne in part of it (tl > its start)
        xs = (list(range(s0, s1i + 1)) if tl > s1i * SL else list(range(s0, max(s0, s1i)))) if k in D["kpos"] else []
        xv = [var() for _ in xs]
        for s_, x in zip(xs, xv): xk[(D["kpos"][k], s_)].append(x)
        y = var(); z = var(c=v[i], l=min(D["lb1"][i][1], T) - t_ref); zmap.append((i, z, y, xs, xv, tl))
        const += v[i] * (max(ta, Tb) - t_ref)
        row(xv + [y], [1.0] * (len(xv) + 1), b, b)
        tau = [min(max(s_ * SL, tu), T) - t_ref for s_ in xs]
        row(xv + [y, z], [t / b for t in tau] + [(min(tl, T) - t_ref) / b, -1.0], -np.inf, 0.0)   # z >= mean bit time
        if integer and xs:
            uv = [var(i=1, h=1.0) for _ in xs]
            for n, s_ in enumerate(xs):
                row(xv[:n + 1] + [uv[n]], [1.0] * (n + 1) + [-b], 0.0, np.inf)              # bits by end of s >= b u
                end = min((s_ + 1) * SL, tl, T) - t_ref                                     # landing delivers by tl
                row([z, uv[n]], [1.0, end], end, np.inf)                                    # z >= end (1 - u); z >= 0
                if n: row([uv[n], uv[n - 1]], [1.0, -1.0], 0.0, np.inf)                     # monotone
            row([z, uv[-1]], [1.0, min(tl, T) - t_ref], min(tl, T) - t_ref, np.inf)   # not complete before landing: z >= t_land
    nk = len(D["ks"])
    slots = sorted({s_ for (_, s_) in xk})
    for s_ in slots:
        for mi in range(D["bitm"].shape[0]):
            cols = [x for n in range(nk) if D["bitm"][mi, n] for x in xk.get((n, s_), [])]
            if cols: row(cols, [1.0] * len(cols), -np.inf, D["capS"][mi, s_] / BS)
    A = coo_matrix((V, (R, C)), shape=(len(bl), nvar)).tocsr()
    res = milp(c=np.array(cost), constraints=LinearConstraint(A, bl, bu), integrality=np.array(integ),
               bounds=Bounds(lo, hi), options=dict(time_limit=120, mip_rel_gap=1e-6))
    if res.x is None: return None, res.status
    if debug: return res, zmap
    lb = getattr(res, "mip_dual_bound", None)                     # the valid bound is the dual bound, not the incumbent
    if lb is None or not np.isfinite(lb): lb = res.fun if res.status == 0 else None
    return (res.fun - const, (lb - const) if lb is not None else None), res.status


def group_achievable(D, idx, sic):
    vis = [D["vis"][i] for i in idx]; v = D["v"][idx]
    out = relay_wspt(D["tr"], D["recs"], D["Wb"], D["s1"], D["env"], D["home"], vis, v, sic=sic)
    t = {(j, ta): td for j, td, ta in out}; T, Tb = D["T"], D["Tb"]
    return sum(v[n] * max(0.0, min(t[(vis[n][1], vis[n][2])], T) - max(vis[n][2], Tb)) for n in range(len(idx)))


def main():
    print(__doc__.split("\n")[0])
    rows = []; rng = np.random.default_rng(20261220)
    for part, key, core, bh in questions(gbs=(1e6, 1e7), extra_a=()):
        D = setup(sim_trace(core), *bh)
        vis, v, Tb, T = D["vis"], D["v"], D["Tb"], D["T"]
        keep = sorted((i for i, (k, j, ta, tu, bits) in enumerate(vis) if v[i] > 0 and Tb <= ta < T and tu < T),
                      key=lambda i: vis[i][3])
        if len(keep) < G * NWIN: continue
        starts = sorted(rng.choice(len(keep) - G, size=NWIN, replace=False))
        for st in starts:
            idx = np.array(keep[st:st + G]); t0 = time.time()
            (lp, _), _ = group_bound(D, idx, False)
            (mi, mi_lb), status = group_bound(D, idx, True)
            ws = group_achievable(D, idx, True); wf = group_achievable(D, idx, False)
            best = min(ws, wf); bound = mi_lb if mi_lb is not None else lp
            rows.append((key[7], key[0], lp, mi, bound, ws, wf, status))
            print(f"  {part} {key[0]:14s} gb {key[7]:.0e} group@{st}: penalty LP {lp:.4g}, MILP {mi:.4g} (bound {bound:.4g}, "
                  f"status {status}), WSPT-SIC {ws:.4g}, WSPT-FDMA {wf:.4g}; best achievable / MILP bound {best/bound:.3f}, "
                  f"MILP bound / LP {bound/lp:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print("\nsummary (ratios of group penalties; median, 90th pct, max)")
    for gb in (1e6, 1e7):
        r = [x for x in rows if x[0] == gb]
        if not r: continue
        a = np.array([min(x[5], x[6]) / x[4] for x in r]); b = np.array([x[4] / x[2] for x in r])
        opt = np.mean([x[7] == 0 for x in r])
        print(f"   validity: groups with an achievable schedule below the MILP bound: {int((a < 1 - 1e-6).sum())}, below the LP: "
              f"{int((np.array([min(x[5], x[6]) / x[2] for x in r]) < 1 - 1e-6).sum())}")
        print(f"   g_b {gb:.0e}: {len(r)} groups ({100*opt:.0f}% MILPs solved to optimality); best achievable / MILP bound "
              f"{np.median(a):.3f} / {np.quantile(a,.9):.3f} / {a.max():.3f}; MILP bound / LP {np.median(b):.3f} / "
              f"{np.quantile(b,.9):.3f} / {b.max():.3f}")




def extra(nq=4, ngroups=24):
    """(a) slot sensitivity: the MILP's slot-start relaxation lets a chunk complete at the start of its completion slot;
    re-solve 24 groups at g_b = 1e7 with 10 s slots. (b) whole-question bound: partition ALL kept chunks into consecutive
    groups of G (by upload time) and sum the group MILPs (valid: every scheme's schedule restricted to a group is
    feasible for it); compare with the polymatroid LP over the whole question (check_delivery_converse3_rows.csv)."""
    global SL
    import csv
    rows3 = {r["key"]: r for r in csv.DictReader(open(os.path.join(HERE, "check_delivery_converse3_rows.csv")))}
    rng = np.random.default_rng(7); nslot_groups = 0; n = 0
    print("\n(a) slot sensitivity at g_b = 1e7 (same groups, 30 s vs 10 s slots)")
    rat = []
    for part, key, core, bh in questions(gbs=(1e7,), extra_a=()):
        if nslot_groups >= ngroups: break
        sim = sim_trace(core)
        SL = 30.0; D30 = setup(sim, *bh); SL = 10.0; D10 = setup(sim, *bh); SL = 30.0
        vis, v = D30["vis"], D30["v"]
        keep = sorted((i for i, (k, j, ta, tu, bits) in enumerate(vis) if v[i] > 0 and D30["Tb"] <= ta < D30["T"] and tu < D30["T"]),
                      key=lambda i: vis[i][3])
        for st in sorted(rng.choice(len(keep) - G, size=min(4, ngroups - nslot_groups), replace=False)):
            idx = np.array(keep[st:st + G])
            (m30, b30), _ = group_bound(D30, idx, True)
            SL = 10.0; (m10, b10), s10 = group_bound(D10, idx, True); SL = 30.0
            best = min(group_achievable(D30, idx, True), group_achievable(D30, idx, False))
            rat.append((b10 / b30, best / b30, best / b10, s10)); nslot_groups += 1
            print(f"  {key[0]:14s} group@{st}: MILP bound 30 s {b30:.4g}, 10 s {b10:.4g} (x{b10/b30:.3f}, status {s10}); "
                  f"best achievable / bound: {best/b30:.3f} (30 s), {best/b10:.3f} (10 s)", flush=True)
    r = np.array([x[:3] for x in rat])
    print(f"  median: 10 s bound / 30 s bound {np.median(r[:,0]):.3f}; achievable / bound {np.median(r[:,1]):.3f} (30 s) -> "
          f"{np.median(r[:,2]):.3f} (10 s); 90th pct {np.quantile(r[:,1],.9):.3f} -> {np.quantile(r[:,2],.9):.3f}")
    if nq == 0: return
    print(f"\n(b) whole-question bound by a partition into groups of {G} (sum of group MILPs) vs the polymatroid LP, g_b = 1e7")
    for part, key, core, bh in questions(gbs=(1e7,), extra_a=()):
        if n >= nq: break
        kstr = part + "|" + "|".join(map(str, key))
        if kstr not in rows3: continue
        t0 = time.time(); D = setup(sim_trace(core), *bh); vis, v = D["vis"], D["v"]
        keep = sorted((i for i, (k, j, ta, tu, bits) in enumerate(vis) if v[i] > 0 and D["Tb"] <= ta < D["T"] and tu < D["T"]),
                      key=lambda i: vis[i][3])
        tot = 0.0; ok = True
        for st in range(0, len(keep), G):
            (mi, bnd), status = group_bound(D, np.array(keep[st:st + G]), True)
            if bnd is None: ok = False; break
            tot += bnd
        r3 = rows3[kstr]; Jc = float(r3["Jc"]); pen_poly = float(r3["pen_poly"]); Jeq = float(r3["Jeq"])
        best = min(Jeq, float(r3["Jw"]), float(r3["Jlp"]))
        print(f"  {part} {key[0]:14s}: {len(keep)} chunks; penalty bound: polymatroid LP {pen_poly:.4g}, partition MILP "
              f"{tot:.4g}{'' if ok else ' (incomplete)'}; best achievable above J_c + max(bounds): "
              f"{best/(Jc+max(pen_poly, tot))-1:+.4f} (LP alone {best/(Jc+pen_poly)-1:+.4f}) ({time.time()-t0:.0f}s)", flush=True)
        n += 1


if __name__ == "__main__":
    extra(nq=int(sys.argv[2]), ngroups=int(sys.argv[3])) if sys.argv[1:2] == ["extra"] else main()

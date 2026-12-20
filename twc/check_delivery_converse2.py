"""Post hoc (20 Dec 2026): a contention-aware converse for the delivery layer (DELIVERY_THEORY 10ag).
Proposition 16 bounds each chunk by its UAV's single-user rate alone and ignores that the UAVs share one receiver. Here,
for given trajectories and uploads, the GS-side age penalty of ANY delivery scheme that delivers each sensor's samples
in order is bounded below by an LP:
  penalty = sum_c v_c (C_c - t_a,c)  (in-order delivery; v_c = w_j (t_a,c - t_a,prev) / (T - T_b), window-clipped)
  minimise sum_c v_c (z_c - t_a,c)  over x_{c,s} >= 0 (bits of chunk c sent in slot s), y_c >= 0 (bits left for landing)
  s.t. sum_s x_{c,s} + y_c = b_c;  sum_{c of UAV k} x_{c,s} <= single-user capacity of k in s;
       sum_c x_{c,s} <= sum capacity of the MAC in s, W_b log2(1 + sum of the SNRs of all airborne UAVs) integrated;
       z_c >= (sum_s x_{c,s} tau_s + y_c tau_land) / b_c  (mean bit time <= completion), z_c >= t_alone,c (Prop 16),
  with tau_s = max(slot start, t_u,c), all times capped at T. Every term is a relaxation, so LP value <= true minimum.
Checks: (1) the linear penalty reproduces the exact GS-side age of the equal-share relay (in-order assumption);
(2) LB2 >= LB1 (Prop 16). Reports equal share against LB2 on test-20 questions at g_b = 1e6-1e7 (where LB1 is loose)
and a few others. Slots of 30 s.
  python twc/check_delivery_converse2.py > twc/check_delivery_converse2.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
from check_delivery_converse import lower_bound_deliveries

SLOT = 30.0


def sim_trace(job_core):
    import run_grid
    world, pl, lay, M, E, K, seed, Wa, ga = job_core
    box = {}

    def hook(sim):
        import channel_params as cp
        sim.p.R = cp.c1_model(None, Wa, ga, sim.p, sim.field, K)
        sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
    run_grid._SIM_HOOK = hook
    run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, t19.side(lay), 43200.0, 1200))
    return box["sim"]


def penalty_weights(vis, w, Tb, T):
    """v_c per chunk index (in-order delivery): w_j * (t_a,c - t_a,prev) / (T - Tb); sensors start with g = 0."""
    byj = defaultdict(list)
    for i, (k, j, ta, tu, bits) in enumerate(vis): byj[j].append((ta, i))
    v = np.zeros(len(vis))
    for j, lst in byj.items():
        lst.sort(); prev = 0.0
        for ta, i in lst:
            v[i] = w[j] * (ta - prev) / (T - Tb); prev = ta
    return v


def linear_penalty(deliv_times, vis, v, Tb, T):
    """sum_c v_c |[t_a,c, D_c] cap [Tb, T]|  (equals J - J_c for in-order deliveries)"""
    tot = 0.0
    for i, (k, j, ta, tu, bits) in enumerate(vis):
        a, b = max(ta, Tb), min(deliv_times[i], T)
        if b > a: tot += v[i] * (b - a)
    return tot


def relay_wspt(tr, recs, Wb, s1, env, home, vis, v, dt=2.0, sic=True, landing_aware=False):
    """age-aware achievable scheme suggested by the LP (weighted shortest processing time): each UAV sends its queued
    chunk with the largest v_c / b_c first; with sic=True all queued UAVs transmit on the whole band and the GS decodes
    them in increasing order of their head chunk's v/b, so the most valuable head is decoded last without interference;
    with sic=False the band is shared equally (FDMA) as in the paper."""
    import delivery as dv
    recs_s = sorted(recs, key=lambda r: r.t_launch); K = 1 + max(r.drone for r in recs_s)
    T_end = max(r.t_land for r in recs_s); grid = np.arange(0.0, T_end + dt, dt)
    pos = {}; air = {}
    for k in range(K):
        wp = sorted(tr["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        pos[k] = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs_s:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    lands = {k: sorted(r.t_land for r in recs_s if r.drone == k) for k in range(K)}
    order = sorted(range(len(vis)), key=lambda i: vis[i][3]); q = {k: [] for k in range(K)}
    out = []; vi = 0; li = {k: 0 for k in range(K)}
    for it, t in enumerate(grid[:-1]):
        while vi < len(order) and vis[order[vi]][3] <= t:
            i = order[vi]; k, j, ta, tu, bits = vis[i]; b = max(bits, 1.0)
            q[k].append([b, j, ta, v[i] / b]); vi += 1
        for k in range(K):
            while li[k] < len(lands[k]) and lands[k][li[k]] <= t:
                tl = lands[k][li[k]]
                for c in q[k]: out.append((c[1], tl, c[2]))
                q[k] = []; li[k] += 1
        act = [k for k in range(K) if q[k] and k in air and air[k][it]]
        if not act: continue
        if landing_aware:
            for k in act:
                tl = lands[k][li[k]] if li[k] < len(lands[k]) else T_end
                q[k].sort(key=lambda c: -c[3] * max(tl - t, 0.0))     # value of sending now instead of at landing, per bit
        else:
            for k in act: q[k].sort(key=lambda c: -c[3])
        snr = {k: float(dv.snr_b(pos[k][it], s1, env)) for k in act}
        if sic:
            dec = sorted(act, key=lambda k: q[k][0][3])          # lowest priority decoded first, highest last
            rate = {k: Wb * math.log2(1.0 + snr[k] / (1.0 + sum(snr[k2] for k2 in dec[n + 1:]))) for n, k in enumerate(dec)}
        else:
            n = len(act); rate = {k: (Wb / n) * math.log2(1.0 + n * snr[k]) for k in act}
        for k in act:
            r = rate[k]
            if r <= 0: continue
            cap = r * dt; tcur = t
            while q[k] and cap > 0:
                c = q[k][0]
                if c[0] <= cap:
                    tcur += c[0] / r; cap -= c[0]; out.append((c[1], tcur, c[2])); q[k].pop(0)
                else:
                    c[0] -= cap; cap = 0.0
    for k in range(K):
        for c in q[k]: out.append((c[1], T_end, c[2]))
    return out


def lp_bound(sim, Wb, s1, env, slot=None, tangents=False):
    import delivery as dv
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records; w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    home = tuple(p.home); dt = 2.0
    recs_s = sorted(recs, key=lambda r: r.t_launch); K = 1 + max(r.drone for r in recs_s)
    T_end = max(r.t_land for r in recs_s); grid = np.arange(0.0, T_end + dt, dt)
    snr = {}; air = {}
    for k in range(K):
        wp = sorted(tr["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        d = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs_s:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m; snr[k] = np.where(m, dv.snr_b(d, s1, env), 0.0)
    SL = slot or SLOT
    nslot = int(math.ceil(T_end / SL)); sidx = np.minimum((grid // SL).astype(int), nslot - 1)
    Rmax = {k: Wb * np.log2(1 + snr[k]) for k in snr}                          # single-user rate on the 2 s grid
    capk = {k: np.bincount(sidx[:-1], weights=Wb * np.log2(1 + snr[k][:-1]) * dt, minlength=nslot) for k in snr}
    tot = sum(snr[k] for k in snr)
    caps = np.bincount(sidx[:-1], weights=Wb * np.log2(1 + tot[:-1]) * dt, minlength=nslot)
    lands = {k: np.array(sorted(r.t_land for r in recs_s if r.drone == k)) for k in range(K)}
    vis = dv.visits(tr); v = penalty_weights(vis, w, Tb, T)
    lb1_list = lower_bound_deliveries(tr, recs, Wb, s1, env, home)          # same order as vis
    # check (1): linear penalty of the equal-share relay vs exact age
    eq = dv.relay(tr, recs, Wb, s1, env, home=home)
    Jc = dv.age_J(dv.collect(tr), F.M, w, Tb, T); Jeq = dv.age_J(eq, F.M, w, Tb, T)
    # equal-share delivery time per chunk: match by (sensor, t_gen)
    eqmap = {(j, ta): td for j, td, ta in eq}
    D_eq = [eqmap.get((j, ta), T_end) for (k, j, ta, tu, bits) in vis]
    lin_eq = linear_penalty(D_eq, vis, v, Tb, T)
    # LP over chunks that matter (window, positive weight)
    rows_e = []; cols = []; vals = []; cost = []; ub_rows = defaultdict(list); nvar = 0; zs = []
    A_ub_r = []; A_ub_c = []; A_ub_v = []; b_ub = []
    A_eq_r = []; A_eq_c = []; A_eq_v = []; b_eq = []
    slot_tot = defaultdict(list); slot_k = defaultdict(list)
    keep = []
    for i, (k, j, ta, tu, bits) in enumerate(vis):
        if v[i] <= 0 or ta < Tb or ta >= T or tu >= T: continue       # dropping chunks keeps a lower bound
        L = lands.get(k); li = np.searchsorted(L, tu - 1e-9); tl = float(L[li]) if li < len(L) else T_end
        b = max(bits, 1.0) / 1e6; s0 = int(tu // SL); s1i = int(tl // SL)                # Mbit (scaling, 20 Dec)
        xs = list(range(s0, s1i + 1)) if tl > s1i * SL else list(range(s0, max(s0, s1i)))   # landing slot (fix 20 Dec)
        start = nvar
        for s in xs:
            cost.append(0.0); slot_tot[s].append(nvar); slot_k[(k, s)].append(nvar); nvar += 1
        yv = nvar; cost.append(0.0); nvar += 1
        z = nvar; cost.append(v[i]); nvar += 1
        # equality: sum x + y = b
        r = len(b_eq); A_eq_r += [r] * (len(xs) + 1); A_eq_c += list(range(start, start + len(xs))) + [yv]
        A_eq_v += [1.0] * (len(xs) + 1); b_eq.append(b)
        # z >= mean time: sum x tau / b + y tl / b - z <= 0
        r = len(b_ub); A_ub_r += [r] * (len(xs) + 2)
        A_ub_c += list(range(start, start + len(xs))) + [yv, z]
        A_ub_v += [(min(max(s * SL, tu), T) - Tb) / b for s in xs] + [(min(tl, T) - Tb) / b, -1.0]; b_ub.append(0.0)
        if tangents and xs and k in Rmax:
            # completion >= mean + x^2 / (2 R b) (bits through the backhaul at rate <= R, landing bits instantaneous);
            # x^2 >= 2 x0 x - x0^2, so z >= mean + (2 x0 x - x0^2) / (2 R b) for x0 = b/2 and b
            g0 = int(tu // dt); g1 = max(g0 + 1, int(tl // dt)); R = float(Rmax[k][g0:g1].max()) / 1e6 if g1 > g0 else 0.0
            if R > 0:
                for x0 in (0.5 * b, b):
                    r = len(b_ub); A_ub_r += [r] * (len(xs) + 2)
                    A_ub_c += list(range(start, start + len(xs))) + [yv, z]
                    coef = 2 * x0 / (2 * R * b)
                    A_ub_v += [(min(max(s * SL, tu), T) - Tb) / b + coef for s in xs] + [(min(tl, T) - Tb) / b, -1.0]
                    b_ub.append(x0 * x0 / (2 * R * b))
        keep.append((i, z, min(lb1_list[i][1], T), ta))
    for s, idx in slot_tot.items():
        r = len(b_ub); A_ub_r += [r] * len(idx); A_ub_c += idx; A_ub_v += [1.0] * len(idx); b_ub.append(caps[s] / 1e6)
    for (k, s), idx in slot_k.items():
        r = len(b_ub); A_ub_r += [r] * len(idx); A_ub_c += idx; A_ub_v += [1.0] * len(idx); b_ub.append(capk[k][s] / 1e6)
    bounds = [(0, None)] * nvar
    for i, z, lb1, ta in keep: bounds[z] = (lb1 - Tb, None)                     # z_c >= t_alone (Prop 16)
    A_ub = coo_matrix((A_ub_v, (A_ub_r, A_ub_c)), shape=(len(b_ub), nvar)).tocsr()
    A_eq = coo_matrix((A_eq_v, (A_eq_r, A_eq_c)), shape=(len(b_eq), nvar)).tocsr()
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.status != 0: return None
    const = sum(v[i] * (max(ta, Tb) - Tb) for i, z, lb1, ta in keep)
    pen_lp = res.fun - const
    # Prop 16 penalty in the same linear form, and the exact LB1 age
    pen_lb1 = linear_penalty([d for (_, d, _) in lb1_list], vis, v, Tb, T)
    Jlb1 = dv.age_J(lb1_list, F.M, w, Tb, T)
    Jw = dv.age_J(relay_wspt(tr, recs, Wb, s1, env, home, vis, v, sic=True), F.M, w, Tb, T)
    Jwf = dv.age_J(relay_wspt(tr, recs, Wb, s1, env, home, vis, v, sic=False), F.M, w, Tb, T)
    return dict(Jc=Jc, Jeq=Jeq, lin_eq=lin_eq, pen_lp=pen_lp, pen_lb1=pen_lb1, Jlb1=Jlb1, nchunks=len(keep), nvar=nvar,
                Jw=Jw, Jwf=Jwf)


def main():
    import csv
    print(__doc__.split("\n")[0])
    rows = list(csv.DictReader(open(os.path.join(HERE, "check_delivery_converse_rows.csv"))))
    out = []
    for part, seed in (("a", 252), ("b", 253)):
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]
        simr, _ = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv"))
        groups = t19.access_groups(P)
        for key in sorted(simr["N"]):
            pl, lay, M, E, s, ga, Wt, gb, env = key
            if gb not in (1e6, 1e7) and not (part == "a" and gb in (1e4, 1e10)): continue
            J = simr["N"][key]; b, K = min(sorted(J), key=lambda x: (J[x], x)); Wa = b * Wt
            bh = [x for x in groups[(Wa, ga)] if abs(x[0] - (1 - b) * Wt) < 1 and x[2] == env
                  and abs(10 ** round(math.log10(10 ** (x[1] / 10) * x[0])) - gb) < 1]
            if len(bh) != 1: continue
            sim = sim_trace(("N", pl, lay, M, E, K, s, Wa, ga))
            r = lp_bound(sim, *bh[0])
            if r is None: print("LP failed", key); continue
            r.update(part=part, planner=pl, gb=gb, Wt=Wt, ga=ga); out.append(r)
            print(f"  {part} {pl:14s} gb {gb:.0e} Wt {Wt:.0e} ga {ga:.0e}: J_eq/J_c-1 {r['Jeq']/r['Jc']-1:+.3f}; linear "
                  f"penalty / exact {r['lin_eq']/max(r['Jeq']-r['Jc'],1e-12):.3f}; LB1 penalty {r['pen_lb1']/r['Jc']:.4f}, "
                  f"LP penalty {r['pen_lp']/r['Jc']:.4f} (x J_c); equal share above J_c + LP: "
                  f"{(r['Jeq'])/(r['Jc']+r['pen_lp'])-1:+.4f} ({r['nchunks']} chunks, {r['nvar']} vars)", flush=True)
    print("\nsummary by g_b: equal share above the LP converse (median, max) vs above Prop 16's bound (median, max)")
    for gb in sorted({r["gb"] for r in out}):
        rr = [r for r in out if r["gb"] == gb]
        g2 = np.array([r["Jeq"] / (r["Jc"] + r["pen_lp"]) - 1 for r in rr]); g1 = np.array([r["Jeq"] / r["Jlb1"] - 1 for r in rr])
        print(f"   g_b {gb:.0e}: {len(rr)} questions; LP converse {np.median(g2)*100:.2f}% / {g2.max()*100:.2f}%; Prop 16 "
              f"{np.median(g1)*100:.2f}% / {g1.max()*100:.2f}%")
        gw = np.array([r["Jw"] / r["Jeq"] - 1 for r in rr]); gwf = np.array([r["Jwf"] / r["Jeq"] - 1 for r in rr])
        bw = np.array([min(r["Jw"], r["Jwf"], r["Jeq"]) / (r["Jc"] + r["pen_lp"]) - 1 for r in rr])
        print(f"      age-priority (v/b) scheduling vs equal share: with SIC {np.median(gw)*100:+.2f}% median (best {gw.min()*100:+.2f}%), "
              f"FDMA {np.median(gwf)*100:+.2f}% (best {gwf.min()*100:+.2f}%); best achievable above the LP converse: median "
              f"{np.median(bw)*100:.2f}%, max {bw.max()*100:.2f}%")
    lin = np.array([r["lin_eq"] / max(r["Jeq"] - r["Jc"], 1e-12) for r in out])
    print(f"check (1): linear penalty / exact penalty of the equal-share relay: median {np.median(lin):.4f}, range {lin.min():.4f}-{lin.max():.4f}")


if __name__ == "__main__":
    main()

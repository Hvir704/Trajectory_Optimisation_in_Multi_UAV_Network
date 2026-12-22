"""Post hoc (20 Dec 2026): a converse for the delivery layer (DELIVERY_THEORY 10af).
Given the collection trace (flights and uploads fixed), no backhaul scheme - any multiple access (FDMA, TDMA, NOMA with
successive cancellation), any scheduling or order, any power allocation up to each UAV's full power - can deliver a
chunk earlier than (i) the time it would take that UAV ALONE, with the whole backhaul band W_b at its single-user rate
W_b log2(1 + SNR_b(d_k(t))), to send that chunk starting when its upload ends, or (ii) its UAV's next landing.
Because the GS-side age is nonincreasing in every delivery time, delivering every chunk at that earliest time gives a
lower bound LB on the GS-side age of ANY delivery scheme for these trajectories.
For each design question of test 20 (seeds 252/253, nominal channel, SEEN data) at its grid optimum under the paper's
equal-share delivery, this script re-simulates the collection trace (deterministic; must reproduce the stored ages) and
reports  equal-share J, LB, collection age J_c, two achievable alternatives (relay_variant), and the share of the delivery penalty J - J_c that any scheme could
at most remove, (J - LB)/(J - J_c).
  python twc/check_delivery_converse.py > twc/check_delivery_converse.txt"""
import math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19


def lower_bound_deliveries(trace, records, Wb, snr_1km_db, env, home, dt=2.0, causal=False):
    """causal=False: store and forward (sending starts when the upload ends, t_u). causal=True: any causal scheme (bits may
    leave from the start of their upload, t_a; the chunk is complete at the GS no earlier than t_u) (10ao, 22 Dec)."""
    import delivery as dv
    recs = sorted(records, key=lambda r: r.t_launch); K = 1 + max(r.drone for r in recs)
    T_end = max(r.t_land for r in recs); grid = np.arange(0.0, T_end + dt, dt)
    cum = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        d = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        air = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: air[(grid >= r.t_launch) & (grid < r.t_land)] = True
        rate = np.where(air, Wb * np.log2(1.0 + dv.snr_b(d, snr_1km_db, env)), 0.0)
        cum[k] = np.concatenate([[0.0], np.cumsum(rate[:-1] * dt)])       # bits sendable alone by grid time
    lands = {k: np.array(sorted(r.t_land for r in recs if r.drone == k)) for k in range(K)}
    out = []
    for k, j, ta, tu, bits in dv.visits(trace):
        L = lands.get(k); i = np.searchsorted(L, tu - 1e-9); tl = float(L[i]) if i < len(L) else T_end
        c = cum.get(k)
        if c is None: out.append((j, tl, ta)); continue
        c0 = np.interp(ta if causal else tu, grid, c); need = c0 + max(bits, 1.0)
        # earliest time the cumulative single-user capacity reaches the chunk (linear within a step, no rounding up)
        t_alone = float(np.interp(need, c, grid)) if need <= c[-1] else math.inf
        if causal: t_alone = max(t_alone, tu)
        out.append((j, min(tl, t_alone, T_end), ta))
    return out


def relay_variant(trace, records, Wb, snr_1km_db, env, home, mode, dt=2.0):
    """achievable alternatives to the paper's equal-share FIFO relay (same trace, same 2 s step):
       eq_lifo  equal-share FDMA as in delivery.relay, but each UAV sends its NEWEST chunk first;
       sic_age  NOMA with successive interference cancellation at the GS: all queued UAVs send on the whole band; the GS
                decodes them in order of increasing head-of-line age, so the UAV with the oldest data is decoded last,
                without interference (a vertex of the MAC capacity region, sum rate W_b log2(1 + sum SNR))."""
    import delivery as dv
    recs = sorted(records, key=lambda r: r.t_launch); K = 1 + max(r.drone for r in recs)
    T_end = max(r.t_land for r in recs); grid = np.arange(0.0, T_end + dt, dt)
    pos = {}; air = {}
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        pos[k] = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        m = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: m[(grid >= r.t_launch) & (grid < r.t_land)] = True
        air[k] = m
    lands = {k: sorted(r.t_land for r in recs if r.drone == k) for k in range(K)}
    vis = sorted(dv.visits(trace), key=lambda v: v[3]); q = {k: [] for k in range(K)}
    out = []; vi = 0; li = {k: 0 for k in range(K)}
    for it, t in enumerate(grid[:-1]):
        while vi < len(vis) and vis[vi][3] <= t:
            k, j, ta, tu, bits = vis[vi]; q[k].append([max(bits, 1.0), j, ta]); vi += 1
        for k in range(K):
            while li[k] < len(lands[k]) and lands[k][li[k]] <= t:
                tl = lands[k][li[k]]
                for c in q[k]: out.append((c[1], tl, c[2]))
                q[k] = []; li[k] += 1
        act = [k for k in range(K) if q[k] and k in air and air[k][it]]
        if not act: continue
        snr = {k: float(dv.snr_b(pos[k][it], snr_1km_db, env)) for k in act}
        if mode == "eq_lifo":
            n = len(act); rate = {k: (Wb / n) * math.log2(1.0 + n * snr[k]) for k in act}
        else:
            order = sorted(act, key=lambda k: -(t - min(c[2] for c in q[k])))   # oldest head-of-line decoded last
            order = order[::-1]                                                 # decode youngest first
            rate = {}
            for i, k in enumerate(order):
                interf = sum(snr[k2] for k2 in order[i + 1:])
                rate[k] = Wb * math.log2(1.0 + snr[k] / (1.0 + interf))
        for k in act:
            r = rate[k]
            if r <= 0: continue
            cap = r * dt; tcur = t
            while q[k] and cap > 0:
                idx = -1 if mode == "eq_lifo" else 0
                c = q[k][idx]
                if c[0] <= cap:
                    tcur += c[0] / r; cap -= c[0]; out.append((c[1], tcur, c[2])); q[k].pop(idx)
                else:
                    c[0] -= cap; cap = 0.0
    for k in range(K):
        for c in q[k]: out.append((c[1], T_end, c[2]))
    return out


def run(job_core, bhs_wanted):
    """re-run one test-20 collection job and return (stored-style relay J, LB, J_c) per wanted backhaul option."""
    import run_grid, delivery as dv
    world, pl, lay, M, E, K, seed, Wa, ga = job_core
    box = {}

    def hook(sim):
        import channel_params as cp
        sim.p.R = cp.c1_model(None, Wa, ga, sim.p, sim.field, K)
        sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
    run_grid._SIM_HOOK = hook
    run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, t19.side(lay), 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    Jc = dv.age_J(dv.collect(tr), F.M, w, Tb, T); res = {}
    for wb, s1, env in bhs_wanted:
        Jr = dv.age_J(dv.relay(tr, recs, wb, s1, env, home=tuple(p.home)), F.M, w, Tb, T)
        Jl = dv.age_J(lower_bound_deliveries(tr, recs, wb, s1, env, tuple(p.home)), F.M, w, Tb, T)
        Ja = dv.age_J(relay_variant(tr, recs, wb, s1, env, tuple(p.home), "eq_lifo"), F.M, w, Tb, T)
        Js = dv.age_J(relay_variant(tr, recs, wb, s1, env, tuple(p.home), "sic_age"), F.M, w, Tb, T)
        res[(wb, s1, env)] = (Jr, Jl, Jc, Ja, Js)
    return res


def main():
    print(__doc__.split("\n")[0])
    rows = []
    for part, seed in (("a", 252), ("b", 253)):
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]
        sim, col = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv"))
        groups = t19.access_groups(P)
        want = defaultdict(dict)
        for key in sorted(sim["N"]):
            pl, lay, M, E, s, ga, Wt, gb, env = key
            J = sim["N"][key]; b, K = min(sorted(J), key=lambda x: (J[x], x))
            Wa = b * Wt; bh = [x for x in groups[(Wa, ga)] if abs(x[0] - (1 - b) * Wt) < 1 and x[2] == env
                               and abs(10 ** round(math.log10(10 ** (x[1] / 10) * x[0])) - gb) < 1]
            if len(bh) != 1: continue
            want[("N", pl, lay, M, E, K, s, Wa, ga)][bh[0]] = (key, J[(b, K)])
        for jc, d in sorted(want.items()):
            res = run(jc, list(d))
            for bh, (key, Jstored) in d.items():
                Jr, Jl, Jc, Ja, Js = res[bh]
                rows.append(dict(part=part, planner=jc[1], key=key, Jstored=Jstored, Jr=Jr, LB=Jl, Jc=Jc, Ja=Ja, Js=Js))
    a = rows
    import csv
    with open(os.path.join(HERE, "check_delivery_converse_rows.csv"), "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["part", "planner", "layout", "M", "Emax", "ga", "Wt", "gb", "env", "J_equal", "LB", "J_c", "J_newest_first", "J_sic"])
        for r in a: wr.writerow([r["part"], r["planner"]] + list(r["key"][1:3]) + [r["key"][3], r["key"][5], r["key"][6], r["key"][7], r["key"][8], r["Jr"], r["LB"], r["Jc"], r["Ja"], r["Js"]])
    print("by backhaul budget g_b (both parts, both planners): equal share above the converse, median / max")
    for gb in sorted({r["key"][7] for r in a}):
        g = np.array([r["Jr"] / r["LB"] - 1 for r in a if r["key"][7] == gb])
        print(f"   g_b = {gb:.0e}: {len(g):3d} questions, {np.median(g)*100:.2f}% / {g.max()*100:.2f}%")
    print(f"{len(a)} design questions (test 20, nominal channel, at the equal-share grid optimum)")
    print(f"reproduction: max |J_resim / J_stored - 1| = {max(abs(r['Jr']/r['Jstored']-1) for r in a):.2e}")
    for part in ("a", "b"):
        for pl in ("cyc", "cluster_patrol"):
            rr = [r for r in a if r["part"] == part and r["planner"] == pl]
            if not rr: continue
            gap = np.array([r["Jr"] / r["LB"] - 1 for r in rr]); pen = np.array([(r["Jr"] - r["Jc"]) / r["Jc"] for r in rr])
            share = np.array([(r["Jr"] - r["LB"]) / max(r["Jr"] - r["Jc"], 1e-12) for r in rr])
            print(f"  part {part} {pl:15s} {len(rr):3d}: delivery penalty (J - J_c)/J_c median {np.median(pen)*100:.1f}% "
                  f"(max {pen.max()*100:.1f}%); equal share above the converse J/LB - 1 median {np.median(gap)*100:.2f}%, "
                  f"90th pct {np.percentile(gap,90)*100:.2f}%, max {gap.max()*100:.2f}%; share of the penalty any scheme could "
                  f"remove at most: median {np.median(share):.2f}, max {share.max():.2f}")
            ga_ = np.array([r["Ja"] / r["Jr"] - 1 for r in rr]); gs_ = np.array([r["Js"] / r["Jr"] - 1 for r in rr])
            best = np.array([min(r["Ja"], r["Js"], r["Jr"]) / r["LB"] - 1 for r in rr])
            print(f"      achievable alternatives vs equal share: newest-first {np.median(ga_)*100:+.2f}% median "
                  f"(min {ga_.min()*100:+.2f}%), SIC by data age {np.median(gs_)*100:+.2f}% median (min {gs_.min()*100:+.2f}%); "
                  f"best of the three above the converse: median {np.median(best)*100:.2f}%, max {best.max()*100:.2f}%")


if __name__ == "__main__":
    main()

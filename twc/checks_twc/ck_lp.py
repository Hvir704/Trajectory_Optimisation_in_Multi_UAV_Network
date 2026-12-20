"""Check round TWC: an independent LP converse for the delivery layer on a few test-20 questions.
Trace regeneration and question selection reuse the project's simulator entry (check_delivery_converse2.sim_trace,
check_delivery_converse3.questions); everything else is written here from the paper's description:
  - single-user and subset capacities of the 2 s step channel (delivery.snr_b, the simulator's channel function),
  - in-order penalty weights v_c = w_j (t_a,c - t_a,c^-) / (T - T_b),
  - Prop. 16 times (store-and-forward: release at the upload end),
  - LP: bits x[c,s] in slots of length SL, y_c at landing; every subset S of UAVs (full enumeration, no cutting planes);
    completion proxy z_c >= mean bit time (slot start, clipped at T) and >= Prop. 16 time; objective sum v_c (z_c - t_a,c).
Also: (i) the same LP with 10 s slots; (ii) a CUT-THROUGH relaxation in which a chunk's bits may leave the UAV while its
upload is still in progress (bits arrive uniformly over [t_a, t_u]; completion >= t_u), to measure how much the
store-and-forward assumption of Prop. 16 and of the LP carries; (iii) equal-share J and the exactness of the linear
penalty for it.
  python twc/checks_twc/ck_lp.py NQ > twc/checks_twc/ck_lp.txt"""
import math, os, sys, time, itertools
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)


def channel(sim, Wb, s1, env, dt=2.0):
    import delivery as dv
    tr, recs = sim.trace, sim.records; home = tuple(sim.p.home)
    K = 1 + max(r.drone for r in recs); T_end = max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); snr = np.zeros((K, len(grid)))
    for k in range(K):
        wp = sorted(tr["wp"].get(k, []))
        if not wp: continue
        t = np.array([a for a, _, _ in wp]); x = np.array([b for _, b, _ in wp]); y = np.array([c for _, _, c in wp])
        d = np.hypot(np.interp(grid, t, x) - home[0], np.interp(grid, t, y) - home[1])
        air = np.zeros(len(grid), bool)
        for r in recs:
            if r.drone == k: air |= (grid >= r.t_launch) & (grid < r.t_land)
        snr[k] = np.where(air, dv.snr_b(d, s1, env), 0.0)
    lands = {k: np.array(sorted(r.t_land for r in recs if r.drone == k)) for k in range(K)}
    return grid, snr, lands, T_end


def chunks(sim):
    import delivery as dv
    vis = [v for v in sim.trace["visit"] if v[3] is not None]
    w = sim.field.wi_base; Tb, T = sim.p.T_burnin, sim.p.T_horizon
    prev = {}; out = []
    for k, j, ta, tu, bits in sorted(vis, key=lambda v: v[2]):
        v = w[j] * (ta - prev.get(j, 0.0)) / (T - Tb); prev[j] = ta
        out.append(dict(k=k, j=j, ta=ta, tu=tu, b=max(bits, 1.0), v=v))
    return out, Tb, T


def prop16(ch, grid, snr, lands, T_end, Wb, dt=2.0, cut_through=False):
    cum = np.concatenate([np.zeros((snr.shape[0], 1)), np.cumsum(Wb * np.log2(1 + snr[:, :-1]) * dt, axis=1)], axis=1)
    out = []
    for c in ch:
        L = lands[c["k"]]; i = np.searchsorted(L, c["tu"] - 1e-9); tl = float(L[i]) if i < len(L) else T_end
        if not cut_through:
            c0 = np.interp(c["tu"], grid, cum[c["k"]]); need = c0 + c["b"]
            t = float(np.interp(need, cum[c["k"]], grid)) if need <= cum[c["k"]][-1] else math.inf
        else:
            # bits arrive uniformly over [ta, tu]; a single-user fluid server: completion = max(tu, earliest t with
            # min over u in [ta, t] of (A(u) + S(t) - S(u)) >= b); evaluated on the 2 s grid (lower bound: grid points)
            # departures D(t) = min_u [A(u) + S(t) - S(u)]; for t >= tu this is >= b iff S(t) >= max_u [S(u) + b - A(u)]
            ta, tu, b = c["ta"], c["tu"], c["b"]; ck = cum[c["k"]]
            us = np.linspace(ta, tu, 201); Au = b * (us - ta) / max(tu - ta, 1e-9)
            thr = float(np.max(np.interp(us, grid, ck) + b - Au))
            t = float(np.interp(thr, ck, grid)) if thr <= ck[-1] else math.inf
            t = max(t, tu)
        out.append(min(tl, t, T_end))
    return out


def lp(ch, Tb, T, grid, snr, lands, T_end, Wb, SL, t16, cut_through=False, dt=2.0):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    K = snr.shape[0]; nsl = int(math.ceil(T_end / SL)); sidx = np.minimum((grid[:-1] // SL).astype(int), nsl - 1)
    subsets = [S for r in range(1, K + 1) for S in itertools.combinations(range(K), r)]
    cap = {S: np.bincount(sidx, weights=Wb * np.log2(1 + snr[list(S), :-1].sum(axis=0)) * dt, minlength=nsl) / 1e6 for S in subsets}
    cost = []; R = []; C = []; V = []; ub = []; ER = []; EC = []; EV = []; eb = []; lo = []
    xk = defaultdict(list); const = 0.0; n = 0
    for i, c in enumerate(ch):
        if c["v"] <= 0 or c["ta"] < Tb or c["ta"] >= T or c["tu"] >= T: continue
        k = c["k"]; L = lands[k]; li = np.searchsorted(L, c["tu"] - 1e-9); tl = float(L[li]) if li < len(L) else T_end
        b = c["b"] / 1e6
        rel = c["ta"] if cut_through else c["tu"]
        s0 = int(rel // SL); sl = int(tl // SL)
        slots = [s for s in range(s0, sl + 1) if s * SL < tl]
        xs = list(range(n, n + len(slots))); n += len(slots)
        cost += [0.0] * len(slots); lo += [0.0] * len(slots)
        for s, x in zip(slots, xs): xk[(k, s)].append(x)
        y = n; n += 1; cost.append(0.0); lo.append(0.0)
        z = n; n += 1; cost.append(c["v"]); lo.append(min(t16[i], T) - Tb)
        const += c["v"] * (c["ta"] - Tb)
        ER += [len(eb)] * (len(xs) + 1); EC += xs + [y]; EV += [1.0] * (len(xs) + 1); eb.append(b)
        tau = [min(max(s * SL, rel), T) - Tb for s in slots]
        R += [len(ub)] * (len(xs) + 2); C += xs + [y, z]; V += [t / b for t in tau] + [(min(tl, T) - Tb) / b, -1.0]; ub.append(0.0)
        if cut_through:
            # z >= t_u (the last bit arrives at the end of the upload) and cumulative bits by the end of slot s <= arrived bits
            lo[z] = max(lo[z], min(c["tu"], T) - Tb)
            for m, s in enumerate(slots):
                arr = b * min(max(((s + 1) * SL - c["ta"]) / max(c["tu"] - c["ta"], 1e-9), 0.0), 1.0)
                if arr < b:
                    R += [len(ub)] * (m + 1); C += xs[:m + 1]; V += [1.0] * (m + 1); ub.append(arr)
    for S in subsets:
        for s in range(nsl):
            idx = [x for k in S for x in xk.get((k, s), [])]
            if idx: R += [len(ub)] * len(idx); C += idx; V += [1.0] * len(idx); ub.append(cap[S][s])
    A = coo_matrix((V, (R, C)), shape=(len(ub), n)).tocsr(); E = coo_matrix((EV, (ER, EC)), shape=(len(eb), n)).tocsr()
    res = linprog(cost, A_ub=A, b_ub=ub, A_eq=E, b_eq=eb, bounds=list(zip(lo, [None] * n)), method="highs")
    assert res.status == 0, res.message
    return res.fun - const


def main(nq):
    import csv
    import delivery as dv
    from check_delivery_converse2 import sim_trace
    from check_delivery_converse3 import questions
    rows = {r["key"]: r for r in csv.DictReader(open(os.path.join(TWC, "check_delivery_converse3_rows.csv")))}
    picked = defaultdict(int); out = []
    for part, key, core, bh in questions():
        gb = key[7]
        if gb not in (1e6, 1e7) or picked[(part, gb)] >= nq: continue
        kstr = part + "|" + "|".join(map(str, key))
        if kstr not in rows: continue
        picked[(part, gb)] += 1; t0 = time.time()
        sim = sim_trace(core); Wb, s1, env = bh
        grid, snr, lands, T_end = channel(sim, Wb, s1, env)
        ch, Tb, T = chunks(sim)
        w = sim.field.wi_base; M = sim.field.M
        Jc = dv.age_J(dv.collect(sim.trace), M, w, Tb, T)
        eq = dv.relay(sim.trace, sim.records, Wb, s1, env, home=tuple(sim.p.home)); Jeq = dv.age_J(eq, M, w, Tb, T)
        dmap = {(j, ta): td for j, td, ta in eq}
        lin = sum(c["v"] * max(0.0, min(dmap.get((c["j"], c["ta"]), T_end), T) - max(c["ta"], Tb)) for c in ch)
        t16 = prop16(ch, grid, snr, lands, T_end, Wb)
        J16 = dv.age_J([(c["j"], t, c["ta"]) for c, t in zip(ch, t16)], M, w, Tb, T)
        p30 = lp(ch, Tb, T, grid, snr, lands, T_end, Wb, 30.0, t16)
        p10 = lp(ch, Tb, T, grid, snr, lands, T_end, Wb, 10.0, t16)
        t16c = prop16(ch, grid, snr, lands, T_end, Wb, cut_through=True)
        J16c = dv.age_J([(c["j"], t, c["ta"]) for c, t in zip(ch, t16c)], M, w, Tb, T)
        pct = lp(ch, Tb, T, grid, snr, lands, T_end, Wb, 30.0, t16c, cut_through=True)
        r = rows[kstr]; best = min(float(r["Jeq"]), float(r["Jw"]), float(r["Jlp"]))
        up = np.median([c["tu"] - c["ta"] for c in ch if Tb <= c["ta"] < T])
        line = (f"{part} {key[0]:14s} gb {gb:.0e} K {snr.shape[0]}: Jeq {Jeq:.6g} (stored {float(r['Jeq']):.6g}); linear/exact "
                f"{lin/(Jeq-Jc):.5f}; Prop16 gap {Jeq/J16-1:+.4f}; LP30 mine {p30/Jc:.5f} vs theirs {float(r['pen_poly'])/Jc:.5f} (x J_c) "
                f"[eq above: mine {Jeq/(Jc+p30)-1:+.4f}, theirs {Jeq/(Jc+float(r['pen_poly']))-1:+.4f}; rounds {r['rounds']}]; LP10 "
                f"{p10/Jc:.5f} (eq above {Jeq/(Jc+p10)-1:+.4f}); best achievable above LP10 {best/(Jc+p10)-1:+.4f}; "
                f"cut-through: Prop16 gap {Jeq/J16c-1:+.4f}, LP30 {pct/Jc:.5f} (eq above {Jeq/(Jc+pct)-1:+.4f}); median upload {up:.0f} s "
                f"({time.time()-t0:.0f}s)")
        print(line, flush=True); out.append((p30, float(r["pen_poly"]), p10, pct, Jc, Jeq, best, J16, J16c))
    a = np.array(out)
    print(f"\n{len(a)} questions: my LP30 / their polymatroid LP: {np.round(a[:,0]/a[:,1], 4).tolist()}")
    print(f"10 s slots raise the bound by {np.round(100*(a[:,2]-a[:,0])/a[:,4], 3).tolist()} % of J_c")
    print(f"cut-through LP30 / store-and-forward LP30: {np.round(a[:,3]/a[:,0], 3).tolist()}")
    print(f"achievable below any of my bounds: {int(((a[:,6] < a[:,4] + a[:,0]) | (a[:,6] < a[:,4] + a[:,2])).sum())}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)

"""Post hoc (20 Dec 2026): tighter contention-aware converse for the delivery layer (DELIVERY_THEORY 10ah).
The LP of check_delivery_converse2.py constrains the bits sent in a slot only by each UAV's single-user capacity and by
the sum capacity of ALL airborne UAVs. The Gaussian MAC capacity region is the polymatroid
    sum_{k in S} r_k <= W_b log2(1 + sum_{k in S} SNR_k)   for every subset S of the UAVs,
and integrating each of these over a slot is still a valid constraint on the bits sent in it. The full-set constraint
lets two UAVs with data borrow the SNR of airborne UAVs that have nothing to send; the subset constraints remove that.
All 2^K - 1 subsets per slot are too many rows, so they are added by cutting planes: solve, enumerate every subset in
every slot, add each violated one, re-solve, until none is violated by more than 1e-6 of its capacity or 30 rounds have
run. When the loop converges the value is the optimum of the LP with all subset constraints; when it stops at 30 rounds
(14 of 72 questions; column rounds) it is the optimum of a relaxation of that LP. Either way it is a lower bound for every
in-order store-and-forward delivery scheme (corrected 20 Dec after the independent check, finding F7).
Inside the LP bits are in Mbit and times relative to T_b (scaling; 20 Dec correction, 10ak).
Also reports the LP-order scheme: the achievable schedule that sends, per UAV, chunks in increasing order of their LP
mean bit time and decodes UAVs (SIC) in decreasing order of that time (alpha-point rounding).
  python twc/check_delivery_converse3.py > twc/check_delivery_converse3.txt"""
import math, os, sys, itertools, time
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19
from check_delivery_converse import lower_bound_deliveries
from check_delivery_converse2 import sim_trace, penalty_weights, linear_penalty, relay_wspt, SLOT


def lp_poly(sim, Wb, s1, env, slot=SLOT, max_rounds=30, tol=1e-6, BS=1e6, causal=False):
    import delivery as dv
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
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
    ks = sorted(snr); nk = len(ks); SN = np.array([snr[k][:-1] for k in ks])         # nk x ngrid
    nslot = int(math.ceil(T_end / slot)); sidx = np.minimum((grid[:-1] // slot).astype(int), nslot - 1)
    # capacity of every subset (bitmask over ks) in every slot
    masks = np.arange(1, 2 ** nk); bitm = ((masks[:, None] >> np.arange(nk)[None, :]) & 1).astype(float)  # nmask x nk
    capS = np.zeros((len(masks), nslot))
    for a in range(0, len(masks), 64):
        tot = bitm[a:a + 64] @ SN                                                      # chunk of masks x ngrid
        rate = Wb * np.log2(1 + tot) * dt
        capS[a:a + 64] = np.stack([np.bincount(sidx, weights=row, minlength=nslot) for row in rate])
    lands = {k: np.array(sorted(r.t_land for r in recs_s if r.drone == k)) for k in range(K)}
    vis = dv.visits(tr); v = penalty_weights(vis, w, Tb, T)
    # causal=True: bits may leave as soon as their upload starts (release t_a, completion >= t_u; 10ao)
    lb1_list = lower_bound_deliveries(tr, recs, Wb, s1, env, home, causal=causal)
    eq = dv.relay(tr, recs, Wb, s1, env, home=home)
    Jc = dv.age_J(dv.collect(tr), F.M, w, Tb, T); Jeq = dv.age_J(eq, F.M, w, Tb, T)
    cost = []; nvar = 0; A_r = []; A_c = []; A_v = []; b_ub = []; E_r = []; E_c = []; E_v = []; b_eq = []
    xk = defaultdict(list)                  # (k index, slot) -> var ids
    keep = []; xvars = {}
    kpos = {k: n for n, k in enumerate(ks)}
    for i, (k, j, ta, tu, bits) in enumerate(vis):
        if v[i] <= 0 or ta < Tb or ta >= T or tu >= T: continue
        L = lands.get(k); li = np.searchsorted(L, tu - 1e-9); tl = float(L[li]) if li < len(L) else T_end
        rel = ta if causal else tu
        b = max(bits, 1.0) / BS; s0 = int(rel // slot); s1i = int(tl // slot)
        # the landing slot is included when the UAV is airborne in part of it (fix 20 Dec: it was left out, which
        # forbade backhaul in the last partial slot before each landing and could overstate the bound)
        xs = (list(range(s0, s1i + 1)) if tl > s1i * slot else list(range(s0, max(s0, s1i)))) if k in kpos else []
        start = nvar
        for s_ in xs:
            cost.append(0.0); xk[(kpos[k], s_)].append(nvar); nvar += 1
        yv = nvar; cost.append(0.0); nvar += 1
        z = nvar; cost.append(v[i]); nvar += 1
        r = len(b_eq); E_r += [r] * (len(xs) + 1); E_c += list(range(start, start + len(xs))) + [yv]
        E_v += [1.0] * (len(xs) + 1); b_eq.append(b)
        r = len(b_ub); A_r += [r] * (len(xs) + 2); A_c += list(range(start, start + len(xs))) + [yv, z]
        A_v += [(min(max(s_ * slot, rel), T) - Tb) / b for s_ in xs] + [(min(tl, T) - Tb) / b, -1.0]; b_ub.append(0.0)
        keep.append((i, z, min(lb1_list[i][1], T), ta, k, b, start, xs, yv, tl))
    base_rows = len(b_ub)
    # initial capacity rows: singletons and the full set in each slot (as in converse2)
    def add_cut(mi, s_):
        idx = [vid for n in range(nk) if bitm[mi, n] for vid in xk.get((n, s_), [])]
        if not idx: return False
        r = len(b_ub); A_r.extend([r] * len(idx)); A_c.extend(idx); A_v.extend([1.0] * len(idx)); b_ub.append(capS[mi, s_] / BS)
        return True
    single = [int(2 ** n) - 1 for n in range(nk)]; full = len(masks) - 1
    for s_ in range(nslot):
        for mi in single + [full]: add_cut(mi, s_)
    bounds = [(0, None)] * nvar
    for i, z, lb1, ta, *_ in keep: bounds[z] = (lb1 - Tb, None)
    E = coo_matrix((E_v, (E_r, E_c)), shape=(len(b_eq), nvar)).tocsr()
    const = sum(v[i] * (max(ta, Tb) - Tb) for i, z, lb1, ta, *_ in keep)
    hist = []
    for rnd in range(max_rounds):
        A = coo_matrix((A_v, (A_r, A_c)), shape=(len(b_ub), nvar)).tocsr()
        res = linprog(cost, A_ub=A, b_ub=b_ub, A_eq=E, b_eq=b_eq, bounds=bounds, method="highs")
        if res.status != 0: return None
        X = res.x
        load = np.zeros((nk, nslot))
        for (n, s_), idx in xk.items(): load[n, s_] = X[idx].sum() * BS
        used = bitm @ load                                                             # nmask x nslot
        viol = used - capS * (1 + tol) - 1e-3
        hist.append((res.fun - const, int((viol > 0).sum())))
        if rnd == 0: pen_init = res.fun - const
        if (viol > 0).sum() == 0: break
        # add the most violated subset per slot, plus every violated one up to 4 per slot
        for s_ in np.where((viol > 0).any(axis=0))[0]:
            for mi in np.argsort(-viol[:, s_])[:4]:
                if viol[mi, s_] > 0: add_cut(mi, s_)
    pen_poly = res.fun - const
    # LP-order (alpha-point) schedule: chunk priority = its LP mean bit time
    mt = {}
    for i, z, lb1, ta, k, b, start, xs, yv, tl in keep:
        mt[i] = (sum(X[start + n] * min(max(s_ * slot, vis[i][3]), T) for n, s_ in enumerate(xs)) + X[yv] * tl) / b
    vlp = np.array([1.0 / (1.0 + mt.get(i, 1e9)) for i in range(len(vis))])    # larger = earlier; relay_wspt sorts by v/b
    bvec = np.array([max(x[4], 1.0) for x in vis])
    Jlp = dv.age_J(relay_wspt(tr, recs, Wb, s1, env, home, vis, vlp * bvec, sic=True), F.M, w, Tb, T)
    Jw = dv.age_J(relay_wspt(tr, recs, Wb, s1, env, home, vis, v, sic=True), F.M, w, Tb, T)
    return dict(Jc=Jc, Jeq=Jeq, pen_init=pen_init, pen_poly=pen_poly, rounds=len(hist), hist=hist, K=nk, Jw=Jw, Jlp=Jlp,
                ncut=len(b_ub) - base_rows)


def questions(gbs=(1e6, 1e7), parts=(("a", 252), ("b", 253)), extra_a=(1e4, 1e10)):
    for part, seed in parts:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed]
        simr, _ = t19.load_runs(P, os.path.join(HERE, f"heldout20{part}_runs.csv"))
        groups = t19.access_groups(P)
        for key in sorted(simr["N"]):
            pl, lay, M, E, s, ga, Wt, gb, env = key
            if gb not in gbs and not (part == "a" and gb in extra_a): continue
            J = simr["N"][key]; b, K = min(sorted(J), key=lambda x: (J[x], x)); Wa = b * Wt
            bh = [x for x in groups[(Wa, ga)] if abs(x[0] - (1 - b) * Wt) < 1 and x[2] == env
                  and abs(10 ** round(math.log10(10 ** (x[1] / 10) * x[0])) - gb) < 1]
            if len(bh) != 1: continue
            yield part, key, ("N", pl, lay, M, E, K, s, Wa, ga), bh[0]


def main(limit=None, csv_out=os.path.join(HERE, "check_delivery_converse3_rows.csv")):
    import csv
    print(__doc__.split("\n")[0]); out = []
    done = set()
    if os.path.exists(csv_out):
        for r in csv.DictReader(open(csv_out)): done.add(r["key"]); out.append(r)
    f = open(csv_out, "a", newline=""); wr = csv.writer(f)
    if not done: wr.writerow(["key", "part", "planner", "gb", "K", "Jc", "Jeq", "pen_init", "pen_poly", "Jw", "Jlp", "rounds", "ncut"])
    n = 0
    for part, key, core, bh in questions():
        kstr = part + "|" + "|".join(map(str, key))
        if kstr in done: continue
        if limit and n >= limit: break
        t0 = time.time(); r = lp_poly(sim_trace(core), *bh); n += 1
        if r is None: print("LP failed", key); continue
        row = [kstr, part, key[0], key[7], r["K"], r["Jc"], r["Jeq"], r["pen_init"], r["pen_poly"], r["Jw"], r["Jlp"], r["rounds"], r["ncut"]]
        wr.writerow(row); f.flush()
        out.append(dict(zip(["key", "part", "planner", "gb", "K", "Jc", "Jeq", "pen_init", "pen_poly", "Jw", "Jlp", "rounds", "ncut"], row)))
        print(f"  {part} {key[0]:14s} gb {key[7]:.0e} K {r['K']}: equal share above LP (singleton+full) "
              f"{r['Jeq']/(r['Jc']+r['pen_init'])-1:+.4f}, above polymatroid LP {r['Jeq']/(r['Jc']+r['pen_poly'])-1:+.4f}; "
              f"WSPT-SIC {r['Jw']/r['Jeq']-1:+.4f}, LP-order {r['Jlp']/r['Jeq']-1:+.4f} ({r['rounds']} rounds, {r['ncut']} cuts, "
              f"{time.time()-t0:.0f}s)", flush=True)
    f.close()
    summary(out)


def summary(out):
    print("\nsummary by g_b (medians, max): equal share above the converse; best achievable above the converse")
    for gb in sorted({float(r["gb"]) for r in out}):
        rr = [r for r in out if float(r["gb"]) == gb]
        g = lambda r, pen: float(r["Jeq"]) / (float(r["Jc"]) + float(r[pen])) - 1
        g0 = np.array([g(r, "pen_init") for r in rr]); g1 = np.array([g(r, "pen_poly") for r in rr])
        best = np.array([min(float(r["Jeq"]), float(r["Jw"]), float(r["Jlp"])) / (float(r["Jc"]) + float(r["pen_poly"])) - 1 for r in rr])
        lpo = np.array([float(r["Jlp"]) / float(r["Jeq"]) - 1 for r in rr]); ws = np.array([float(r["Jw"]) / float(r["Jeq"]) - 1 for r in rr])
        print(f"   g_b {gb:.0e}: {len(rr)} questions; vs LP of 10ag {np.median(g0)*100:.2f}% / {g0.max()*100:.2f}%; vs polymatroid "
              f"LP {np.median(g1)*100:.2f}% / {g1.max()*100:.2f}%; WSPT-SIC {np.median(ws)*100:+.2f}%, LP-order {np.median(lpo)*100:+.2f}% "
              f"(best {lpo.min()*100:+.2f}%); best achievable above polymatroid LP {np.median(best)*100:.2f}% / {best.max()*100:.2f}%")


if __name__ == "__main__":
    main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)

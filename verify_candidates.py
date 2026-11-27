"""Checks behind five sentences of the paper that no other report file prints (checks A and C, Nov 2026).

Usage:  python verify_candidates.py results_v2 [assembled_dir]  > report_v22/verify_candidates.txt
        (a step of reproduce_v2.py; assembled_dir defaults to results_v2/report/assembled)

1. Theorem 1 / Result 2 on every instance of the paper: K_c = round K_commute, the candidate C_0 equals ell, and the
   minimiser of the served-set surrogate (hop d_S), with and without the admissibility restriction, is a candidate of
   Theorem 1. Instances: the 272 retrospective ones (ex-ante inputs at K_ref), the 640 held-out fields of tests 1-4,
   and the 61 field-horizon pairs at 24 h (test 2's horizon arm, 45, of which 12 fields are used in no other arm;
   test 1's H5 arm, 16).
2. First-order optimality of serving the whole guaranteed set: at the surrogate's chosen K, moving any one served
   sensor to the stranded set never lowers the surrogate (profile normalisation and hop d held fixed; H fixed or
   updated), on the 272 retrospective instances.
3. Rule v3 without the gray-bracket exclusion on clustered fields: where it strands, how many sensors it strands and
   how many UAVs it gains (retrospective instances and held-out test 1, the data the exclusion was designed on).
4. Buffer overflow (drop_frac = bits dropped / bits generated) in stranding-free runs of the main grid.
5. The fleet size in Fig. 3 (regime figure): argmin of J_age versus argmin of J among stranding-free fleet sizes.

Nothing registered is edited or imported for writing; theory_v3 is imported read-only for field(), tour_len() and
surrogate_rule()."""
import sys, os, math, csv, collections, itertools
import numpy as np
from theory_v3 import field, tour_len, surrogate_rule
from run_grid import k_range
from exante_rc import exante
from kref import kref

RES = sys.argv[1] if len(sys.argv) > 1 else "results_v2"
ASM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "report", "assembled")
GRID = os.path.join(ASM, "grid_final.csv")


def analyse(p, F, rc, Pb, Kmax=200, first_order=False):
    U = (1 - p.rho) * p.Emax; tc = 2 * rc / p.v
    r = np.linalg.norm(F.pos - p.home, axis=1); w = F.wi_base; lam = np.full(len(r), p.lam_bits)
    Tb = p.T_burnin; T = p.T_horizon - Tb
    Phi = lambda K: K * (U - K * p.Pf * tc) / (U + K * tc * (Pb - p.Pf))
    Kcont = U / (tc * (p.Pf + math.sqrt(p.Pf * Pb)))
    Kc = max(range(max(1, int(Kcont) - 3), int(Kcont) + 5), key=Phi)
    tours = {}; Jt = {}; Jadm = {}; parts = {}
    for K in range(1, Kmax + 1):
        reach = p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
        keep = r <= reach
        if keep.sum() < 2: break
        j = int((~keep).sum())
        if j not in tours: tours[j] = tour_len(F.pos[keep], p.home) / keep.sum()
        H = lam[keep].sum() / p.R
        if Phi(K) <= H: continue
        G = p.v * (Phi(K) - H) / tours[j]; pi = r[keep] / r[keep].mean()
        val = np.sqrt(w[keep] * pi).sum() * np.sqrt(w[keep] / pi).sum() / (2 * G) + (Tb + T / 2) * w[~keep].sum()
        Jt[K] = (val, j); parts[K] = (keep, H, tours[j], r[keep].mean())
        if not (j > 0 and np.any(r[~keep] <= p.v * U / (2 * p.Pf * K))): Jadm[K] = (val, j)
    order = np.argsort(-r); rs = r[order]; Kr = lambda x: p.v * U / (2 * p.Pf * x + p.v * p.Ph * p.B_bits / p.R)
    cands = {}
    for j in range(0, len(r) - 1):
        hi = Kr(rs[j]); lo = Kr(rs[j - 1]) if j > 0 else 0.0
        if hi > Kmax + 1 and lo > Kmax: break
        ints = [K for K in range(int(math.floor(lo)) + 1, min(int(math.floor(hi)), Kmax) + 1) if lo < K <= hi]
        Hj = lam[order[j:]].sum() / p.R
        ints = [K for K in ints if Phi(K) > Hj]
        if ints: cands[j] = max(ints, key=Phi)
    Kmin_all = min(Jt, key=lambda k: Jt[k][0]); Kmin_adm = min(Jadm, key=lambda k: Jadm[k][0])
    ell = int(min(math.floor(Kr(r.max())), round(Kcont)))
    out = dict(Kc=Kc, roundKc=int(round(Kcont)), ell=ell, C0=cands.get(0), in_all=Kmin_all in cands.values(),
               in_adm=Kmin_adm in cands.values(), Kadm=Kmin_adm, cands=cands)
    if first_order:                       # drop one served sensor at the chosen K; normalisation and hop held fixed
        K = Kmin_adm; keep, H, d, rbar = parts[K]; val = Jadm[K][0]; idx = np.flatnonzero(keep)
        worst = {"H fixed": math.inf, "H updated": math.inf}
        for i in idx:
            k2 = keep.copy(); k2[i] = False; pi = r[k2] / rbar
            A = np.sqrt(w[k2] * pi).sum() * np.sqrt(w[k2] / pi).sum() / 2
            for lab, Hn in (("H fixed", H), ("H updated", H - lam[i] / p.R)):
                v2 = A * d / (p.v * (Phi(K) - Hn)) + (Tb + T / 2) * (w[~keep].sum() + w[i])
                worst[lab] = min(worst[lab], v2 / val - 1)
        out["fo"] = worst
    return out


def retro_instances():
    D = collections.defaultdict(dict)
    for r in csv.DictReader(open(GRID)):
        if r["coord"] == "exclude" and r["replan"] == "launch" and float(r["Th"]) == 43200 and r.get("planner", "sa") == "sa":
            D[(r["layout"], int(float(r["M"])), float(r["Emax"]), float(r["L"]), int(r["seed"]))][int(float(r["K"]))] = r
    return [k + (kref(byK),) for k, byK in sorted(D.items())]


CELLS = ([("paper", M, 1.5e6) for M in (50, 100, 200, 400)] + [("paper", M, 3e6) for M in (50, 100, 200)]
         + [("paper", 100, 6e6)] + [(lay, M, E) for lay in ("ring", "core") for E in (1.5e6, 3e6) for M in (50, 100, 200)])
TESTS = (("test 1", range(13, 21)), ("test 2", range(21, 29)), ("test 3", [41, 43, 44, 45, 46, 47, 48, 49]),
         ("test 4", range(50, 58)))


def inputs(lay, M, E, L, s, K0=None, horizon=None):
    p, F = field(lay, M, E, L, s)
    if horizon: p.T_horizon = horizon
    r = np.linalg.norm(F.pos - p.home, axis=1)
    if K0 is None: K0 = min(k_range(lay, M, E, s, L))
    rc, Pb, _ = exante(p, r, np.full(M, p.lam_bits), F.pos, K0)
    return p, F, rc, Pb


def good(a): return a["Kc"] == a["roundKc"] and a["C0"] == a["ell"] and a["in_all"] and a["in_adm"]


print("1) Theorem 1 / Result 2 (hop d_S): K_c = round K_commute, C_0 = ell, minimiser (all, admissible) in the candidates")
retro = retro_instances(); n = ok = 0; bad = []; fo = []
for lay, M, E, L, s, K0 in retro:
    a = analyse(*inputs(lay, M, E, L, s, K0), first_order=True); n += 1; ok += good(a); fo.append(a["fo"])
    if not good(a): bad.append(("retro", lay, M, E, L, s))
print(f"   retrospective          {ok}/{n}")
tot_n, tot_ok = n, ok
for tname, seeds in TESTS:
    n = ok = 0
    for (lay, M, E), s in itertools.product(CELLS, seeds):
        a = analyse(*inputs(lay, M, E, 12600.0, s)); n += 1; ok += good(a)
        if not good(a): bad.append((tname, lay, M, E, s))
    print(f"   held out, {tname}       {ok}/{n}"); tot_n += n; tot_ok += ok
h = [(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), int(r["K0"]), "test 2 horizon arm")
     for r in csv.DictReader(open("heldout2_predictions.csv")) if r.get("horizon")]
h += [(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), None, "test 1 H5 arm")
      for r in csv.DictReader(open("heldout_v3_horizon_predictions.csv"))]
main_fields = {(lay, M, E, s) for (lay, M, E), (_, seeds) in itertools.product(CELLS, TESTS) for s in seeds}
cnt = collections.Counter(); new = set()
for lay, M, E, s, K0, tag in h:
    a = analyse(*inputs(lay, M, E, 12600.0, s, K0, horizon=86400.0)); cnt[(tag, "n")] += 1; cnt[(tag, "ok")] += good(a)
    if (lay, M, E, s) not in main_fields: new.add((lay, M, E, s))
    if not good(a): bad.append((tag, lay, M, E, s))
for tag in ("test 2 horizon arm", "test 1 H5 arm"):
    print(f"   24 h, {tag:18s} {cnt[(tag, 'ok')]}/{cnt[(tag, 'n')]}")
print(f"   24 h pairs on fields used in no 12 h arm: {len(new)}")
print(f"   distinct fields: {tot_n} at 12 h + {len(new)} only at 24 h = {tot_n + len(new)}; all conditions hold in "
      f"{tot_ok}/{tot_n} at 12 h and {cnt[('test 2 horizon arm', 'ok')] + cnt[('test 1 H5 arm', 'ok')]}/"
      f"{cnt[('test 2 horizon arm', 'n')] + cnt[('test 1 H5 arm', 'n')]} pairs at 24 h")
print("   exceptions:", bad if bad else "none")

print("\n2) First order: moving one served sensor to the stranded set at the chosen K (272 retrospective instances)")
for lab in ("H fixed", "H updated"):
    m = [x[lab] for x in fo]
    print(f"   {lab:9s}: smallest relative change {min(m):+.4%}; instances where some drop lowers it: "
          f"{sum(x < 0 for x in m)}/{len(m)}")

print("\n3) Rule v3 (gray sensors charged) on clustered fields, where it strands (exclusion off vs on)")
rows = []
for lay, M, E, L, s, K0 in retro:
    if lay == "paper": rows.append(("retrospective", inputs(lay, M, E, L, s, K0)))
for (lay, M, E), s in itertools.product(CELLS, TESTS[0][1]):
    if lay == "paper": rows.append(("held out, test 1", inputs(lay, M, E, 12600.0, s)))
for grp in ("retrospective", "held out, test 1"):
    st = []; n = 0
    for g, (p, F, rc, Pb) in rows:
        if g != grp: continue
        n += 1
        Kv3, jv3 = surrogate_rule(p, F, rc, Pb, gray="charge"); Kx, jx = surrogate_rule(p, F, rc, Pb, gray="exclude")
        if jv3 > 0: st.append((jv3, Kv3 - Kx))
    dk = collections.Counter(x[1] for x in st)
    print(f"   {grp:17s}: v3 strands in {len(st)}/{n}; fleet size above v3.3's: {dict(sorted(dk.items()))}")
    for d in sorted(dk):
        js = sorted(x[0] for x in st if x[1] == d)
        print(f"      {d:+d} UAV ({len(js)} instances): sensors stranded {js[0]}-{js[-1]}"
              + ("  (v3.3 strands the same sensors: they lie beyond flight-only reach)" if d == 0 else ""))

print("\n4) Buffer overflow in stranding-free runs (SA, main grid, 12 h)")
G = [r for r in csv.DictReader(open(GRID)) if r["coord"] == "exclude" and r["replan"] == "launch"
     and float(r["Th"]) == 43200 and r.get("planner", "sa") == "sa"]
free = [r for r in G if int(float(r["n_never"])) == 0]
df = np.array([float(r["drop_frac"]) for r in free])
print(f"   stranding-free runs: {len(free)}; with any overflow: {(df > 0).sum()}; max {df.max():.1%}; "
      f"median {np.median(df):.1%}")
byI = collections.defaultdict(list)
for r in free: byI[(r["layout"], r["M"], r["Emax"], r["L"], r["seed"])].append(r)
opt = [min(v, key=lambda r: float(r["J"])) for v in byI.values()]
do = np.array([float(r["drop_frac"]) for r in opt])
print(f"   per-instance stranding-free optimum (argmin J): {len(opt)} instances; with overflow {(do > 0).sum()} "
      f"({(do > 0).mean():.0%}); median {np.median(do):.1%}; max {do.max():.1%}")
st = np.array([float(r["drop_frac"]) for r in G if int(float(r["n_never"])) > 0])
print(f"   runs with stranding: {len(st)}; median {np.median(st):.1%}; max {st.max():.1%}")

print("\n5) Fig. 3: argmin over stranding-free K, relative to floor K_reach at K_ref (non-ring instances)")
allI = collections.defaultdict(dict)
for r in G: allI[(r["layout"], r["M"], r["Emax"], r["L"], r["seed"])][int(float(r["K"]))] = r
for col in ("J_age", "J"):
    c = collections.Counter(); skip = 0
    for k, byK in allI.items():
        if k[0] == "ring": continue
        ks = [K for K in byK if int(float(byK[K]["n_never"])) == 0]
        if not ks: skip += 1; continue
        K = min(ks, key=lambda K: float(byK[K][col])); fl = math.floor(float(byK[kref(byK)]["K_reach_i"]))
        c["at" if K == fl else ("above" if K > fl else "below")] += 1
    print(f"   {col:5s}: at {c['at']}, above {c['above']}, below {c['below']} (of {sum(c.values())}; "
          f"{skip} without a stranding-free K)")

"""heldout5_real.py -- fifth registered held-out test: the rule on a MEASURED sensor layout.

All earlier tests used three synthetic layout families. This test runs the registered rules (v3.3, v3.4), the point
predictor ell (old_rule) and the two-candidate local check (localcheck.py), all unchanged, on the node positions of a
real urban IoT deployment (layouts/<NAME>.csv, made by make_real_layout.py from the published coordinates).

FIELD: each layout's own geometry and field side L (layouts/<NAME>.json); depot at the centre of the square. One or
more layouts can be registered together (predict NAME [NAME ...]); the verdicts pool all their instances.
ENERGY: three inventories fixed by a rule before any simulation: E_k = (k + 0.5) (2 P_f r_max + v P_h B / R) / (v (1 - rho))
for k = 4, 8, 16, i.e. floor K_reach = 4, 8 and 16 (rounded up to 0.01 MJ).
FRESH SEEDS: 100-107 (they draw priorities, generation rates and events; the positions are fixed). No CSV of the
repository or of the results_v2 archive contains a seed in 100-107 (checked 2026-11-27).
DESIGN: per layout 3 inventories x 8 seeds = 24 instances; T_mis = 12 h; planners sa, rr_tour, cyc (C4), cluster_patrol; sweeps,
extension and regret exactly as in test 4 (heldout4_v3.py).

REGISTERED HYPOTHESES (30 verdicts). Thresholds are test 4's; L3 is test 4's count per 160 instances scaled to n
(rounded down: 0 for sa and rr_tour and 1 for cyc and cluster_patrol at n = 24; 0 and 2 at n = 48).
Primary, the local check, each planner (16):
  L1  mean check regret < 1.0%.
  L2  share where the check finds the swept optimum exactly >= 0.85 (sa, rr_tour), >= 0.80 (cyc, cluster_patrol).
  L3  instances with check regret > 10%: at most floor(n 3/160) (sa, rr_tour), floor(n 8/160) (cyc, cluster_patrol).
  L4  worst check regret <= 15% (sa, rr_tour), <= 25% (cyc, cluster_patrol).
Secondary (6):
  R1  sa, rr_tour: v3.4 within one UAV of the swept optimum in >= 0.85 of the instances.
  R2  sa: the point predictor ell within one UAV in >= 0.80 (its retrospective rate on the synthetic grid).
  R3  sa, rr_tour: p90 regret of v3.4 <= p90 regret of ell.
  R4  cyc: worst regret of v3.3 <= worst regret of ell.
The v3.5 rule (theory_v35.py: the territorial surrogate for cyc and cluster_patrol, the v3.4 crowding hop at its
fixed point for sa and rr_tour; designed on tests 1-4 after they were run), registered here as well (8):
  V1  each planner: v3.5 within one UAV of the swept optimum in >= 0.80 of the instances.
  V2  cyc, cluster_patrol: v3.5 mean regret < v3.3 mean regret.
  V3  cyc, cluster_patrol: the local check on v3.5's candidates has mean regret < 1.0%.
REPORTED WITHOUT A VERDICT: every rule alone and with a one-candidate +-1 check, per inventory; checked sizes.

REGISTRATION: `predict LAYOUT` writes heldout5_predictions.csv and prints a MANIFEST sha256 over the LF-normalised
bytes of the prediction file, this script, localcheck.py, theory_v35.py, theory_v34.py, theory_v3.py, rr_planner.py,
cyclic_sched.py, dyn_env.py and each layout's .csv and .json. Push the sha (a hash-only commit) before `run`; `run` refuses to start if any file differs.

usage:
  python heldout5_real.py predict chicago_aot [second_layout]
  python heldout5_real.py run results_v2/heldout5_real.csv --sha <manifest sha256> [--procs 22]
  python heldout5_real.py evaluate results_v2/heldout5_real.csv
"""
import sys, os, csv, math, hashlib, argparse, itertools, collections, time
import numpy as np
from multiprocessing import Pool
from theory_v3 import field, old_rule, surrogate_rule
import theory_v34, theory_v35
import localcheck
from exante_rc import exante
from run_grid import one, k_range, FIELDS, SIM_VERSION

import json
SEEDS = list(range(100, 108))
PLANNERS = ["sa", "rr_tour", "cyc", "cluster_patrol"]
SHARED = {"sa", "rr_tour"}
TH = 43200.0; PRED = "heldout5_predictions.csv"
# (exact share, max count of check regrets > 10% per 160 instances, worst check regret): test 4's thresholds
THR = {"sa": (0.85, 3, 0.15), "rr_tour": (0.85, 3, 0.15), "cyc": (0.80, 8, 0.25), "cluster_patrol": (0.80, 8, 0.25)}


def layout_names():
    if os.path.exists(PRED):
        return sorted({r["layout"][5:] for r in csv.DictReader(open(PRED))})
    return sys.argv[2:]


NAMES = layout_names() if len(sys.argv) > 1 and sys.argv[1] in ("predict", "run", "evaluate") else []
META = {n: json.load(open(os.path.join("layouts", n + ".json"))) for n in NAMES}
L_of = {"real:" + n: float(m["L"]) for n, m in META.items()}
MANIFEST = [PRED, "heldout5_real.py", "localcheck.py", "theory_v35.py", "theory_v34.py", "theory_v3.py", "rr_planner.py",
            "cyclic_sched.py", "dyn_env.py"] + \
           [f"layouts/{n}.{e}" for n in NAMES for e in ("csv", "json")]


def inventories(name):
    """E_k for floor K_reach = k (k = 4, 8, 16), from the layout's r_max; seed-independent"""
    lay = "real:" + name
    p, F = field(lay, int(META[name]["M"]), 1.5e6, L_of[lay], SEEDS[0]); rmax = np.linalg.norm(F.pos - p.home, axis=1).max()
    per = (2 * p.Pf * rmax + p.v * p.Ph * p.B_bits / p.R) / (p.v * (1 - p.rho))
    return [math.ceil((k + 0.5) * per / 1e4) * 1e4 for k in (4, 8, 16)]


def manifest_sha():
    h = hashlib.sha256()
    for f in MANIFEST:
        h.update(hashlib.sha256(open(f, "rb").read().replace(b"\r\n", b"\n")).hexdigest().encode() + b"  " + f.encode() + b"\n")
    return h.hexdigest()


def instance(lay, M, E, s):
    L = L_of[lay]
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    kr = k_range(lay, M, E, s, L); K0 = min(kr)
    rc, Pb, _ = exante(p, r, np.full(M, p.lam_bits), F.pos, K0)
    key = (lay, M, L, s)
    old = old_rule(p, r, rc, Pb)
    v33, _ = surrogate_rule(p, F, rc, Pb, key=key, gray="exclude")
    v34, _ = theory_v34.surrogate_rule(p, F, rc, Pb, key=key, shared=True)
    sh1, sh2 = localcheck.candidates(p, F, rc, Pb, key=key, shared=True)
    tr1, tr2 = localcheck.candidates(p, F, rc, Pb, key=key, shared=False)
    assert sh1 == v34 and tr1 == v33, (lay, M, E, s, sh1, v34, tr1, v33)
    chk = localcheck.check_set(sh1, sh2) + localcheck.check_set(tr1, tr2)
    U = (1 - p.rho) * E; kfl1 = math.floor(p.v * U / (2 * p.Pf * np.sort(r)[-2]))
    v35 = {}
    for pl in PLANNERS:
        K35, _, c235 = theory_v35.rule(p, F, rc, Pb, pl, key=key)
        v35[pl] = (K35, c235); chk = chk + [K35] + localcheck.check_set(K35, c235)
    lo = max(1, min([K0] + chk)); hi = max([max(kr), old + 2, v33 + 2, v34 + 2, kfl1 + 2] + [q + 2 for q in chk])
    f = lambda x, n: round(float(x), n); g = lambda c: "" if c is None else int(c)
    return dict(layout=lay, M=int(M), Emax=float(E), L=float(L), seed=int(s), K0=int(K0), rc_exante=f(rc, 3),
                Pb_exante=f(Pb, 3), old=int(old), v33=int(v33), v34=int(v34), sh_c2=g(sh2), tr_c2=g(tr2),
                **{f"v35_{pl}": int(v35[pl][0]) for pl in PLANNERS}, **{f"v35c2_{pl}": g(v35[pl][1]) for pl in PLANNERS},
                K_lo=int(lo), K_hi=int(hi))


def predict():
    if os.path.exists(PRED): sys.exit(f"{PRED} exists; predictions are made once")
    if not NAMES: sys.exit("usage: python heldout5_real.py predict NAME [NAME ...]")
    rows = []; cells = []
    for n in NAMES:
        Es = inventories(n); cells += [("real:" + n, int(META[n]["M"]), E) for E in Es]
        print(f"layout real:{n}: M = {META[n]['M']}, L = {L_of['real:' + n]/1e3:.2f} km, "
              f"inventories {[round(e/1e6, 2) for e in Es]} MJ")
    for (lay, M, E), s in itertools.product(cells, SEEDS):
        d = instance(lay, M, E, s); rows.append(d)
        print(f"{lay} M={M} E={E/1e6} s={s}: old {d['old']} v33 {d['v33']} (c2 {d['tr_c2']}) v34 {d['v34']} "
              f"(c2 {d['sh_c2']}) | v3.5 " + " ".join(f"{pl} {d['v35_' + pl]}" for pl in PLANNERS) +
              f" | sweep {d['K_lo']}-{d['K_hi']}", flush=True)
    with open(PRED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    ns = [len(localcheck.check_set(r["v34"], r["sh_c2"] or None)) for r in rows]
    nt = [len(localcheck.check_set(r["v33"], r["tr_c2"] or None)) for r in rows]
    print(f"{len(rows)} instances; v34 != v33 in {sum(r['v34'] != r['v33'] for r in rows)}; "
          f"checked sizes per instance: shared {np.mean(ns):.2f}, territorial {np.mean(nt):.2f}; "
          f"sweep runs per planner {sum(r['K_hi'] - r['K_lo'] + 1 for r in rows)}")
    print("MANIFEST sha256", manifest_sha())


def load_pred():
    return {(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])): r for r in csv.DictReader(open(PRED))}


def read_out(path):
    J = collections.defaultdict(dict)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path)):
            if r.get("sim_version") != SIM_VERSION: sys.exit(f"{path}: row with sim_version {r.get('sim_version')}")
            J[(r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))][int(r["K"])] = r
    return J


def extension(byK):
    Ks = sorted(byK); Jv = {K: float(byK[K]["J"]) for K in Ks}; am = min(Jv, key=Jv.get); add = set()
    if am >= Ks[-1] - 1 or not all(Jv[K] > 1.5 * Jv[am] for K in Ks[-3:]): add |= {Ks[-1] + 1, Ks[-1] + 2}
    if am == Ks[0] and Ks[0] > 1: add |= {K for K in (Ks[0] - 1, Ks[0] - 2) if K >= 1}
    return sorted(add - set(Ks))


def run(a):
    sha = manifest_sha()
    if sha != a.sha: sys.exit(f"manifest sha256 {sha} != registered {a.sha}: a registered file changed")
    P = load_pred(); new = (not os.path.exists(a.out)) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f, Pool(a.procs) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader(); f.flush()
        for rnd in itertools.count():
            done = read_out(a.out); jobs = []
            for (lay, M, E, s), pr in P.items():
                for pl in PLANNERS:
                    have = done.get((pl, lay, M, E, s), {})
                    Ks = range(int(pr["K_lo"]), int(pr["K_hi"]) + 1) if (rnd == 0 or not have) else extension(have)
                    jobs += [(lay, M, E, K, s, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, L_of[lay], TH, 1200) for K in Ks if K not in have]
            if not jobs:
                print("ALL DONE: every sweep interior (or at K = 1) and extended", flush=True); return
            jobs.sort(key=lambda j: (-j[1], -j[3]))
            print(f"round {rnd}: {len(jobs)} runs", flush=True); t0 = time.time()
            for i, row in enumerate(pool.imap_unordered(one, jobs)):
                w.writerow(row); f.flush()
                if i % 20 == 0:
                    print(f"[{i+1}/{len(jobs)}] {row['planner']} {row['layout']} M={row['M']} K={row['K']} s={row['seed']} "
                          f"({time.time()-t0:.0f}s)", flush=True)


def p90nr(x):
    if len(x) == 0: return float("nan")
    x = np.sort(np.asarray(x)); return float(x[max(0, math.ceil(0.9 * len(x)) - 1)])


def evaluate(a):
    P = load_pred(); D = read_out(a.out)
    print(f"manifest sha256 {manifest_sha()}")
    S = collections.defaultdict(lambda: collections.defaultdict(list)); cens = collections.Counter(); unswept = collections.Counter()
    for pl in PLANNERS:
        for k, pr in P.items():
            byK = D.get((pl,) + k)
            if not byK: continue
            if extension(byK): cens[pl] += 1
            Jv = {K: float(x["J"]) for K, x in byK.items()}; Ks = sorted(Jv); am = min(Jv, key=Jv.get)
            Jn = lambda K: Jv[min(Ks, key=lambda x: abs(x - K))]
            rg = lambda K: Jn(K) / Jv[am] - 1
            c2 = {"v34": pr["sh_c2"], "v33": pr["tr_c2"]}
            rule = "v34" if pl in SHARED else "v33"
            for fam in (f"{k[0][5:]} E={k[2]/1e6:.2f} MJ", "all"):
                R = S[(pl, fam)]
                for nm in ("old", "v33", "v34"):
                    K = int(pr[nm]); R[nm + "_w1"].append(abs(am - K) <= 1); R[nm + "_ex"].append(am == K); R[nm + "_rg"].append(rg(K))
                    one_set = localcheck.check_set(K, None)
                    R[nm + "_pm1"].append(min(Jn(q) for q in one_set) / Jv[am] - 1)
                K35 = int(pr[f"v35_{pl}"]); R["v35_w1"].append(abs(am - K35) <= 1); R["v35_ex"].append(am == K35)
                R["v35_rg"].append(rg(K35))
                c35 = pr[f"v35c2_{pl}"]; ch35 = localcheck.check_set(K35, int(c35) if c35 not in ("", None) else None)
                if fam == "all": unswept[pl] += sum(q not in Jv for q in ch35)
                R["chk35_rg"].append(min(Jn(q) for q in ch35) / Jv[am] - 1)
                chk = localcheck.check_set(int(pr[rule]), int(c2[rule]) if c2[rule] not in ("", None) else None)
                if fam == "all": unswept[pl] += sum(q not in Jv for q in chk)
                best = min(Jn(q) for q in chk) / Jv[am] - 1
                R["chk_rg"].append(best); R["chk_ex"].append(best < 1e-12); R["chk_n"].append(len(chk))
    for pl in PLANNERS:
        print(f"\n== {pl}  (rule {'v34' if pl in SHARED else 'v33'}; sweeps still needing extension: {cens[pl]}; "
              f"checked sizes not swept: {unswept[pl]})")
        for fam in ["all"] + sorted({f"{k[0][5:]} E={k[2]/1e6:.2f} MJ" for k in P}):
            R = S[(pl, fam)]
            if not R["old_rg"]: continue
            line = f"  {fam:24s} n={len(R['old_rg']):3d}"
            for nm in ("old", "v33", "v34"):
                g = np.array(R[nm + "_rg"]); h = np.array(R[nm + "_pm1"])
                line += (f" | {nm}: ex {np.mean(R[nm+'_ex']):.2f} w1 {np.mean(R[nm+'_w1']):.2f} mean {g.mean():.1%} "
                         f"p90 {p90nr(g):.1%} max {g.max():.1%} [+-1: mean {h.mean():.2%} max {h.max():.1%}]")
            g = np.array(R["v35_rg"]); c35 = np.array(R["chk35_rg"])
            line += (f" | v35: ex {np.mean(R['v35_ex']):.2f} w1 {np.mean(R['v35_w1']):.2f} mean {g.mean():.1%} "
                     f"p90 {p90nr(g):.1%} max {g.max():.1%} | CHECK v35: mean {c35.mean():.2%} max {c35.max():.1%}")
            c = np.array(R["chk_rg"])
            line += (f" | CHECK ({np.mean(R['chk_n']):.1f} sizes): ex {np.mean(R['chk_ex']):.2f} mean {c.mean():.2%} "
                     f"med {np.median(c):.1%} p90 {p90nr(c):.1%} max {c.max():.1%} >10%: {(c > 0.10).sum()}")
            print(line)
    v = {}
    print("\nREGISTERED HYPOTHESES")
    for pl in PLANNERS:
        R = S[(pl, "all")]
        if not R["chk_rg"]: continue
        c = np.array(R["chk_rg"]); ex_t, n10_160, mx_t = THR[pl]; n10_t = math.floor(len(c) * n10_160 / 160)
        v[f"L1 {pl}"] = c.mean() < 0.01
        v[f"L2 {pl}"] = np.mean(R["chk_ex"]) >= ex_t
        v[f"L3 {pl}"] = int((c > 0.10).sum()) <= n10_t
        v[f"L4 {pl}"] = c.max() <= mx_t
        print(f"  L1 {pl}: mean check regret {c.mean():.2%} (< 1%): {'HOLDS' if v[f'L1 {pl}'] else 'FAILS'}")
        print(f"  L2 {pl}: exact {np.mean(R['chk_ex']):.3f} (>= {ex_t}): {'HOLDS' if v[f'L2 {pl}'] else 'FAILS'}")
        print(f"  L3 {pl}: > 10% in {(c > 0.10).sum()} of {len(c)} (<= {n10_t}): {'HOLDS' if v[f'L3 {pl}'] else 'FAILS'}")
        print(f"  L4 {pl}: worst {c.max():.1%} (<= {mx_t:.0%}): {'HOLDS' if v[f'L4 {pl}'] else 'FAILS'}")
    for pl in ("sa", "rr_tour"):
        A = S[(pl, "all")]
        if not A["v34_w1"]: continue
        a = float(np.mean(A["v34_w1"])); q34, qo = p90nr(A["v34_rg"]), p90nr(A["old_rg"])
        v[f"R1 {pl}"] = a >= 0.85; v[f"R3 {pl}"] = q34 <= qo
        print(f"  R1 {pl}: v3.4 within-one {a:.3f} (>= 0.85): {'HOLDS' if v[f'R1 {pl}'] else 'FAILS'}")
        print(f"  R3 {pl}: p90 v3.4 {q34:.1%} vs ell {qo:.1%} (<=): {'HOLDS' if v[f'R3 {pl}'] else 'FAILS'}")
    A = S[("sa", "all")]
    if A["old_w1"]:
        w = float(np.mean(A["old_w1"])); v["R2 sa"] = w >= 0.80
        print(f"  R2 sa: ell within-one {w:.3f} (>= 0.80): {'HOLDS' if v['R2 sa'] else 'FAILS'}")
    A = S[("cyc", "all")]
    if A["v33_rg"]:
        m33, mo = max(A["v33_rg"]), max(A["old_rg"]); v["R4 cyc"] = m33 <= mo
        print(f"  R4 cyc: worst v3.3 {m33:.1%} vs ell {mo:.1%} (<=): {'HOLDS' if v['R4 cyc'] else 'FAILS'}")
    for pl in PLANNERS:
        A = S[(pl, "all")]
        if not A["v35_w1"]: continue
        w = float(np.mean(A["v35_w1"])); v[f"V1 {pl}"] = w >= 0.80
        print(f"  V1 {pl}: v3.5 within-one {w:.3f} (>= 0.80): {'HOLDS' if v[f'V1 {pl}'] else 'FAILS'}")
    for pl in ("cyc", "cluster_patrol"):
        A = S[(pl, "all")]
        if not A["v35_rg"]: continue
        m35, m33, c35 = float(np.mean(A["v35_rg"])), float(np.mean(A["v33_rg"])), float(np.mean(A["chk35_rg"]))
        v[f"V2 {pl}"] = m35 < m33; v[f"V3 {pl}"] = c35 < 0.01
        print(f"  V2 {pl}: v3.5 mean {m35:.2%} vs v3.3 {m33:.2%}: {'HOLDS' if v[f'V2 {pl}'] else 'FAILS'}")
        print(f"  V3 {pl}: check on v3.5 candidates, mean {c35:.2%} (< 1%): {'HOLDS' if v[f'V3 {pl}'] else 'FAILS'}")
    print("\nSUMMARY " + "  ".join(f"{h} {'HOLDS' if ok else 'FAILS'}" for h, ok in v.items()))
    print(f"{sum(v.values())} of {len(v)} verdicts hold")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["predict", "run", "evaluate"])
    ap.add_argument("out", nargs="*", help="layout name(s) for predict; the results CSV for run and evaluate")
    ap.add_argument("--sha"); ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.mode != "predict":
        if len(a.out) != 1: sys.exit("run and evaluate take one results CSV")
        a.out = a.out[0]
    {"predict": lambda: predict(), "run": lambda: run(a), "evaluate": lambda: evaluate(a)}[a.mode]()

"""heldout6_v35.py -- sixth registered held-out test: the v3.5 rule (theory_v35.py) on fresh fields.

WHAT IS TESTED. v3.5 has one surrogate per coordination model:
  - fixed territories (C4 `cyc`, cluster patrol): the territorial cycle-time surrogate, new in v3.5;
  - shared field (annealer `sa`, tour patrol `rr_tour`): v3.4 with the crowding hop at its fixed point (the
    registered theory_v34.py ran 20 plain iterations).
It was designed after tests 1-4 had been run, on their data (seeds 13-57), and checked on seeds 1-12
(THEORY_V3.md section 15). The thresholds below were set from that data before any test-6 run.

FRESH FIELDS: seeds 130-137. No CSV of the repository (branch tvt at 9627f5e) or of the results_v2 archive holds a
seed in 100-159 except 123 (eval_table_split.csv); test 5 uses 100-107 on a measured layout. `python heldout6_v35.py
seedscan <dir> [<dir> ...]` repeats the check on the machine that runs the test.

DESIGN: the 20 primary cells x seeds 130-137 = 160 instances, T_mis = 12 h, L = 12.6 km, planners sa, rr_tour, cyc,
cluster_patrol (as in test 4). Sweeps from K_lo = min(K0, every prediction, every checked size) to
K_hi = max(max k_range, every prediction + 2, every checked size, floor K_flight(S_1) + 2), extended at both edges
until every optimum is interior (or at K = 1) and the three largest K exceed 1.5 x the minimum (test 4's rule).
Regret = J(K) / J(swept optimum) - 1; p90 is nearest rank. "old" is the paper's rule l = min(floor K_reach,
round K_commute); v33 and v34 are the registered rules (theory_v3.py gray="exclude", theory_v34.py).

REGISTERED HYPOTHESES (22 verdicts), all 160 instances.
Fixed territories, for cyc and cluster_patrol separately (16):
  T1  v3.5 within one UAV of the swept optimum in >= 0.85 of instances.
  T2  v3.5 mean regret < v3.3 mean regret.
  T3  v3.5 mean regret < old mean regret.
  T4  v3.5 worst regret < old worst regret            (test 4's R4, which v3.3 failed for both planners; on test 4's
      data v3.5 would fail it for C4 too, 27.8% vs 27.6%, and hold it for the cluster patrol, 37.8% vs 90.3%).
  T5  v3.5 p90 regret < old p90 regret.
  C1  local check on v3.5's candidates: mean regret < 0.5%.
  C2  local check finds the swept optimum exactly in >= 0.90 of instances.
  C3  local check worst regret <= 25%.
Shared field, for sa and rr_tour separately (6):
  S1  v3.5 within-one >= 0.85.
  S2  v3.5 p90 regret <= v3.4 (registered solver) p90 regret.
  S3  v3.5 worst regret <= v3.4 worst regret.
REPORTED WITHOUT A VERDICT: every rule by family; the local check on the registered (v3.3 / v3.4) candidates; checked
sizes per instance; check sizes that were not swept (should be 0).

REGISTRATION: `predict` writes heldout6_predictions.csv and prints a MANIFEST sha256 over the LF-normalised bytes of
the files in MANIFEST. Publish it (a hash-only commit on branch tvt) before `run`; `run` refuses to start if any
manifest file differs.

usage:
  python heldout6_v35.py seedscan . results_v2
  python heldout6_v35.py predict
  python heldout6_v35.py run results_v2/heldout6_v35.csv --sha <manifest sha256> [--procs 22]
  python heldout6_v35.py evaluate results_v2/heldout6_v35.csv
"""
import sys, os, csv, math, glob, hashlib, argparse, itertools, collections, time
import numpy as np
from multiprocessing import Pool
from theory_v3 import field, old_rule, surrogate_rule
import theory_v34, theory_v35
import localcheck
from exante_rc import exante
from run_grid import one, k_range, FIELDS, SIM_VERSION

CELLS = ([("paper", M, 1.5e6) for M in (50, 100, 200, 400)] + [("paper", M, 3e6) for M in (50, 100, 200)]
         + [("paper", 100, 6e6)] + [(lay, M, E) for lay in ("ring", "core") for E in (1.5e6, 3e6) for M in (50, 100, 200)])
SEEDS = list(range(130, 138))
PLANNERS = ["sa", "rr_tour", "cyc", "cluster_patrol"]
SHARED = {"sa", "rr_tour"}
L = 12600.0; TH = 43200.0; PRED = "heldout6_predictions.csv"
MANIFEST = [PRED, "heldout6_v35.py", "theory_v35.py", "localcheck.py", "theory_v34.py", "theory_v3.py",
            "rr_planner.py", "cyclic_sched.py"]


def manifest_sha():
    h = hashlib.sha256()
    for f in MANIFEST:
        h.update(hashlib.sha256(open(f, "rb").read().replace(b"\r\n", b"\n")).hexdigest().encode() + b"  " + f.encode() + b"\n")
    return h.hexdigest()


def seedscan(dirs):
    hits = collections.Counter(); n = 0
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*.csv"), recursive=True):
            try:
                with open(f, newline="", errors="ignore") as fh:
                    rd = csv.reader(fh); hdr = next(rd)
                    if "seed" not in hdr: continue
                    i = hdr.index("seed"); n += 1
                    for row in rd:
                        try: s = int(float(row[i]))
                        except (ValueError, IndexError): continue
                        if s in SEEDS: hits[(s, f)] += 1
            except StopIteration:
                pass
    print(f"{n} CSV files with a seed column scanned")
    print("seeds 130-137 found in: " + (", ".join(f"{s} in {f} ({c} rows)" for (s, f), c in sorted(hits.items())) or "NONE"))


def instance(lay, M, E, s):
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
    d = dict(layout=lay, M=int(M), Emax=float(E), L=float(L), seed=int(s), K0=int(K0), rc_exante=round(float(rc), 3),
             Pb_exante=round(float(Pb), 3), old=int(old), v33=int(v33), v34=int(v34),
             v33_c2="" if tr2 is None else int(tr2), v34_c2="" if sh2 is None else int(sh2))
    sizes = [K0, old, v33, v34] + localcheck.check_set(sh1, sh2) + localcheck.check_set(tr1, tr2)
    for pl in PLANNERS:
        K, j, c2 = theory_v35.rule(p, F, rc, Pb, pl, key=key)
        d[f"v35_{pl}"] = K; d[f"v35j_{pl}"] = j; d[f"v35c2_{pl}"] = "" if c2 is None else c2
        sizes += [K] + localcheck.check_set(K, c2)
    U = (1 - p.rho) * E; kfl1 = math.floor(p.v * U / (2 * p.Pf * np.sort(r)[-2]))
    d["K_lo"] = int(max(1, min(sizes))); d["K_hi"] = int(max([max(kr), kfl1 + 2] + [q + 2 for q in sizes]))
    return d


def predict():
    if os.path.exists(PRED): sys.exit(f"{PRED} exists: predictions are made once (delete it only if nothing was registered)")
    rows = []
    for (lay, M, E), s in itertools.product(CELLS, SEEDS):
        d = instance(lay, M, E, s); rows.append(d)
        print(f"{lay} M={M} E={E/1e6} s={s}: old {d['old']} v33 {d['v33']} v34 {d['v34']} | v3.5 sa {d['v35_sa']} "
              f"tour {d['v35_rr_tour']} C4 {d['v35_cyc']} (c2 {d['v35c2_cyc']}) cluster {d['v35_cluster_patrol']} "
              f"(c2 {d['v35c2_cluster_patrol']}) | sweep {d['K_lo']}-{d['K_hi']}", flush=True)
    with open(PRED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} instances; v3.5 != v3.3: C4 {sum(r['v35_cyc'] != r['v33'] for r in rows)}, cluster patrol "
          f"{sum(r['v35_cluster_patrol'] != r['v33'] for r in rows)}; v3.5 != v3.4: sa {sum(r['v35_sa'] != r['v34'] for r in rows)}, "
          f"tour {sum(r['v35_rr_tour'] != r['v34'] for r in rows)}; sweep runs per planner {sum(r['K_hi'] - r['K_lo'] + 1 for r in rows)}")
    print("MANIFEST sha256", manifest_sha())


def load_pred():
    return {(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])): r for r in csv.DictReader(open(PRED))}


def read_out(path):
    J = collections.defaultdict(dict)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path)):
            if r.get("sim_version") != SIM_VERSION: sys.exit(f"{path}: row with sim_version {r.get('sim_version')}")
            if int(r["seed"]) not in SEEDS: sys.exit(f"{path}: row with seed {r['seed']}")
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
                    jobs += [(lay, M, E, K, s, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, L, TH, 1200) for K in Ks if K not in have]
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


def _c2(v): return None if v in ("", None) else int(v)


def evaluate(a):
    P = load_pred(); D = read_out(a.out)
    print(f"manifest sha256 {manifest_sha()}")
    S = collections.defaultdict(lambda: collections.defaultdict(list)); cens = collections.Counter(); unswept = collections.Counter()
    for pl in PLANNERS:
        for k, pr in P.items():
            byK = D.get((pl,) + k)
            if not byK: continue
            if extension(byK): cens[pl] += 1
            Jv = {K: float(x["J"]) for K, x in byK.items()}; am = min(Jv, key=Jv.get)
            def rg(K):
                if K not in Jv: unswept[pl] += 1; return float("nan")
                return Jv[K] / Jv[am] - 1
            reg_rule, reg_c2 = ("v34", pr["v34_c2"]) if pl in SHARED else ("v33", pr["v33_c2"])
            rules = {"old": int(pr["old"]), "v33": int(pr["v33"]), "v34": int(pr["v34"]), "v35": int(pr[f"v35_{pl}"])}
            checks = {"check_v35": localcheck.check_set(rules["v35"], _c2(pr[f"v35c2_{pl}"])),
                      "check_reg": localcheck.check_set(rules[reg_rule], _c2(reg_c2))}
            vals = {nm: rg(K) for nm, K in rules.items()}
            for nm, ch in checks.items():
                c = [rg(q) for q in ch]
                vals[nm] = float(np.nanmin(c)) if not all(np.isnan(c)) else float("nan")
            for fam in (k[0], "all"):
                R = S[(pl, fam)]
                for nm, K in rules.items():
                    R[nm + "_w1"].append(abs(am - K) <= 1); R[nm + "_ex"].append(am == K); R[nm + "_rg"].append(vals[nm])
                for nm, ch in checks.items():
                    R[nm + "_rg"].append(vals[nm]); R[nm + "_ex"].append(vals[nm] < 1e-12); R[nm + "_n"].append(len(ch))
    for pl in PLANNERS:
        print(f"\n== {pl}  (sweeps still needing extension: {cens[pl]}; rule/check sizes not swept: {unswept[pl]})")
        for fam in ("all", "core", "paper", "ring"):
            R = S[(pl, fam)]
            if not R["old_rg"]: continue
            line = f"  {fam:5s} n={len(R['old_rg']):3d}"
            for nm in ("old", "v33", "v34", "v35"):
                g = np.array(R[nm + "_rg"])
                line += f" | {nm}: ex {np.mean(R[nm+'_ex']):.2f} w1 {np.mean(R[nm+'_w1']):.2f} mean {np.nanmean(g):.1%} p90 {p90nr(g):.1%} max {np.nanmax(g):.1%}"
            for nm in ("check_v35", "check_reg"):
                c = np.array(R[nm + "_rg"])
                line += (f" | {nm} ({np.mean(R[nm+'_n']):.1f} sizes): ex {np.mean(R[nm+'_ex']):.2f} mean {np.nanmean(c):.2%} "
                         f"p90 {p90nr(c):.1%} max {np.nanmax(c):.1%} >10%: {(c > 0.10).sum()}")
            print(line)
    v = {}
    print("\nREGISTERED HYPOTHESES")
    for pl in ("cyc", "cluster_patrol"):
        R = S[(pl, "all")]
        if not R["v35_rg"]: continue
        g35, g33, go = (np.array(R[n + "_rg"]) for n in ("v35", "v33", "old")); c = np.array(R["check_v35_rg"])
        tests = [("T1", f"v3.5 within-one {np.mean(R['v35_w1']):.3f} (>= 0.85)", np.mean(R["v35_w1"]) >= 0.85),
                 ("T2", f"v3.5 mean {g35.mean():.2%} vs v3.3 {g33.mean():.2%}", g35.mean() < g33.mean()),
                 ("T3", f"v3.5 mean {g35.mean():.2%} vs old {go.mean():.2%}", g35.mean() < go.mean()),
                 ("T4", f"v3.5 worst {g35.max():.1%} vs old {go.max():.1%}", g35.max() < go.max()),
                 ("T5", f"v3.5 p90 {p90nr(g35):.1%} vs old {p90nr(go):.1%}", p90nr(g35) < p90nr(go)),
                 ("C1", f"check mean {c.mean():.2%} (< 0.5%)", c.mean() < 0.005),
                 ("C2", f"check exact {np.mean(R['check_v35_ex']):.3f} (>= 0.90)", np.mean(R["check_v35_ex"]) >= 0.90),
                 ("C3", f"check worst {c.max():.1%} (<= 25%)", c.max() <= 0.25)]
        for h, txt, ok in tests:
            v[f"{h} {pl}"] = bool(ok); print(f"  {h} {pl}: {txt}: {'HOLDS' if ok else 'FAILS'}")
    for pl in ("sa", "rr_tour"):
        R = S[(pl, "all")]
        if not R["v35_rg"]: continue
        g35, g34 = np.array(R["v35_rg"]), np.array(R["v34_rg"])
        tests = [("S1", f"v3.5 within-one {np.mean(R['v35_w1']):.3f} (>= 0.85)", np.mean(R["v35_w1"]) >= 0.85),
                 ("S2", f"p90 v3.5 {p90nr(g35):.1%} vs v3.4 {p90nr(g34):.1%}", p90nr(g35) <= p90nr(g34)),
                 ("S3", f"worst v3.5 {g35.max():.1%} vs v3.4 {g34.max():.1%}", g35.max() <= g34.max())]
        for h, txt, ok in tests:
            v[f"{h} {pl}"] = bool(ok); print(f"  {h} {pl}: {txt}: {'HOLDS' if ok else 'FAILS'}")
    if any(unswept.values()): print("WARNING: a rule or check size was not swept; its regret is NaN and excluded above")
    print("\nSUMMARY " + "  ".join(f"{h} {'HOLDS' if ok else 'FAILS'}" for h, ok in v.items()))
    print(f"{sum(v.values())} of {len(v)} verdicts hold")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["seedscan", "predict", "run", "evaluate"])
    ap.add_argument("out", nargs="*"); ap.add_argument("--sha"); ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.mode in ("run", "evaluate"):
        if len(a.out) != 1: sys.exit("give one output CSV")
        a.out = a.out[0]
    {"seedscan": lambda: seedscan(a.out or ["."]), "predict": predict, "run": lambda: run(a), "evaluate": lambda: evaluate(a)}[a.mode]()

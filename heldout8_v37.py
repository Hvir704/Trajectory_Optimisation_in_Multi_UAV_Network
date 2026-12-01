"""heldout8_v37.py -- eighth registered held-out test: v3.7 (theory_v37.py) for Gao et al. (gzz_rev).

WHAT IS TESTED. v3.7 sizes Gao's fleet from Gao's own offline plan (planned round trips, flown one per sortie) instead of
v3.6's 2-opt tour with a one-sortie case. Diagnosed on test 7's data (seen; THEORY_V3.md section 17) and checked on the
retrospective Gao data (seeds 1-12, 216 instances; seen). Thresholds below were fixed from that data before any test-8 run.

FRESH FIELDS: seeds 151-155. Seeds 148-199 appear in none of the 364 CSVs available to the predicting machine (the
repository on branch tvt at 4a69495, the results_v2 archive, the test-7 results); seed 150 was used for two timing runs
on 1 Dec and is therefore excluded. DESIGN: the 18 cells of test 7 (clustered, ring, core x 1.5 / 3 MJ x M = 50, 100,
200) x 5 seeds = 90 instances, T_mis = 12 h, L = 12.6 km, planner gzz_rev only. Sweep range, extension rule, regret and
p90 (nearest rank) exactly as in test 7. Run on the Linux sandbox (2 processes); test 7 ran on the Ryzen.

REGISTERED HYPOTHESES (10 verdicts), gzz_rev, all 90 instances unless stated:
  K1  v3.7 mean regret < v3.6 mean regret.
  K2  v3.7 within-one >= v3.6 within-one.
  K3  v3.7 p90 regret < v3.6 p90 regret.
  K4  v3.7 worst regret < v3.6 worst regret.
  K5  v3.7 mean regret < old (l) mean regret.
  K6  local check on v3.7's candidates: mean regret < local check on v3.6's candidates.
  K7  local check on v3.7's candidates: mean < 1% and worst <= 25% (one verdict, both must hold).
  K8  3 MJ clustered + ring instances (30): v3.7 mean regret < v3.6 mean regret (the regime the diagnosis targets).
  K9  no family worse: in each of clustered, ring, core, v3.7 mean regret <= v3.6 mean regret (one verdict).
  K10 v3.7 within-one >= THRESH_W1.
Evaluation refuses to give verdicts unless every instance has rows, every sweep is finished (extension rule) and every
predicted or checked size was flown.

REGISTRATION: `predict` writes heldout8_predictions.csv and prints a MANIFEST sha256 (LF-normalised) over MANIFEST;
publish it (hash-only commit on branch tvt) before `run`; `run` refuses to start if a manifest file differs.

usage:
  python heldout8_v37.py predict [--procs 2]
  python heldout8_v37.py run results_v2/heldout8_v37.csv --sha <manifest sha256> [--procs 2]
  python heldout8_v37.py evaluate results_v2/heldout8_v37.csv
"""
import sys, os, csv, math, hashlib, argparse, itertools, collections, time
import numpy as np
from multiprocessing import Pool
from theory_v3 import field, old_rule, surrogate_rule
import theory_v34, theory_v36, theory_v37
import localcheck
from exante_rc import exante
from run_grid import one, k_range, FIELDS, SIM_VERSION

CELLS = [(lay, M, E) for lay in ("paper", "ring", "core") for E in (1.5e6, 3e6) for M in (50, 100, 200)]
SEEDS = list(range(151, 156))
PL = "gzz_rev"
L = 12600.0; TH = 43200.0; PRED = "heldout8_predictions.csv"
THRESH_W1 = 0.85   # retrospective (seeds 1-12, 215 instances, seen): v3.7 0.940, v3.6 0.809; test 7 3 MJ clustered+ring (48, seen): 0.958
MANIFEST = [PRED, "heldout8_v37.py", "theory_v37.py", "theory_v36.py", "theory_v35.py", "localcheck.py", "theory_v34.py",
            "theory_v3.py", "rr_planner.py", "cyclic_sched.py", "gzz_planner.py"]


def manifest_sha():
    h = hashlib.sha256()
    for f in MANIFEST:
        h.update(hashlib.sha256(open(f, "rb").read().replace(b"\r\n", b"\n")).hexdigest().encode() + b"  " + f.encode() + b"\n")
    return h.hexdigest()


def instance(cell):
    (lay, M, E), s = cell
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    kr = k_range(lay, M, E, s, L); K0 = min(kr)
    rc, Pb, _ = exante(p, r, np.full(M, p.lam_bits), F.pos, K0)
    key = (lay, M, L, s)
    old = old_rule(p, r, rc, Pb)
    v33, _ = surrogate_rule(p, F, rc, Pb, key=key, gray="exclude")
    K6, j6, c6 = theory_v36.rule(p, F, rc, Pb, PL, s, key=key)
    K7, j7, c7 = theory_v37.rule(p, F, rc, Pb, PL, s, key=key)
    d = dict(layout=lay, M=int(M), Emax=float(E), L=float(L), seed=int(s), K0=int(K0), old=int(old), v33=int(v33),
             v36=int(K6), v36j=int(j6), v36c2="" if c6 is None else int(c6), v37=int(K7), v37j=int(j7), v37c2="" if c7 is None else int(c7))
    sizes = [K0, old, v33, K6, K7] + localcheck.check_set(K6, c6) + localcheck.check_set(K7, c7)
    U = (1 - p.rho) * E; kfl1 = math.floor(p.v * U / (2 * p.Pf * np.sort(r)[-2]))
    d["K_lo"] = int(max(1, min(sizes))); d["K_hi"] = int(max([max(kr), kfl1 + 2] + [q + 2 for q in sizes]))
    return d


def predict(a):
    if os.path.exists(PRED): sys.exit(f"{PRED} exists: predictions are made once (delete it only if nothing was registered)")
    if THRESH_W1 is None: sys.exit("THRESH_W1 is not set")
    cells = list(itertools.product(CELLS, SEEDS))
    with Pool(a.procs) as pool:
        rows = []
        for d in pool.imap(instance, cells):
            rows.append(d)
            print(f"{d['layout']} M={d['M']} E={d['Emax']/1e6} s={d['seed']}: old {d['old']} v3.6 {d['v36']} (c2 {d['v36c2']}) "
                  f"v3.7 {d['v37']} (c2 {d['v37c2']}) | sweep {d['K_lo']}-{d['K_hi']}", flush=True)
    with open(PRED, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} instances; v3.7 != v3.6: {sum(r['v37'] != r['v36'] for r in rows)}; sweep runs {sum(r['K_hi'] - r['K_lo'] + 1 for r in rows)}")
    print("MANIFEST sha256", manifest_sha())


def load_pred():
    return {(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])): r for r in csv.DictReader(open(PRED))}


def read_out(path):
    J = collections.defaultdict(dict)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        for r in csv.DictReader(open(path)):
            if r.get("sim_version") != SIM_VERSION: sys.exit(f"{path}: row with sim_version {r.get('sim_version')}")
            if int(r["seed"]) not in SEEDS or r["planner"] != PL: sys.exit(f"{path}: row with seed {r['seed']} / planner {r['planner']}")
            J[(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))][int(r["K"])] = r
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
            for k, pr in P.items():
                have = done.get(k, {})
                Ks = range(int(pr["K_lo"]), int(pr["K_hi"]) + 1) if (rnd == 0 or not have) else extension(have)
                jobs += [(k[0], k[1], k[2], K, k[3], "exclude", "launch", 0, 0.0, "prior", 0.0, PL, L, TH, 1200) for K in Ks if K not in have]
            if not jobs:
                print("ALL DONE: every sweep interior (or at K = 1) and extended", flush=True); return
            jobs.sort(key=lambda j: (-j[1], -j[3]))
            print(f"round {rnd}: {len(jobs)} runs", flush=True); t0 = time.time()
            for i, row in enumerate(pool.imap_unordered(one, jobs)):
                w.writerow(row); f.flush()
                if i % 20 == 0:
                    print(f"[{i+1}/{len(jobs)}] {row['layout']} M={row['M']} K={row['K']} s={row['seed']} ({time.time()-t0:.0f}s)", flush=True)


def p90nr(x):
    x = np.sort(np.asarray(x)); return float(x[max(0, math.ceil(0.9 * len(x)) - 1)])


def _c2(v): return None if v in ("", None) else int(v)


def evaluate(a):
    P = load_pred(); D = read_out(a.out)
    print(f"manifest sha256 {manifest_sha()}")
    bad = [k for k in P if k not in D]; ext = [k for k in P if k in D and extension(D[k])]; T = []
    for k, pr in P.items():
        if k not in D: continue
        Jv = {K: float(x["J"]) for K, x in D[k].items()}; am = min(Jv, key=Jv.get)
        rules = {"old": int(pr["old"]), "v36": int(pr["v36"]), "v37": int(pr["v37"])}
        checks = {"chk36": localcheck.check_set(rules["v36"], _c2(pr["v36c2"])), "chk37": localcheck.check_set(rules["v37"], _c2(pr["v37c2"]))}
        need = set(rules.values()) | set(checks["chk36"]) | set(checks["chk37"])
        if need - set(Jv): bad.append(k); continue
        rg = lambda K: Jv[K] / Jv[am] - 1
        T.append(dict(fam=k[0], E=k[2], opt=am, **{f"{n}_rg": rg(K) for n, K in rules.items()},
                      **{f"{n}_w1": abs(am - K) <= 1 for n, K in rules.items()}, **{n: min(rg(q) for q in c) for n, c in checks.items()}))
    if bad or ext:
        print(f"INCOMPLETE RUN - no verdicts: {len(bad)} instances missing rows or sizes, {len(ext)} sweeps not finished"); sys.exit(1)
    import pandas as pd
    t = pd.DataFrame(T)
    for nm, g in [("all", t)] + list(t.groupby("fam")):
        print(f"  {nm:5s} n={len(g):3d} | " + " | ".join(f"{n}: w1 {g[n+'_w1'].mean():.3f} mean {g[n+'_rg'].mean():.2%} p90 {p90nr(g[n+'_rg']):.1%} "
                                                    f"max {g[n+'_rg'].max():.1%}" for n in ("old", "v36", "v37"))
              + f" | check v3.6 {g.chk36.mean():.2%} (max {g.chk36.max():.1%}) v3.7 {g.chk37.mean():.2%} (max {g.chk37.max():.1%})")
    s = t[(t.E == 3e6) & t.fam.isin(["paper", "ring"])]
    v = [("K1", f"v3.7 mean {t.v37_rg.mean():.2%} vs v3.6 {t.v36_rg.mean():.2%}", t.v37_rg.mean() < t.v36_rg.mean()),
         ("K2", f"v3.7 within-one {t.v37_w1.mean():.3f} vs v3.6 {t.v36_w1.mean():.3f} (>=)", t.v37_w1.mean() >= t.v36_w1.mean()),
         ("K3", f"v3.7 p90 {p90nr(t.v37_rg):.1%} vs v3.6 {p90nr(t.v36_rg):.1%}", p90nr(t.v37_rg) < p90nr(t.v36_rg)),
         ("K4", f"v3.7 worst {t.v37_rg.max():.1%} vs v3.6 {t.v36_rg.max():.1%}", t.v37_rg.max() < t.v36_rg.max()),
         ("K5", f"v3.7 mean {t.v37_rg.mean():.2%} vs old {t.old_rg.mean():.2%}", t.v37_rg.mean() < t.old_rg.mean()),
         ("K6", f"check v3.7 mean {t.chk37.mean():.2%} vs check v3.6 {t.chk36.mean():.2%}", t.chk37.mean() < t.chk36.mean()),
         ("K7", f"check v3.7 mean {t.chk37.mean():.2%} (< 1%) and worst {t.chk37.max():.1%} (<= 25%)", t.chk37.mean() < 0.01 and t.chk37.max() <= 0.25),
         ("K8", f"3 MJ clustered+ring (n={len(s)}): v3.7 mean {s.v37_rg.mean():.2%} vs v3.6 {s.v36_rg.mean():.2%}", s.v37_rg.mean() < s.v36_rg.mean()),
         ("K9", "per family v3.7 <= v3.6 mean: " + ", ".join(f"{f} {g.v37_rg.mean():.2%} vs {g.v36_rg.mean():.2%}" for f, g in t.groupby("fam")),
          all(g.v37_rg.mean() <= g.v36_rg.mean() for f, g in t.groupby("fam"))),
         ("K10", f"v3.7 within-one {t.v37_w1.mean():.3f} (>= {THRESH_W1})", t.v37_w1.mean() >= THRESH_W1)]
    print("\nREGISTERED HYPOTHESES")
    for h, txt, ok in v: print(f"  {h}: {txt}: {'HOLDS' if ok else 'FAILS'}")
    print(f"\n{sum(bool(x[2]) for x in v)} of {len(v)} verdicts hold")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["predict", "run", "evaluate"])
    ap.add_argument("out", nargs="*"); ap.add_argument("--sha"); ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    if a.mode in ("run", "evaluate"):
        if len(a.out) != 1: sys.exit("give one output CSV")
        a.out = a.out[0]
    {"predict": lambda: predict(a), "run": lambda: run(a), "evaluate": lambda: evaluate(a)}[a.mode]()

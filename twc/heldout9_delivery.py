"""TWC held-out test 9: the weak-backhaul branch of Corollary 1 (the optimal split returns to the access-heavy end as
the backhaul becomes useless) and the carry-law prediction that separability degrades there. Protocol:
twc/HELDOUT9_DELIVERY.md.
  python twc/heldout9_delivery.py count
  python twc/heldout9_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout9_delivery.py score
"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [201, 202, 203, 204, 205]   # in no CSV blob of any branch (scan of 251 blobs, 2 Dec); clear of the main chat's ranges
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GAS = [1e9]; GBS = [1e4, 1e5, 1e6, 1e7]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
ENVS = ["fs"]
RUNS = os.path.join(HERE, "heldout9_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout9_delivery_score.txt")
RULE = os.path.join(HERE, "heldout9_delivery_rule.csv")


def c1_of(Wt, beta, ga): Wa = beta * Wt; return Wa * math.log2(1 + ga / Wa)


def c1_groups():
    g = {}
    for ga in GAS:
        for Wt in WTS:
            for b in BETAS:
                Wb = (1 - b) * Wt
                g.setdefault(round(c1_of(Wt, b, ga), 1), set()).update(
                    (round(Wb, 1), round(10 * math.log10(gb / Wb), 3), env) for gb in GBS for env in ENVS)
    return {k: sorted(v) for k, v in g.items()}


def jobs(extra=None):
    out = []
    for pl in PLANNERS:
        for C1, bhs in sorted(c1_groups().items()):
            for lay, M, E in CELLS:
                for s in SEEDS:
                    ks = KGRID[(lay, M)] if extra is None else extra.get((pl, lay, M, s), [])
                    for K in ks: out.append((pl, lay, M, E, K, s, C1, tuple(bhs)))
    return out


def load_runs():
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS, newline="")):
        inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for ga in GAS:
            for Wt in WTS:
                for b in BETAS:
                    if abs(c1_of(Wt, b, ga) - C1) / C1 > 1e-6: continue
                    if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                    elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                        gb = float(10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]))))
                        sim[inst + (ga, Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
    return sim, col


def edges():
    sim, _ = load_runs(); extra = {}
    for (pl, lay, M, s, ga, Wt, gb, env), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    import numpy as np
    from theory_v3 import field
    import split_rule_v2 as sr
    sim, col = load_runs(); Mcell = {(l, M): E for l, M, E in CELLS}; fc = {}
    lines = [f"TWC held-out test 9 (seeds {SEEDS}; g_a {GAS}; g_b {GBS}; W_t {WTS}; backhaul {ENVS})"]; detail = []; rows = []
    kc = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            _, lay, M, s, ga, Wt, gb, env = key
            if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
            c = col[key[:6]]; q = min(cu, key=cu.get); best = cu[q]
            if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, Mcell[(lay, M)], 12600.0, s)
            p, F = fc[(lay, M, s)]; K0 = kc(c, 0.9)
            bA, _ = sr.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], BETAS); KA = kc(c, bA)
            r = dict(gb=gb, Wt=Wt, bstar=q[0], A=cu[(bA, KA)] / best - 1, tvt=cu[(0.9, K0)] / best - 1,
                     sep=cu[(q[0], kc(c, q[0]))] / best - 1)
            out.append(r); rows.append([pl, lay, M, s, ga, Wt, gb, env, K0, round(c[(0.9, K0)], 1), bA, KA, q[0], q[1]])
            detail.append(f"{key}: sim {q} | rule ({bA}, {KA}) {r['A'] * 100:+.1f}% | TVT {r['tvt'] * 100:+.1f}% | sep {r['sep'] * 100:+.1f}%")
        if not out: continue
        at = lambda f, g: float(np.mean([x[f] for x in out if x["gb"] == g]))
        b4, b7 = at("bstar", 1e4), at("bstar", 1e7); t4, t7 = at("tvt", 1e4), at("tvt", 1e7); s4, s7 = at("sep", 1e4), at("sep", 1e7)
        mA = float(np.mean([x["A"] for x in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"W1 mean beta* at g_b 1e4 ({b4:.3f}) minus at 1e7 ({b7:.3f}) = {b4 - b7:+.3f} (pass >= +0.10): {'PASS' if b4 - b7 >= 0.10 else 'FAIL'}",
                  f"W2 TVT-style regret at 1e4 ({t4 * 100:+.1f}%) <= half of that at 1e7 ({t7 * 100:+.1f}%): {'PASS' if t4 <= 0.5 * t7 else 'FAIL'}",
                  f"W3 separability regret at 1e4 ({s4 * 100:+.2f}%) > at 1e7 ({s7 * 100:+.2f}%): {'PASS' if s4 > s7 else 'FAIL'}",
                  f"W4 split rule v2 mean regret over the test {mA * 100:+.1f}% (pass <= 3%): {'PASS' if mA <= 0.03 else 'FAIL'}"]
        for g in GBS:
            for Wt in WTS:
                o = [x for x in out if x["gb"] == g and x["Wt"] == Wt]
                if o: lines.append(f"   g_b {g:.0e}, W_t {Wt / 1e3:.0f} kHz ({len(o)}): mean beta* {np.mean([x['bstar'] for x in o]):.3f}, "
                                   f"rule {np.mean([x['A'] for x in o]) * 100:+.1f}%, TVT {np.mean([x['tvt'] for x in o]) * 100:+.1f}%, "
                                   f"sep {np.mean([x['sep'] for x in o]) * 100:+.2f}%")
    with open(RULE, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "seed", "ga", "Wt", "gb", "env", "K0", "J0", "beta_A", "K_A",
                                        "beta_star", "K_star"]); w.writerows(rows)
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "count":
        print(len(jobs()), "jobs;", len(c1_groups()), "access rates")
    elif mode == "run":
        import delivery_runner as dr
        dr.run_all(jobs(), RUNS, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            dr.run_all(jobs(ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "score":
        score()

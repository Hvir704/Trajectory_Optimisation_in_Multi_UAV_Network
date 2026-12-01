"""TWC held-out test 7: closed-form split rule v2 (split_rule_v2.py: RBM delay, sensor link budget as a parameter)
against fixed splits, across link budgets. Protocol: twc/HELDOUT7_DELIVERY.md.
  python twc/heldout7_delivery.py count
  python twc/heldout7_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout7_delivery.py score
"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [181, 182, 183, 184, 185]   # in no CSV blob of any branch (scan of 247 blobs, 1 Dec); clear of the main chat's ranges
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GAS = [1e7, 1e8, 1e9]; GBS = [1e7, 1e8, 1e9, 1e10]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
ENVS = ["fs", "urban"]
RUNS = os.path.join(HERE, "heldout7_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout7_delivery_score.txt")
RULE = os.path.join(HERE, "heldout7_delivery_rule.csv")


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
    lines = [f"TWC held-out test 7 (seeds {SEEDS}; g_a {GAS}; g_b {GBS}; W_t {WTS}; backhaul {ENVS})"]; detail = []; rows = []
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
            r = dict(env=env, A=cu[(bA, KA)] / best - 1, f5=cu[(0.5, kc(c, 0.5))] / best - 1,
                     f7=cu[(0.7, kc(c, 0.7))] / best - 1, tvt=cu[(0.9, K0)] / best - 1,
                     sep=cu[(q[0], kc(c, q[0]))] / best - 1, hit=bA == q[0])
            out.append(r); rows.append([pl, lay, M, s, ga, Wt, gb, env, K0, round(c[(0.9, K0)], 1), bA, KA, q[0], q[1]])
            detail.append(f"{key}: sim {q} | rule ({bA}, {KA}) {r['A'] * 100:+.1f}% | fixed 0.5 {r['f5'] * 100:+.1f}% | "
                          f"fixed 0.7 {r['f7'] * 100:+.1f}% | TVT {r['tvt'] * 100:+.1f}% | sep {r['sep'] * 100:+.1f}%")
        if not out: continue
        m = lambda f, o=out: float(np.mean([x[f] for x in o])); mx = lambda f: float(np.max([x[f] for x in out]))
        d5 = float(np.mean([x["f5"] - x["A"] for x in out])); d7 = float(np.mean([x["f7"] - x["A"] for x in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"V1 split rule v2 mean regret {m('A') * 100:+.1f}% (pass <= 3%): {'PASS' if m('A') <= 0.03 else 'FAIL'}",
                  f"V2 fixed 0.5 minus rule {d5 * 100:+.2f} points (pass >= 2.0): {'PASS' if d5 >= 0.02 else 'FAIL'}",
                  f"V3 fixed 0.7 minus rule {d7 * 100:+.2f} points (pass >= 0.5): {'PASS' if d7 >= 0.005 else 'FAIL'}",
                  f"V4 rule max {mx('A') * 100:+.1f}% below both fixed maxima ({mx('f5') * 100:+.1f}%, {mx('f7') * 100:+.1f}%): "
                  f"{'PASS' if mx('A') < min(mx('f5'), mx('f7')) else 'FAIL'}",
                  f"V5 TVT-style (0.9) mean regret {m('tvt') * 100:+.1f}% (pass >= 10%): {'PASS' if m('tvt') >= 0.10 else 'FAIL'}",
                  f"V6 separability mean {m('sep') * 100:+.1f}% (pass <= 2%): {'PASS' if m('sep') <= 0.02 else 'FAIL'}",
                  f"   secondary: fixed 0.5 {m('f5') * 100:+.1f}%, fixed 0.7 {m('f7') * 100:+.1f}%, TVT max {mx('tvt') * 100:+.1f}%, "
                  f"sep max {mx('sep') * 100:+.1f}%, beta_A = beta* {m('hit') * 100:.0f}%"]
        for env in ENVS:
            o = [x for x in out if x["env"] == env]
            if o: lines.append(f"   {env}: rule {m('A', o) * 100:+.1f}%, fixed 0.5 {m('f5', o) * 100:+.1f}%, fixed 0.7 "
                               f"{m('f7', o) * 100:+.1f}%, TVT {m('tvt', o) * 100:+.1f}% ({len(o)})")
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

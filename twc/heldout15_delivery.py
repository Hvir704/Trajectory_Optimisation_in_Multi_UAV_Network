"""TWC held-out test 15: split rule v6 (split_rule_v6.py) on the measured Chicago layout with free-space and urban backhaul
(test 13's design, new seeds), against v5 (Algorithm 1) and v2 (basic rule). Protocol: twc/HELDOUT15_DELIVERY.md.
  python twc/heldout15_delivery.py count
  python twc/heldout15_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout15_delivery.py score"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [231, 232, 233, 234, 235]   # in no CSV blob of any branch (scan of all refs, 6 Dec); clear of the main chat's ranges
LAY = "real:chicago_aot"
# inventories: the TVT test's rule E_k = (k + 0.5)(2 Pf r_max + v Ph B/R)/(v (1 - rho)), k = 4, 8, 16 (3.46, 6.53, 12.67 MJ)
CELLS = [(LAY, 93, 3.46e6), (LAY, 93, 6.53e6), (LAY, 93, 12.67e6)]
KGRID = {3.46e6: list(range(1, 10)), 6.53e6: list(range(2, 14)), 12.67e6: list(range(6, 21)) + [22, 24, 26]}
WTS = [2e5, 1e6]; GAS = [1e7, 1e8, 1e9]; GBS = [1e6, 1e7, 1e8, 1e10]; BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ENVS = ["fs", "urban"]
RUNS = os.path.join(HERE, "heldout15_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout15_delivery_score.txt")
RULE = os.path.join(HERE, "heldout15_delivery_rule.csv")


def side():
    import json
    return float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"])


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
                    ks = KGRID[E] if extra is None else extra.get((pl, lay, M, E, s), [])
                    for K in ks: out.append((pl, lay, M, E, K, s, C1, tuple(bhs)))
    return out


def load_runs():
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS, newline="")):
        inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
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
    for (pl, lay, M, E, s, ga, Wt, gb, env), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, E, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    import numpy as np
    from theory_v3 import field
    import split_rule_v6 as r6, split_rule_v5 as r5, split_rule_v2 as r2
    sim, col = load_runs(); L = side(); fc = {}
    lines = [f"TWC held-out test 15, Chicago (seeds {SEEDS}; g_a {GAS}; g_b {GBS}; W_t {WTS}; beta grid {BETAS}; backhaul {ENVS})"]
    detail = []; rows = []
    kc = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            _, lay, M, E, s, ga, Wt, gb, env = key
            if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
            c = col[key[:7]]; q = min(cu, key=cu.get); best = cu[q]
            if (E, s) not in fc: fc[(E, s)] = field(lay, M, E, L, s)
            p, F = fc[(E, s)]; K0 = kc(c, 0.9); J0 = c[(0.9, K0)]
            coll_at = lambda b: {k: c[(b, k)] for bb, k in c if bb == b and (b, k) in cu}
            b6, k6 = r6.rule_v6(p, F, Wt, ga, gb, env, BETAS, coll_at)
            b5, k5 = r5.rule_v5(p, F, Wt, ga, gb, env, K0, J0, BETAS, coll_at)
            b2, _ = r2.beta_analytic(p, F, Wt, ga, gb, env, K0, J0, BETAS); k2 = kc(c, b2)
            fx = {b: cu[(b, kc(c, b))] / best - 1 for b in BETAS}
            r = dict(env=env, gb=gb, v6=cu[(b6, k6)] / best - 1, v5=cu[(b5, k5)] / best - 1, v2=cu[(b2, k2)] / best - 1,
                     tvt=cu[(0.9, K0)] / best - 1, fx=fx)
            out.append(r); rows.append([pl, lay, M, E, s, ga, Wt, gb, env, K0, round(J0, 1), b6, k6, b5, k5, b2, k2, q[0], q[1]])
            detail.append(f"{key}: sim {q} | v6 ({b6}, {k6}) {r['v6'] * 100:+.1f}% | v5 ({b5}, {k5}) {r['v5'] * 100:+.1f}% | "
                          f"v2 ({b2}, {k2}) {r['v2'] * 100:+.1f}% | TVT {r['tvt'] * 100:+.1f}%")
        if not out: continue
        m = lambda f, o=out: float(np.mean([x[f] for x in o])); mx = lambda f: float(np.max([x[f] for x in out]))
        urb = [x for x in out if x["env"] == "urban"]; weak = [x for x in out if x["gb"] <= 1e7]
        d56 = m("v5") - m("v6"); d56u = m("v5", urb) - m("v6", urb); d56w = m("v5", weak) - m("v6", weak)
        bfix = min(BETAS, key=lambda b: np.mean([x["fx"][b] for x in out])); fbest = float(np.mean([x["fx"][bfix] for x in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"V1 rule v6 mean regret (10-point grid) {m('v6') * 100:+.2f}% (pass <= 2%): {'PASS' if m('v6') <= 0.02 else 'FAIL'}",
                  f"V2 v5 minus v6, all: {d56 * 100:+.2f} points (pass >= 0.5): {'PASS' if d56 >= 0.005 else 'FAIL'}",
                  f"V3 v5 minus v6, urban backhaul: {d56u * 100:+.2f} points (pass >= 0.3): {'PASS' if d56u >= 0.003 else 'FAIL'}",
                  f"V4 v5 minus v6 at g_b <= 1e7: {d56w * 100:+.2f} points (pass >= 0): {'PASS' if d56w >= 0 else 'FAIL'}",
                  f"V5 v6 max {mx('v6') * 100:+.1f}% below v5 max {mx('v5') * 100:+.1f}%: {'PASS' if mx('v6') < mx('v5') else 'FAIL'}",
                  f"V6 TVT-style (0.9) mean regret {m('tvt') * 100:+.1f}% (pass >= 10%): {'PASS' if m('tvt') >= 0.10 else 'FAIL'}",
                  f"   secondary: v5 {m('v5') * 100:+.2f}% (max {mx('v5') * 100:.1f}), v2 {m('v2') * 100:+.2f}% (max {mx('v2') * 100:.1f}), best fixed split {bfix} "
                  f"{fbest * 100:+.2f}%, TVT max {mx('tvt') * 100:+.1f}%"]
        for env in ENVS:
            for g in GBS:
                o = [x for x in out if x["env"] == env and x["gb"] == g]
                if o: lines.append(f"   {env} g_b {g:.0e} ({len(o)}): v6 {m('v6', o) * 100:+.2f}%, v5 {m('v5', o) * 100:+.2f}%, "
                                   f"v2 {m('v2', o) * 100:+.2f}%, TVT {m('tvt', o) * 100:+.1f}%")
    with open(RULE, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "K0", "J0", "beta_v6", "K_v6",
                                        "beta_v5", "K_v5", "beta_v2", "K_v2", "beta_star", "K_star"]); w.writerows(rows)
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "count":
        print(len(jobs()), "jobs;", len(c1_groups()), "access rates")
    elif mode == "run":
        import delivery_runner_real as dr
        dr.run_all(jobs(), RUNS, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            dr.run_all(jobs(ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "score":
        score()

"""TWC held-out test 11: split rule v4 (split_rule_v4.py: corrected delay model, delivery-aware fleet size) against v2
on a 10-point split grid, with full- and half-duplex backhaul. Protocol: twc/HELDOUT11_DELIVERY.md.
  python twc/heldout11_delivery.py count
  python twc/heldout11_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout11_delivery.py score
"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [211, 212, 213, 214, 215]   # in no CSV blob of any branch (scan 3 Dec); clear of the main chat's ranges
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GAS = [1e8, 1e9]; GBS = [1e4, 1e6, 1e8, 1e10]
BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]      # 10-point grid
BETAS6 = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]                          # the 6-point grid of tests 3-10
ENVS = ["fs"]
RUNS = os.path.join(HERE, "heldout11_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout11_delivery_score.txt")
RULE = os.path.join(HERE, "heldout11_delivery_rule.csv")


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


def load_runs(mode="relay"):
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS, newline="")):
        inst = (r["planner"], r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for ga in GAS:
            for Wt in WTS:
                for b in BETAS:
                    if abs(c1_of(Wt, b, ga) - C1) / C1 > 1e-6: continue
                    if r["mode"] == "collect": col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
                    elif r["mode"] == mode and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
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
    import split_rule_v4 as r4, split_rule_v2 as r2
    sim, col = load_runs("relay"); hd, _ = load_runs("relay_hd"); Mcell = {(l, M): E for l, M, E in CELLS}; fc = {}
    lines = [f"TWC held-out test 11 (seeds {SEEDS}; g_a {GAS}; g_b {GBS}; W_t {WTS}; beta grid {BETAS}; full and half duplex)"]
    detail = []; rows = []
    kc = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            _, lay, M, s, ga, Wt, gb, env = key
            if len({b for b, _ in cu}) < len(BETAS) or key not in hd: detail.append(f"incomplete {key}"); continue
            c = col[key[:6]]; ch = hd[key]; best = min(cu.values()); bestH = min(ch.values())
            best6 = min(v for (b, k), v in cu.items() if b in BETAS6)
            if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, Mcell[(lay, M)], 12600.0, s)
            p, F = fc[(lay, M, s)]; K0 = kc(c, 0.9)
            coll_at = lambda b: {k: c[(b, k)] for bb, k in c if bb == b and (b, k) in cu}
            b4, k4 = r4.rule_v4(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], BETAS, coll_at)
            b2, _ = r2.beta_analytic(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], BETAS); k2 = kc(c, b2)
            q = min(cu, key=cu.get)
            r = dict(gb=gb, v4=cu[(b4, k4)] / best - 1, v2=cu[(b2, k2)] / best - 1, tvt=cu[(0.9, K0)] / best - 1,
                     grid=best6 / best - 1, v4hd=ch[(b4, k4)] / bestH - 1, tvthd=ch[(0.9, K0)] / bestH - 1)
            out.append(r); rows.append([pl, lay, M, s, ga, Wt, gb, env, K0, round(c[(0.9, K0)], 1), b4, k4, b2, k2, q[0], q[1]])
            detail.append(f"{key}: sim {q} | v4 ({b4}, {k4}) {r['v4'] * 100:+.1f}% | v2 ({b2}, {k2}) {r['v2'] * 100:+.1f}% | "
                          f"TVT {r['tvt'] * 100:+.1f}% | 6-grid {r['grid'] * 100:+.2f}% | HD: v4 {r['v4hd'] * 100:+.1f}%, TVT {r['tvthd'] * 100:+.1f}%")
        if not out: continue
        m = lambda f, o=out: float(np.mean([x[f] for x in o])); mx = lambda f: float(np.max([x[f] for x in out]))
        weak = [x for x in out if x["gb"] <= 1e6]; strong = [x for x in out if x["gb"] >= 1e8]
        dw = m("v2", weak) - m("v4", weak); ds = m("v2", strong) - m("v4", strong)
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"Y1 rule v4 mean regret (10-point grid) {m('v4') * 100:+.2f}% (pass <= 2.5%): {'PASS' if m('v4') <= 0.025 else 'FAIL'}",
                  f"Y2 v2 minus v4 at g_b <= 1e6: {dw * 100:+.2f} points (pass >= 1.0): {'PASS' if dw >= 0.01 else 'FAIL'}",
                  f"Y3 v2 minus v4 at g_b >= 1e8: {ds * 100:+.2f} points (pass >= -0.3): {'PASS' if ds >= -0.003 else 'FAIL'}",
                  f"Y4 v4 max {mx('v4') * 100:+.1f}% below v2 max {mx('v2') * 100:+.1f}%: {'PASS' if mx('v4') < mx('v2') else 'FAIL'}",
                  f"Y5 6-point-grid optimum above the 10-point optimum, mean {m('grid') * 100:+.2f}% (pass <= 2%): {'PASS' if m('grid') <= 0.02 else 'FAIL'}",
                  f"Y6 half duplex: TVT-style {m('tvthd') * 100:+.1f}% (>= 10%) and v4 {m('v4hd') * 100:+.2f}% (<= 3%): "
                  f"{'PASS' if m('tvthd') >= 0.10 and m('v4hd') <= 0.03 else 'FAIL'}",
                  f"   secondary: v2 {m('v2') * 100:+.2f}%, TVT-style (full duplex) {m('tvt') * 100:+.1f}%, max 6-grid {mx('grid') * 100:+.1f}%"]
        for g in GBS:
            o = [x for x in out if x["gb"] == g]
            if o: lines.append(f"   g_b {g:.0e} ({len(o)}): v4 {m('v4', o) * 100:+.2f}%, v2 {m('v2', o) * 100:+.2f}%, TVT {m('tvt', o) * 100:+.1f}%, "
                               f"6-grid {m('grid', o) * 100:+.2f}%, HD v4 {m('v4hd', o) * 100:+.2f}%")
    with open(RULE, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "seed", "ga", "Wt", "gb", "env", "K0", "J0", "beta_v4", "K_v4",
                                        "beta_v2", "K_v2", "beta_star", "K_star"]); w.writerows(rows)
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "count":
        print(len(jobs()), "jobs;", len(c1_groups()), "access rates")
    elif mode == "run":
        import delivery_runner_hd as dr
        dr.run_all(jobs(), RUNS, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            dr.run_all(jobs(ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "score":
        score()

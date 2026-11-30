"""TWC held-out test 6: the analytical split rule (twc/split_rule.py) on suburban and dense-urban backhaul,
C4 and cluster patrol. Protocol: twc/HELDOUT6_DELIVERY.md.
  python twc/heldout6_delivery.py predict
  python twc/heldout6_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout6_delivery.py score
"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [126, 127, 128, 129, 150]   # in no CSV blob of any branch; outside the main chat's 130-137 and 140-147
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GBS = [1e7, 1e8]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; GA = 1e9
ENVS = ["suburban", "dense"]
PRED = os.path.join(HERE, "heldout6_delivery_predictions.csv")
SURF = os.path.join(HERE, "heldout6_delivery_surface.csv")
RUNS = os.path.join(HERE, "heldout6_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout6_delivery_score.txt")
ANALYTIC = os.path.join(HERE, "heldout6_delivery_analytic.csv")


def c1_of(Wt, beta): Wa = beta * Wt; return Wa * math.log2(1 + GA / Wa)


def bh_of(Wt, beta):
    Wb = (1 - beta) * Wt
    return [(round(Wb, 1), round(10 * math.log10(gb / Wb), 3), env) for env in ENVS for gb in GBS]


def c1_groups():
    g = {}
    for Wt in WTS:
        for b in BETAS: g.setdefault(round(c1_of(Wt, b), 1), []).extend(bh_of(Wt, b))
    return g


def predict():
    """Surrogate surface for the replication verdicts Q3/Q4 (D2 and D3). The analytical rule needs the simulated
    collection optimum at beta = 0.9 and is computed at scoring time by the frozen split_rule.py."""
    from theory_v3 import field
    from surrogate_c4_ovf import c4_curve_ovf
    from surrogate_delivery import relay_term
    surf = []
    for pl in PLANNERS:
        for lay, M, E in CELLS:
            for s in SEEDS:
                p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
                for Wt in WTS:
                    for b in BETAS:
                        C1 = c1_of(Wt, b); Wb = (1 - b) * Wt
                        cu = c4_curve_ovf(p, F, "fixed", C1, 100.0, planner=pl, key=key)
                        for K in KGRID[(lay, M)]:
                            if K not in cu: continue
                            J, strand, cf = cu[K]; Js = J if strand == 0 else J / (1 + strand)
                            for env in ENVS:
                                for gb in GBS:
                                    surf.append((pl, lay, M, E, s, Wt, gb, env, b, K, J,
                                                 J + relay_term(p, F, K, C1, cf, Js, Wb, gb, env)))
            print(pl, lay, M, flush=True)
    with open(SURF, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "Emax", "seed", "Wt", "gb", "env", "beta", "K",
                                        "J_collect_hat", "J_hat"])
        for r in surf: w.writerow(list(r[:10]) + [round(r[10], 1), round(r[11], 1)])
    best = {}
    for r in surf:
        k = r[:8]
        if k not in best or r[11] < best[k][11]: best[k] = r
    with open(PRED, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "Emax", "seed", "Wt", "gb", "env", "beta_hat", "K_hat"])
        for k in sorted(best): r = best[k]; w.writerow(list(r[:8]) + [r[8], r[9]])
    print("wrote", PRED)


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
        for Wt in WTS:
            for b in BETAS:
                if abs(c1_of(Wt, b) - C1) / C1 > 1e-6: continue
                if r["mode"] == "collect": col[inst + (Wt,)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - b) * Wt) < 1:
                    gb = round(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]), -5)
                    sim[inst + (Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
    return sim, col


def edges():
    sim, _ = load_runs(); extra = {}
    for (pl, lay, M, s, Wt, gb, env), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    import numpy as np
    from theory_v3 import field
    import split_rule as sr
    sim, col = load_runs(); pred = {}
    for r in csv.DictReader(open(PRED, newline="")):
        pred[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]), r["env"])] = \
            (float(r["beta_hat"]), int(r["K_hat"]))
    Mcell = {(l, M): E for l, M, E in CELLS}; fcache = {}
    lines = [f"TWC held-out test 6 (seeds {SEEDS}, backhaul {ENVS})"]; detail = []; arows = []
    argk = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            _, lay, M, s, Wt, gb, env = key
            if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
            q = min(cu, key=cu.get); Jmin = cu[q]; c = col[key[:5]]; ph = pred.get(key)
            if ph is None: detail.append(f"no prediction {key}"); continue
            if ph not in cu: detail.append(f"prediction not simulated {key} {ph}"); continue
            if (lay, M, s) not in fcache: fcache[(lay, M, s)] = field(lay, M, Mcell[(lay, M)], 12600.0, s)
            p, F = fcache[(lay, M, s)]; K0 = argk(c, 0.9)
            bA, _ = sr.beta_analytic(p, F, Wt, gb, env, K0, c[(0.9, K0)], BETAS); KA = argk(c, bA)
            arows.append([pl, lay, M, s, Wt, gb, env, K0, round(c[(0.9, K0)], 1), bA, KA, q[0], q[1]])
            r = dict(env=env, tvt=cu[(0.9, K0)] / Jmin - 1, sep=cu[(q[0], argk(c, q[0]))] / Jmin - 1,
                     d2=cu[(ph[0], argk(c, ph[0]))] / Jmin - 1, d3=cu[ph] / Jmin - 1, A=cu[(bA, KA)] / Jmin - 1,
                     inter=BETAS[0] < q[0] < BETAS[-1], hit=(bA == q[0]))
            out.append(r)
            detail.append(f"{key}: sim {q} | analytic ({bA}, {KA}) {r['A'] * 100:+.1f}% | pred {ph} | D2 {r['d2'] * 100:+.1f}% "
                          f"| D3 {r['d3'] * 100:+.1f}% | TVT {r['tvt'] * 100:+.1f}% | sep {r['sep'] * 100:+.1f}%")
        if not out: continue
        m = lambda f, o=out: float(np.mean([x[f] for x in o])); mx = lambda f: float(np.max([x[f] for x in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"A  analytical split rule (beta_A, K by simulated collection age) mean {m('A') * 100:+.1f}% "
                  f"(pass <= 4%): {'PASS' if m('A') <= 0.04 else 'FAIL'}",
                  f"Q1 TVT-style regret mean {m('tvt') * 100:+.1f}% (pass >= 10%): {'PASS' if m('tvt') >= 0.10 else 'FAIL'}",
                  f"Q2 interior beta* {m('inter') * 100:.0f}% (pass >= 75%): {'PASS' if m('inter') >= 0.75 else 'FAIL'}",
                  f"Q3 D2 (surrogate beta_hat, K by simulated collection age) mean {m('d2') * 100:+.1f}% "
                  f"(pass <= 4%): {'PASS' if m('d2') <= 0.04 else 'FAIL'}",
                  f"Q4 D3 (surrogate beta_hat, K_hat) mean {m('d3') * 100:+.1f}% (pass <= 8%): {'PASS' if m('d3') <= 0.08 else 'FAIL'}",
                  f"Q5 separability mean {m('sep') * 100:+.1f}% (pass <= 2%): {'PASS' if m('sep') <= 0.02 else 'FAIL'}",
                  f"   secondary: max A {mx('A') * 100:+.1f}%, D2 {mx('d2') * 100:+.1f}%, D3 {mx('d3') * 100:+.1f}%, "
                  f"TVT {mx('tvt') * 100:+.1f}%, sep {mx('sep') * 100:+.1f}%; beta_A = beta* {m('hit') * 100:.0f}%; "
                  f"mean(A - D2) {float(np.mean([x['A'] - x['d2'] for x in out])) * 100:+.2f} points"]
        for env in ENVS:
            o = [x for x in out if x["env"] == env]
            if o: lines.append(f"   {env}: A {m('A', o) * 100:+.1f}%, D2 {m('d2', o) * 100:+.1f}%, TVT {m('tvt', o) * 100:+.1f}%, "
                               f"sep {m('sep', o) * 100:+.1f}% ({len(o)})")
    with open(ANALYTIC, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "seed", "Wt", "gb", "env", "K0", "J0", "beta_A", "K_A",
                                        "beta_star", "K_star"]); w.writerows(arows)
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    import delivery_runner as dr
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "predict": predict()
    elif mode == "run":
        dr.run_all(jobs(), RUNS, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            dr.run_all(jobs(ex), RUNS, procs)
        print("RUN COMPLETE", flush=True)
    elif mode == "score": score()

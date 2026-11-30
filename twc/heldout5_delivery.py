"""TWC held-out test 5: urban backhaul, three planners (C4, cluster patrol, SA), split-rule transfer to SA.
Protocol: twc/HELDOUT5_DELIVERY.md.
  python twc/heldout5_delivery.py predict
  python twc/heldout5_delivery.py run --procs N      (spawn-safe; resumable; registered edge extension)
  python twc/heldout5_delivery.py score
"""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

PLANNERS = ["cyc", "cluster_patrol", "sa"]
SURR_PLANNERS = ["cyc", "cluster_patrol"]          # SA takes C4's beta_hat
SEEDS = [120, 121, 122, 124, 125]   # 123 is in kstar_out/eval_table_split.csv (old experiment), so skipped
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
SA_CELLS = [c for c in CELLS if not (c[0] == "core" and c[1] == 200)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 19)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GBS = [1e7, 1e8]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; GA = 1e9; ENV = "urban"
PRED = os.path.join(HERE, "heldout5_delivery_predictions.csv")
SURF = os.path.join(HERE, "heldout5_delivery_surface.csv")
RUNS = os.path.join(HERE, "heldout5_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout5_delivery_score.txt")


def c1_of(Wt, beta): Wa = beta * Wt; return Wa * math.log2(1 + GA / Wa)


def bh_of(Wt, beta):
    Wb = (1 - beta) * Wt
    return [(round(Wb, 1), round(10 * math.log10(gb / Wb), 3), ENV) for gb in GBS]


def c1_groups():
    g = {}
    for Wt in WTS:
        for b in BETAS: g.setdefault(round(c1_of(Wt, b), 1), []).extend(bh_of(Wt, b))
    return g


def predict():
    from theory_v3 import field
    from surrogate_c4_ovf import c4_curve_ovf
    from surrogate_delivery import relay_term
    surf = []
    for pl in SURR_PLANNERS:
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
                            for gb in GBS:
                                surf.append((pl, lay, M, E, s, Wt, gb, b, K, J, J + relay_term(p, F, K, C1, cf, Js, Wb, gb, ENV)))
            print(pl, lay, M, flush=True)
    with open(SURF, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "Emax", "seed", "Wt", "gb", "beta", "K", "J_collect_hat", "J_hat"])
        for r in surf: w.writerow(list(r[:9]) + [round(r[9], 1), round(r[10], 1)])
    best = {}
    for r in surf:
        k = r[:7]
        if k not in best or r[10] < best[k][10]: best[k] = r
    with open(PRED, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["planner", "layout", "M", "Emax", "seed", "Wt", "gb", "beta_hat", "K_hat"])
        for k in sorted(best):
            r = best[k]; w.writerow(list(r[:7]) + [r[7], r[8]])
            if r[0] == "cyc" and (r[1], r[2], r[3]) in SA_CELLS:      # SA: C4's beta_hat, no K_hat (K by collection age)
                w.writerow(["sa"] + list(r[1:7]) + [r[7], ""])
    print("wrote", PRED)


def jobs(extra=None):
    out = []
    for pl in PLANNERS:
        cells = SA_CELLS if pl == "sa" else CELLS
        for C1, bhs in sorted(c1_groups().items()):
            for lay, M, E in cells:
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
                    sim[inst + (Wt, gb)][(b, K)] = float(r["J_del"])
    return sim, col


def edges():
    sim, _ = load_runs(); extra = {}
    for (pl, lay, M, s, Wt, gb), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    import numpy as np
    sim, col = load_runs(); pred = {}
    for r in csv.DictReader(open(PRED, newline="")):
        pred[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))] = \
            (float(r["beta_hat"]), int(r["K_hat"]) if r["K_hat"] else None)
    lines = [f"TWC held-out test 5 (seeds {SEEDS[0]}-{SEEDS[-1]}, backhaul {ENV})"]; detail = []
    argk = lambda c, b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
            q = min(cu, key=cu.get); Jmin = cu[q]; c = col[key[:5]]; ph = pred.get(key)
            if ph is None: detail.append(f"no prediction {key}"); continue
            r = dict(tvt=cu[(0.9, argk(c, 0.9))] / Jmin - 1, sep=cu[(q[0], argk(c, q[0]))] / Jmin - 1,
                     d2=cu[(ph[0], argk(c, ph[0]))] / Jmin - 1, inter=BETAS[0] < q[0] < BETAS[-1])
            if ph[1] is not None:
                if (ph[0], ph[1]) not in cu: detail.append(f"prediction not simulated {key} {ph}"); continue
                r["d3"] = cu[ph] / Jmin - 1
            out.append(r)
            detail.append(f"{key}: sim {q} | pred {ph} | D2 {r['d2'] * 100:+.1f}% | TVT {r['tvt'] * 100:+.1f}% | sep {r['sep'] * 100:+.1f}%"
                          + (f" | D3 {r['d3'] * 100:+.1f}%" if "d3" in r else ""))
        if not out: continue
        m = lambda f: float(np.mean([o[f] for o in out])); mx = lambda f: float(np.max([o[f] for o in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"Q1 TVT-style regret mean {m('tvt') * 100:+.1f}% (pass >= 10%): {'PASS' if m('tvt') >= 0.10 else 'FAIL'}",
                  f"Q2 interior beta* {m('inter') * 100:.0f}% (pass >= 75%): {'PASS' if m('inter') >= 0.75 else 'FAIL'}",
                  f"Q3 D2 (beta_hat{' from C4' if pl == 'sa' else ''}, K by simulated collection age) mean {m('d2') * 100:+.1f}% "
                  f"(pass <= 4%): {'PASS' if m('d2') <= 0.04 else 'FAIL'}"]
        if pl != "sa":
            lines.append(f"Q4 D3 (surrogate beta_hat, K_hat) mean {m('d3') * 100:+.1f}% (pass <= 8%): {'PASS' if m('d3') <= 0.08 else 'FAIL'}")
        lines += [f"Q5 separability mean {m('sep') * 100:+.1f}% (pass <= 2%): {'PASS' if m('sep') <= 0.02 else 'FAIL'}",
                  f"   max: TVT {mx('tvt') * 100:+.1f}%, D2 {mx('d2') * 100:+.1f}%, sep {mx('sep') * 100:+.1f}%"
                  + (f", D3 {mx('d3') * 100:+.1f}%" if pl != "sa" else "")]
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

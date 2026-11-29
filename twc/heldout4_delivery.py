"""TWC held-out test 4: band split + fleet size under age at the ground station, two planners (C4, cluster patrol),
K-robust design rule. Protocol: twc/HELDOUT4_DELIVERY.md. Modes: predict | run [--procs 2] | score
Shares the model of test 3 (heldout3_delivery.py is imported read-only for constants and the band functions)."""
import csv, os, subprocess, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import heldout3_delivery as h3

PLANNERS = ["cyc", "cluster_patrol"]
SEEDS = [115, 116, 117, 118, 119]
CELLS = h3.CELLS
KGRID = dict(h3.KGRID); KGRID[("core", 100)] = list(range(2, 19))
WTS, GBS, BETAS = h3.WTS, h3.GBS, h3.BETAS
c1_of, bh_of = h3.c1_of, h3.bh_of
PRED = os.path.join(HERE, "heldout4_delivery_predictions.csv")
SURF = os.path.join(HERE, "heldout4_delivery_surface.csv")
RUNS = os.path.join(HERE, "heldout4_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout4_delivery_score.txt")


def predict():
    from theory_v3 import field
    from surrogate_c4_ovf import c4_curve_ovf
    from surrogate_delivery import relay_term
    surf = []
    for pl in PLANNERS:
        for lay, M, E in CELLS:
            for s in SEEDS:
                p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
                for Wt in WTS:
                    for beta in BETAS:
                        C1 = c1_of(Wt, beta); Wb = (1 - beta) * Wt
                        cu = c4_curve_ovf(p, F, "fixed", C1, 100.0, planner=pl, key=key)
                        for K in KGRID[(lay, M)]:
                            if K not in cu: continue
                            J, strand, cf = cu[K]
                            Js = J if strand == 0 else J / (1 + strand)
                            for gb in GBS:
                                surf.append((pl, lay, M, E, s, Wt, gb, beta, K, J,
                                             J + relay_term(p, F, K, C1, cf, Js, Wb, gb)))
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
        for k in sorted(best): r = best[k]; w.writerow(list(r[:7]) + [r[7], r[8]])
    print("wrote", PRED)


def c1_groups():
    """unique access rate C1 -> list of backhaul configs of every (Wt, beta) with that C1"""
    g = {}
    for Wt in WTS:
        for beta in BETAS:
            C1 = round(c1_of(Wt, beta), 1)
            g.setdefault(C1, []).extend(bh_of(Wt, beta))
    return g


def run_jobs(extra=None, procs=2):
    for pl in PLANNERS:
        for C1, bhs in sorted(c1_groups().items()):
            bh = ",".join(f"{a}:{b}:{c}" for a, b, c in bhs)
            for lay, M, E in CELLS:
                groups = defaultdict(list)
                if extra is None: groups[tuple(KGRID[(lay, M)])] = SEEDS
                else:
                    for s in SEEDS:
                        ks = extra.get((pl, lay, M, s))
                        if ks: groups[tuple(ks)].append(s)
                for ks, ss in groups.items():
                    cmd = [sys.executable, os.path.join(HERE, "probe7_sim.py"), RUNS, "--cells", f"{lay}:{M}:{E}",
                           "--seeds", ",".join(map(str, ss)), "--K", *map(str, ks), "--C1", f"{C1:.1f}", "--bh", bh,
                           "--procs", str(procs), "--planner", pl]
                    print(pl, " ".join(cmd[4:12]), flush=True)
                    subprocess.run(cmd, check=True, cwd=ROOT)


def load_runs():
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS)):
        pl = r.get("planner") or "cyc"
        inst = (pl, r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for Wt in WTS:
            for beta in BETAS:
                if abs(c1_of(Wt, beta) - C1) / C1 > 1e-6: continue
                if r["mode"] == "collect": col[inst + (Wt,)][(beta, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - beta) * Wt) < 1:
                    gb = round(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]), -5)
                    sim[inst + (Wt, gb)][(beta, K)] = float(r["J_del"])
    return sim, col


def edges():
    """extension per (planner, layout, M, seed): any (Wt, gb) optimum on the top (or bottom > 1) K of its sweep"""
    sim, _ = load_runs(); extra = {}
    for (pl, lay, M, s, Wt, gb), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu}); add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((pl, lay, M, s), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    sim, col = load_runs()
    pred = {}
    for r in csv.DictReader(open(PRED)):
        pred[(r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))] = \
            (float(r["beta_hat"]), int(r["K_hat"]))
    lines = [f"TWC held-out test 4 (seeds {SEEDS[0]}-{SEEDS[-1]})"]; detail = []
    for pl in PLANNERS:
        out = []
        for key, cu in sorted(sim.items()):
            if key[0] != pl: continue
            if len({b for b, _ in cu}) < len(BETAS): detail.append(f"incomplete {key}"); continue
            q = min(cu, key=cu.get); Jmin = cu[q]; c = col[key[:5]]
            k9 = min(sorted(k for b, k in c if b == 0.9), key=lambda k: c[(0.9, k)])
            ks = min(sorted(k for b, k in c if b == q[0]), key=lambda k: c[(q[0], k)])
            ph = pred.get(key)
            if ph is None or ph not in cu: detail.append(f"no prediction or not simulated {key} {ph}"); continue
            kd2 = min(sorted(k for b, k in c if b == ph[0]), key=lambda k: c[(ph[0], k)])
            r = dict(tvt=cu[(0.9, k9)] / Jmin - 1, sep=cu[(q[0], ks)] / Jmin - 1, d2=cu[(ph[0], kd2)] / Jmin - 1,
                     d3=cu[ph] / Jmin - 1, inter=BETAS[0] < q[0] < BETAS[-1])
            out.append(r)
            detail.append(f"{key}: sim {q} | D3 {ph} {r['d3'] * 100:+.1f}% | D2 ({ph[0]}, {kd2}) {r['d2'] * 100:+.1f}% | "
                          f"TVT (0.9, {k9}) {r['tvt'] * 100:+.1f}% | sep {r['sep'] * 100:+.1f}%")
        if not out: continue
        m = lambda f: float(np.mean([o[f] for o in out]))
        mx = lambda f: float(np.max([o[f] for o in out]))
        lines += [f"== planner {pl}: {len(out)} instance-configs",
                  f"Q1 TVT-style regret mean {m('tvt') * 100:+.1f}% (pass >= 10%): {'PASS' if m('tvt') >= 0.10 else 'FAIL'}",
                  f"Q2 interior beta* {m('inter') * 100:.0f}% (pass >= 75%): {'PASS' if m('inter') >= 0.75 else 'FAIL'}",
                  f"Q3 D2 (beta_hat, K by simulated collection age) mean {m('d2') * 100:+.1f}% (pass <= 4%): "
                  f"{'PASS' if m('d2') <= 0.04 else 'FAIL'}",
                  f"Q4 D3 (surrogate beta_hat, K_hat) mean {m('d3') * 100:+.1f}% (pass <= 8%): {'PASS' if m('d3') <= 0.08 else 'FAIL'}",
                  f"Q5 separability mean {m('sep') * 100:+.1f}% (pass <= 2%): {'PASS' if m('sep') <= 0.02 else 'FAIL'}",
                  f"   max: TVT {mx('tvt') * 100:+.1f}%, D2 {mx('d2') * 100:+.1f}%, D3 {mx('d3') * 100:+.1f}%, sep {mx('sep') * 100:+.1f}%"]
    open(SCORE, "w").write("\n".join(lines + [""] + detail) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "predict": predict()
    elif mode == "run":
        run_jobs(None, procs)
        for _ in range(2):
            ex = edges(); print("edge extension:", ex, flush=True)
            if not ex: break
            run_jobs(ex, procs)
    elif mode == "score": score()

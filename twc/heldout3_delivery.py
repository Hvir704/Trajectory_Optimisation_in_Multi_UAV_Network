"""TWC held-out test 3: fleet size and access/backhaul band split under age at the ground station (C4).
Protocol: twc/HELDOUT3_DELIVERY.md. Modes:
  python twc/heldout3_delivery.py predict          -> twc/heldout3_delivery_predictions.csv (+ _surface.csv)
  python twc/heldout3_delivery.py run [--procs 2]  -> twc/heldout3_delivery_runs.csv (resumable; edge extension)
  python twc/heldout3_delivery.py score            -> twc/heldout3_delivery_score.txt
"""
import csv, math, os, subprocess, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)

SEEDS = [110, 111, 112, 113, 114]
CELLS = [("paper", 100, 1.5e6), ("ring", 100, 1.5e6), ("core", 100, 1.5e6),
         ("paper", 200, 3e6), ("ring", 200, 3e6), ("core", 200, 3e6)]
KGRID = {("paper", 100): list(range(2, 9)), ("ring", 100): list(range(1, 9)), ("core", 100): list(range(2, 15)),
         ("paper", 200): list(range(4, 15)), ("ring", 200): list(range(3, 13)),
         ("core", 200): [4, 6, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 24, 28, 32]}
WTS = [2e5, 1e6]; GBS = [1e7, 1e8]; BETAS = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]; GA = 1e9
PRED = os.path.join(HERE, "heldout3_delivery_predictions.csv")
SURF = os.path.join(HERE, "heldout3_delivery_surface.csv")
RUNS = os.path.join(HERE, "heldout3_delivery_runs.csv")
SCORE = os.path.join(HERE, "heldout3_delivery_score.txt")


def c1_of(Wt, beta): Wa = beta * Wt; return Wa * math.log2(1 + GA / Wa)


def bh_of(Wt, beta):
    Wb = (1 - beta) * Wt
    return [(round(Wb, 1), round(10 * math.log10(gb / Wb), 3), "fs") for gb in GBS]


def predict():
    from theory_v3 import field
    from surrogate_c4_ovf import c4_curve_ovf
    from surrogate_delivery import relay_term
    surf = []
    for lay, M, E in CELLS:
        for s in SEEDS:
            p, F = field(lay, M, E, 12600.0, s); key = (lay, M, E, 12600.0, s)
            for Wt in WTS:
                for beta in BETAS:
                    C1 = c1_of(Wt, beta); Wb = (1 - beta) * Wt
                    cu = c4_curve_ovf(p, F, "fixed", C1, 100.0, key=key)
                    for K in KGRID[(lay, M)]:
                        if K not in cu: continue
                        J, strand, cf = cu[K]
                        Js = J if strand == 0 else J / (1 + strand)
                        for gb in GBS:
                            surf.append((lay, M, E, s, Wt, gb, beta, K, J, J + relay_term(p, F, K, C1, cf, Js, Wb, gb)))
            print(lay, M, s, flush=True)
    with open(SURF, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["layout", "M", "Emax", "seed", "Wt", "gb", "beta", "K", "J_collect_hat", "J_hat"])
        for r in surf: w.writerow(list(r[:8]) + [round(r[8], 1), round(r[9], 1)])
    best = {}
    for r in surf:
        k = r[:6]
        if k not in best or r[9] < best[k][9]: best[k] = r
    with open(PRED, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["layout", "M", "Emax", "seed", "Wt", "gb", "beta_hat", "K_hat"])
        for k in sorted(best): r = best[k]; w.writerow(list(r[:6]) + [r[6], r[7]])
    print("wrote", PRED)


def run_jobs(extra=None, procs=2):
    """extra: {(lay, M, seed, Wt): [K, ...]} additional K for every beta of that total band (edge extension)."""
    for Wt in WTS:
        for beta in BETAS:
            C1 = c1_of(Wt, beta); bh = ",".join(f"{a}:{b}:{c}" for a, b, c in bh_of(Wt, beta))
            for lay, M, E in CELLS:
                groups = defaultdict(list)
                if extra is None:
                    groups[tuple(KGRID[(lay, M)])] = SEEDS
                else:
                    for s in SEEDS:
                        ks = extra.get((lay, M, s, Wt))
                        if ks: groups[tuple(ks)].append(s)
                for ks, ss in groups.items():
                    cmd = [sys.executable, os.path.join(HERE, "probe7_sim.py"), RUNS, "--cells", f"{lay}:{M}:{E}",
                           "--seeds", ",".join(map(str, ss)), "--K", *map(str, ks), "--C1", f"{C1:.1f}", "--bh", bh,
                           "--procs", str(procs)]
                    print(" ".join(cmd[2:]), flush=True)
                    subprocess.run(cmd, check=True, cwd=ROOT)


def load_runs():
    sim = defaultdict(dict); col = defaultdict(dict)
    for r in csv.DictReader(open(RUNS)):
        inst = (r["layout"], int(r["M"]), int(r["seed"])); K = int(r["K"]); C1 = float(r["C1"])
        for Wt in WTS:
            for beta in BETAS:
                if abs(c1_of(Wt, beta) - C1) / C1 > 1e-6: continue
                if r["mode"] == "collect": col[inst + (Wt,)][(beta, K)] = float(r["J_del"])
                elif r["mode"] == "relay" and abs(float(r["Wb"]) - (1 - beta) * Wt) < 1:
                    gb = round(10 ** (float(r["snr1km_db"]) / 10) * float(r["Wb"]), -5)
                    sim[inst + (Wt, gb)][(beta, K)] = float(r["J_del"])
    return sim, col


def edges():
    sim, _ = load_runs(); extra = {}
    for (lay, M, s, Wt, gb), cu in sim.items():
        q = min(cu, key=cu.get); ks = sorted({k for _, k in cu})
        add = []
        if q[1] == ks[-1]: add += [ks[-1] + 2, ks[-1] + 4]
        if q[1] == ks[0] and ks[0] > 1: add += [ks[0] - 1]
        if add: extra.setdefault((lay, M, s, Wt), set()).update(add)
    return {k: sorted(v) for k, v in extra.items()}


def score():
    sim, col = load_runs()
    pred = {}
    for r in csv.DictReader(open(PRED)):
        pred[(r["layout"], int(r["M"]), int(r["seed"]), float(r["Wt"]), float(r["gb"]))] = (float(r["beta_hat"]), int(r["K_hat"]))
    out = []; L = []
    per = defaultdict(list)
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < len(BETAS): L.append(f"incomplete {key}"); continue
        q = min(cu, key=cu.get); Jmin = cu[q]
        c = col[key[:4]]
        # TVT-style: all band but 0.1 to access (beta = 0.9), K by simulated collection age at that beta
        k9 = min((k for b, k in c if b == 0.9), key=lambda k: c[(0.9, k)])
        r_tvt = cu[(0.9, k9)] / Jmin - 1
        # separability: beta*, K by simulated collection age at beta*
        ks = min((k for b, k in c if b == q[0]), key=lambda k: c[(q[0], k)])
        r_sep = cu[(q[0], ks)] / Jmin - 1
        ph = pred.get(key)
        if ph is None or ph not in cu: L.append(f"no prediction or not simulated {key} {ph}"); continue
        r_sur = cu[ph] / Jmin - 1
        interior = BETAS[0] < q[0] < BETAS[-1]
        out.append((r_tvt, r_sep, r_sur, interior, ph[0] == q[0], abs(ph[1] - q[1]) <= 1))
        per[(key[3], key[4])].append((r_tvt, r_sur))
        L.append(f"{key}: sim (beta {q[0]}, K {q[1]}) | surrogate {ph} regret {r_sur * 100:+.1f}% | TVT-style (0.9, {k9}) "
                 f"{r_tvt * 100:+.1f}% | beta*, collection K {ks}: {r_sep * 100:+.1f}%")
    a = np.array([o[:3] for o in out]); n = len(out)
    P1 = a[:, 0].mean(); P2 = np.mean([o[3] for o in out]); P3 = a[:, 2].mean(); P5 = a[:, 1].mean()
    lines = [f"TWC held-out test 3 (seeds {SEEDS[0]}-{SEEDS[-1]}): {n} instance-configs scored",
             f"P1 TVT-style design regret, mean {P1 * 100:+.1f}% (pass >= 10%): {'PASS' if P1 >= 0.10 else 'FAIL'}",
             f"P2 interior beta*: {P2 * 100:.0f}% (pass >= 75%): {'PASS' if P2 >= 0.75 else 'FAIL'}",
             f"P3 surrogate design regret, mean {P3 * 100:+.1f}% (pass <= 8%): {'PASS' if P3 <= 0.08 else 'FAIL'}",
             f"P4 surrogate mean <= 0.5 x TVT-style mean ({P3 * 100:.1f}% vs {P1 * 100:.1f}%): {'PASS' if P3 <= 0.5 * P1 else 'FAIL'}",
             f"P5 separability (beta*, K by collection age) regret, mean {P5 * 100:+.1f}% (pass <= 2%): {'PASS' if P5 <= 0.02 else 'FAIL'}",
             f"S1 TVT-style: median {np.median(a[:, 0]) * 100:+.1f}%, p90 {np.percentile(a[:, 0], 90) * 100:+.1f}%, max {a[:, 0].max() * 100:+.1f}%",
             f"S2 surrogate: median {np.median(a[:, 2]) * 100:+.1f}%, p90 {np.percentile(a[:, 2], 90) * 100:+.1f}%, max {a[:, 2].max() * 100:+.1f}%; "
             f"beta_hat = beta* {np.mean([o[4] for o in out]) * 100:.0f}%; K_hat within one {np.mean([o[5] for o in out]) * 100:.0f}%",
             "S3 per (Wt, gb): " + "  ".join(f"{k[0] / 1e3:.0f}k/{k[1]:.0e}: TVT {np.mean([x[0] for x in v]) * 100:+.1f}% sur "
                                            f"{np.mean([x[1] for x in v]) * 100:+.1f}%" for k, v in sorted(per.items())),
             ""] + L
    open(SCORE, "w").write("\n".join(lines) + "\n"); print("\n".join(lines[:10]))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if mode == "predict": predict()
    elif mode == "run":
        run_jobs(None, procs)
        for _ in range(2):                    # registered edge extension, at most twice
            ex = edges()
            print("edge extension:", ex, flush=True)
            if not ex: break
            run_jobs(ex, procs)
    elif mode == "score": score()

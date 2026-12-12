"""Independent recompute of test 17's A1, A2 and V3 (HELDOUT17_SIM2.md) with its own loader; it does not import
heldout17_sim2.py or heldout16_baselines.py. S1-S6 under each simulator are recomputed by verify_heldout16.py on the two
runs files (verify_heldout17{a,b}_{sim1,sim2}.txt), so V1 and V2 follow from those files.
V3, first half (regret under SIM2 of simulator 1's grid optimum) is recomputed here from the runs files alone;
second half (simulator 1's screen-10 choice) uses the choices file, whose screen-10 choices verify_heldout16 checks.
Usage: python twc/verify_heldout17.py a|b"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GA = {"a": [1e8, 1e9], "b": [1e7, 1e8, 1e9]}; WT = [2e5, 1e6]


def rows(path):
    out = {}
    for r in csv.DictReader(open(path, newline="")):
        k = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), round(float(r["C1"]), 1),
             r["mode"], r["Wb"], r["snr1km_db"], r["env"])
        if k in out: raise SystemExit(f"repeated row {k}")
        out[k] = float(r["J_del"])
    return out


def grid(R, part):
    """design question -> {(beta, K): J} for relay rows."""
    g = defaultdict(dict)
    for k, J in R.items():
        if k[7] != "relay": continue
        pl, lay, M, E, K, s, C1 = k[:7]; Wb = float(k[8]); snr = float(k[9])
        gb = 10 ** round(math.log10(10 ** (snr / 10) * Wb))
        for ga in GA[part]:
            for Wt in WT:
                for b in B:
                    Wa = b * Wt
                    if abs(Wa * math.log2(1 + ga / Wa) - C1) <= 1e-6 * C1 + 0.06 and abs((1 - b) * Wt - Wb) < 1:
                        g[(pl, lay, M, E, s, ga, Wt, gb, k[10])][(b, K)] = J
    return g


def main():
    part = sys.argv[1]
    R1 = rows(os.path.join(HERE, f"heldout17{part}_runs_sim1.csv")); R2 = rows(os.path.join(HERE, f"heldout17{part}_runs_sim2.csv"))
    L = [f"verify test 17{part}: rows sim1 {len(R1)}, SIM2 {len(R2)}, same keys {set(R1) == set(R2)}"]
    d = defaultdict(list)
    for k in R1:
        if k in R2: d[k[7]].append(R1[k] / R2[k] - 1)
    a1 = set(R1) == set(R2) and all(abs(x) <= 1e-9 for m in ("collect", "carry") for x in d[m])
    rr = np.abs(np.array(d["relay"]))
    L.append(f"A1 collect/carry max |diff| {max(abs(x) for m in ('collect', 'carry') for x in d[m]):.2e}: {'PASS' if a1 else 'FAIL'}")
    L.append(f"A2 relay max {100 * rr.max():.4f}%, median {100 * np.median(rr):.4f}%: {'PASS' if rr.max() <= 0.01 and np.median(rr) <= 0.001 else 'FAIL'}")
    G1, G2 = grid(R1, part), grid(R2, part)
    cho = {}
    for r in csv.DictReader(open(os.path.join(HERE, f"heldout17{part}_sim1_score16.txt.choices.csv"), newline="")):
        cho[(r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])] = r
    for pl in ("cyc", "cluster_patrol"):
        ro, rs = [], []
        for q, cu1 in G1.items():
            if q[0] != pl or len({b for b, _ in cu1}) < len(B): continue
            cu2 = G2[q]; best2 = min(cu2.values())
            x1 = min(cu1, key=lambda x: (cu1[x], x)); ro.append(cu2[x1] / best2 - 1)
            r = cho[q]; rs.append(cu2[(float(r["beta_screen10"]), int(r["K_screen10"]))] / best2 - 1)
            assert (float(r["beta_star"]), int(r["K_star"])) == x1, q
        ro, rs = np.array(ro), np.array(rs)
        ok = ro.mean() <= 0.001 and rs.mean() <= 0.003
        L.append(f"V3 {pl}: {len(ro)} questions; sim1 optimum under SIM2 mean {100 * ro.mean():.4f}% max {100 * ro.max():.3f}% "
                 f"exact {100 * np.mean(ro == 0):.1f}%; sim1 screen-10 under SIM2 mean {100 * rs.mean():.4f}% max {100 * rs.max():.3f}%: "
                 f"{'PASS' if ok else 'FAIL'}")
    out = "\n".join(L); print(out)
    open(os.path.join(HERE, f"verify_heldout17{part}.txt"), "w").write(out + "\n")


if __name__ == "__main__":
    main()

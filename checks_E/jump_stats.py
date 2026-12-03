"""Round E (E4-30, E4-42, E1-C3, E3-07): the jump of the territorial cycle (Remark 5) where a territory stops fitting
one sortie, on one named sample: every field of test 6 (heldout6_predictions.csv: 20 cells x seeds 130-137), both
starting partitions (k-means, angular sectors), every fleet size K = 2..60 at which the field still has two or more
sensors within full-buffer reach. For each territory with n >= 2 served sensors, the budget E_u is set to the switch
value E_sw = C_1 P*, where the one-sortie cycle C_1 = (2 r_e + D) / (v (1 - H)) exactly uses up one sortie, and the
budget-case closed form C = Lambda / (v (phi - H) + Lambda P* / (n E_sw)) is compared with C_1 (territories with
phi <= H at the switch are infeasible there and skipped). Also reported: the share of the jump explained by the
commute radius alone (r_e replaced by the mean radius rbar in the one-sortie cycle).
usage: python checks_E/jump_stats.py REPO [out.txt]"""
import sys, os, csv
REPO = sys.argv[1]; sys.path.insert(0, REPO); os.chdir(REPO)
import numpy as np
from theory_v3 import field
import theory_v35

cells = sorted({(r["layout"], int(r["M"]), float(r["Emax"]), float(r["L"]), int(r["seed"]))
                for r in csv.DictReader(open("heldout6_predictions.csv"))})
res = {}
for lay, M, E, L, s in cells:
    p, F = field(lay, M, E, L, s); r = np.linalg.norm(F.pos - p.home, axis=1); U = (1 - p.rho) * p.Emax
    for K in range(2, 61):
        keep = r <= p.v * (U / K - p.Ph * p.B_bits / p.R) / (2 * p.Pf)
        if keep.sum() < 2: break
        for kind in ("kmeans", "sector"):
            for order in theory_v35.partition(F.pos, p.home, K, kind):
                o = np.array([i for i in order if keep[i]], int)
                if len(o) < 2: continue
                P = F.pos[o]; D = float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())
                lam = D + float(np.linalg.norm(P[-1] - P[0])); n = len(o)
                H = n * p.lam_bits / p.R; Ps = p.Pf + (p.Ph - p.Pf) * H
                re = 0.5 * (r[o[0]] + r[o[-1]]); rb = r[o].mean()
                C1 = (2 * re + D) / p.v / (1 - H); Esw = C1 * Ps; phi = 1 - (2 * rb / p.v) * Ps / Esw
                if phi <= H: continue
                C = (lam / p.v) / (phi - H + lam * Ps / (p.v * Esw * n))
                res.setdefault(lay, []).append((C / C1, ((2 * rb + D) / p.v / (1 - H)) / C1, kind == 'kmeans', n, K))
out = []
allj = np.concatenate([np.array(v)[:, 0] for v in res.values()])
out.append(f"sample: test-6 fields ({len(cells)}), k-means and sector partitions, K = 2..60; territories with n >= 2 "
           f"and phi > H at the switch: {len(allj)}")
out.append(f"all: equal (|ratio-1| < 1e-9) {np.mean(np.abs(allj - 1) < 1e-9):.3f}  below 1 {np.mean(allj < 1 - 1e-9):.3f}  above 1 {np.mean(allj > 1 + 1e-9):.3f}")
out.append(f"all: up-share {np.mean(allj > 1):.3f}  down {np.sum(allj <= 1)}  min {allj.min():.3f}  median {np.median(allj):.3f}")
for lay in ("paper", "core", "ring"):
    a = np.array(res[lay])
    out.append(f"{lay:6s} n={len(a):6d} jump median {np.median(a[:, 0]):.3f} p10 {np.percentile(a[:, 0], 10):.3f} "
               f"p90 {np.percentile(a[:, 0], 90):.3f} up-share {np.mean(a[:, 0] > 1):.3f} | commute radius alone "
               f"median {np.median(a[:, 1]):.3f}")
out.append("territories with n_k >= 3 (for n_k = 2 the two cases coincide exactly):")
for lay in ("paper", "core", "ring"):
    a = np.array(res[lay]); a = a[a[:, 3] >= 3]
    out.append(f"  {lay:6s} n={len(a):6d} below 1: {np.mean(a[:, 0] < 1 - 1e-9):.4f} (min {a[:, 0].min():.3f}) equal: "
               f"{np.mean(np.abs(a[:, 0] - 1) < 1e-9):.4f} jump median {np.median(a[:, 0]):.3f} | commute radius alone "
               f"median {np.median(a[:, 1]):.3f}")
a = np.concatenate([np.array(v) for v in res.values()]); a3 = a[a[:, 3] >= 3]
out.append(f"  all    n={len(a3)} below 1: {np.mean(a3[:, 0] < 1 - 1e-9):.4f} ({int(np.sum(a3[:, 0] < 1 - 1e-9))}); n_k = 2: {int(np.sum(a[:, 3] == 2))} territories, max |ratio - 1| {np.abs(a[a[:, 3] == 2][:, 0] - 1).max():.2e}")
for kind_flag, kname in ((1, "kmeans"), (0, "sector")):
    a = np.concatenate([np.array(v) for v in res.values()]); a = a[a[:, 2] == kind_flag]
    out.append(f"{kname}: n={len(a)} up-share {np.mean(a[:, 0] > 1):.3f} median {np.median(a[:, 0]):.3f}")
a = np.concatenate([np.array(v) for v in res.values()])
for lo, hi in ((2, 4), (5, 9), (10, 10**9)):
    b = a[(a[:, 3] >= lo) & (a[:, 3] <= hi)]
    out.append(f"  n_k {lo}-{hi}: equal {np.mean(np.abs(b[:, 0] - 1) < 1e-9):.3f} below {np.mean(b[:, 0] < 1 - 1e-9):.3f} min {b[:, 0].min():.3f}")
    out.append(f"n_k {lo}-{hi if hi < 10**9 else 'max'}: territories {len(b)} up-share {np.mean(b[:, 0] > 1):.3f} median {np.median(b[:, 0]):.3f}")
print("\n".join(out))
if len(sys.argv) > 2: open(sys.argv[2], "w").write("\n".join(out) + "\n")

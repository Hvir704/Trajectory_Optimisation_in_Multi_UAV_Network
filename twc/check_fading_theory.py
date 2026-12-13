"""Post hoc checks (test-18 data and model; no new simulation) of the fading proposition and the interference corollary
(DELIVERY_THEORY 10z).
 1. Effective access rate C1_eff = (E_S[1/rbar(S)])^-1 against the nominal C1 over the 60 access bands of test 18, and
    the high-SNR form C1_eff ~ W_a mu (1 - v/mu^2), mu = log2 x + E[log2 G], v = (sigma_a / (10 log10 2))^2.
 2. Screen-10 with the effective-rate model against screen-10 with the nominal model: same grid point chosen?
 3. Interference coupling sum_k' mean H^2/(H^2 + d^2) (K-means territories) against the lattice form
    2 pi H^2 K ln(sqrt K) / area (area = bounding box of the sensors).
 4. Interference-to-noise ratio INR = pi H^2 ln K g_a Lambda / (area W_a C1) (K enters only through ln K) against the
    simulated increase of the collection age from world F to world FI at the same grid point.
 5. INR at the F-world optimum, and where the optimal fleet size changes from F to FI.
Usage: python twc/check_fading_theory.py   -> twc/check_fading_theory.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import channel_fade as cf
import theory_v35 as v35
import heldout18_fading as h18
from theory_v3 import field

L = ["Post hoc checks of the fading proposition and the interference corollary (check_fading_theory.py)."]
H = cf.H_UAV
# 1
Eg = float(np.mean(np.log2(cf.g_quantiles(cf.KA_DB)))); v = (cf.SIG_A / (10 * math.log10(2))) ** 2
rows = []
for ga in (1e7, 1e8, 1e9):
    for Wt in h18.PART["a"]["WTS"]:
        for b in h18.BETAS:
            Wa = b * Wt; x = ga / Wa; C1 = Wa * math.log2(1 + x); Ce = cf.c1_eff_F(Wa, ga); mu = math.log2(x) + Eg
            rows.append((x, Ce / C1, Wa * mu * (1 - v / mu ** 2) / Ce))
x = np.array([r[0] for r in rows]); rr = np.array([r[1] for r in rows]); ap = np.array([r[2] for r in rows])
L.append(f"1. C1_eff/C1 over {len(rows)} access bands (x = g_a/W_a from {x.min():.0f} to {x.max():.0f}): min {rr.min():.3f}, "
         f"median {np.median(rr):.3f}, max {rr.max():.3f}; E[log2 G] = {Eg:.4f} (K = {cf.KA_DB} dB), v = {v:.3f} bit^2")
for lo, hi in ((0, 100), (100, 1e3), (1e3, 1e4), (1e4, 1e7)):
    m = (x >= lo) & (x < hi)
    if m.any(): L.append(f"   x in [{lo:g}, {hi:g}): {m.sum()} bands, C1_eff/C1 {rr[m].min():.3f}-{rr[m].max():.3f}")
m = x >= 100
L.append(f"   high-SNR form / exact, x >= 100: {ap[m].min():.4f}-{ap[m].max():.4f}")
# 2
for part in "ab":
    R = list(csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_choices.csv"))))
    for W in ("F", "FI"):
        same = sum(r[f"{W}_screen10_eff_beta"] == r[f"{W}_screen10_nom_beta"] and r[f"{W}_screen10_eff_K"] == r[f"{W}_screen10_nom_K"] for r in R)
        L.append(f"2. part {part}, world {W}: screen-10 effective vs nominal model choose the same grid point in {same} of {len(R)}")
# 3, 4, 5
info = {}
for part, s in (("a", 248), ("b", 249)):
    for lay, M, E in h18.PART[part]["CELLS"]:
        p, F = field(lay, M, E, h18.side(lay), s); span = np.ptp(F.pos, axis=0); area = float(span[0] * span[1])
        info[lay] = (area, M * p.lam_bits)
        for K in sorted(set(h18.PART[part]["KGRID"][(lay, M, E)]) & {2, 4, 6, 8, 12, 18}):
            parts = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
            A = cf.interference_matrix(F.pos, parts)
            L.append(f"3. {lay} K={K}: coupling {A.sum(1).mean():.2e}, lattice form {2 * math.pi * H * H * K / area * math.log(math.sqrt(K)):.2e}")
inr = lambda lay, K, Wa, ga: math.pi * H * H * math.log(max(K, 2)) * ga * info[lay][1] / (info[lay][0] * Wa * Wa * math.log2(1 + ga / Wa))
D = defaultdict(dict)
for part in "ab":
    for r in csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_runs.csv"), newline="")):
        if r["mode"] != "collect" or r["world"] == "N": continue
        D[(part, r["planner"], r["layout"], int(r["K"]), float(r["Wa"]), float(r["ga"]))][r["world"]] = float(r["J_del"])
X = np.array([inr(k[2], k[3], k[4], k[5]) for k in D]); Y = np.array([d["FI"] / d["F"] - 1 for d in D.values()])
for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, 1e12)):
    m = (X >= lo) & (X < hi)
    if m.any():
        L.append(f"4. INR [{lo:g}, {hi:g}): {m.sum()} grid points; J_FI/J_F - 1 median {np.median(Y[m]):+.4f}, 90th pct "
                 f"{np.quantile(Y[m], .9):+.3f}, > 5% in {100 * np.mean(Y[m] > 0.05):.0f}%")
from scipy.stats import spearmanr
L.append(f"4. Spearman rank correlation INR vs J_FI/J_F: {spearmanr(X, Y).statistic:.3f} over {len(X)} grid points")
I = []; ch = []
for part in "ab":
    for r in csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_choices.csv"))):
        b = float(r["F_opt_beta"]); K = int(r["F_opt_K"])
        I.append(inr(r["layout"], K, b * float(r["Wt"]), float(r["ga"]))); ch.append(int(r["FI_opt_K"]) != K)
I = np.array(I); ch = np.array(ch)
L.append(f"5. INR at the F optimum: median {np.median(I):.3f}, 90th pct {np.quantile(I, .9):.3f}, max {I.max():.2f}; "
         f"< 0.3 in {100 * np.mean(I < 0.3):.0f}% of {len(I)}; optimal K changes from F to FI in {ch.sum()} questions, "
         f"INR there {', '.join(f'{v:.3f}' for v in sorted(I[ch]))}")
out = os.path.join(HERE, "check_fading_theory.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))

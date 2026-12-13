"""Independent recompute of test 18 (HELDOUT18_FADING.md) with its own loader; it does not import heldout18_fading.py.
From the runs file alone: the grid optimum of every design question in each world (N, F, FI), the regret of the
nominal-world optimum in F and FI (G4), coordinate descent from split 0.7 (G2), and the simulated penalties of the
delay-model check (G6). From the choices file: every reported choice is re-scored against the runs file (its regret
must equal J(choice)/J* - 1), which checks screen-10, Algorithm 1 and the DRL choices. BO-20 and random-40 are
randomised and are taken from the scorer (G3 uses the scorer's BO-20 mean). The verdicts are recomputed and compared
with the score file.
Usage: python twc/verify_heldout18.py a|b"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WT = [2e5, 1e6]
CHM = ["opt", "screen10_eff", "screen10_nom", "alg1_eff", "alg1_nom", "optN", "screen10_N", "coord", "drl0", "drl20"]


def load(path):
    rel = defaultdict(dict); col = defaultdict(dict); seen = set()
    for r in csv.DictReader(open(path, newline="")):
        k = (r["world"], r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]),
             round(float(r["Wa"]), 1), float(r["ga"]), r["mode"], r["Wb"], r["snr1km_db"], r["env"])
        if k in seen: raise SystemExit(f"repeated row {k}")
        seen.add(k)
        W, pl, lay, M, E, K, s, Wa, ga = k[:9]
        for Wt in WT:
            b = round(Wa / Wt, 4)
            if b not in B: continue
            inst = (pl, lay, M, E, s, ga, Wt)
            if r["mode"] == "collect":
                col[W][inst + ((b, K),)] = float(r["J_del"])
            elif r["mode"] == "relay":
                Wb = float(r["Wb"])
                if abs(Wb - (1 - b) * Wt) > 1: continue
                gb = 10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * Wb))
                rel[(W,) + inst + (float(gb), r["env"])][(b, K)] = float(r["J_del"])
    return rel, col


def coord(cu):
    kl = lambda b: sorted(k for bb, k in cu if bb == b); bl = lambda k: sorted(b for b, kk in cu if kk == k)
    b, k = 0.7, None
    for _ in range(50):
        k2 = min(kl(b), key=lambda x: (cu[(b, x)], x)); b2 = min(bl(k2), key=lambda x: (cu[(x, k2)], x))
        if (b2, k2) == (b, k): break
        b, k = b2, k2
    return b, k


def main(part):
    rel, col = load(os.path.join(HERE, f"heldout18{part}_runs.csv"))
    ch = list(csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_choices.csv"), newline="")))
    L = [f"Independent recompute of test 18{part} (verify_heldout18.py; own loader)."]
    bad = 0; reg = defaultdict(list); bo = defaultdict(list)
    for r in ch:
        q = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]),
             float(r["gb"]), r["env"])
        cuN = rel[("N",) + q]; qN = min(cuN, key=lambda x: (cuN[x], x))
        for W in ("N", "F", "FI"):
            cu = rel[(W,) + q]; best = min(cu.values()); opt = min(cu, key=lambda x: (cu[x], x))
            if (float(r[f"{W}_opt_beta"]), int(r[f"{W}_opt_K"])) != opt: bad += 1; L.append(f"opt mismatch {W} {q}")
            for m in CHM:
                x = (float(r[f"{W}_{m}_beta"]), int(r[f"{W}_{m}_K"]))
                if x not in cu: bad += 1; L.append(f"choice not simulated {W} {m} {q}"); continue
                rg = cu[x] / best - 1
                if m in ("opt", "coord"): pass
                elif abs(rg - float(r[f"reg_{W}_{m}"])) > 1e-5: bad += 1; L.append(f"regret mismatch {W} {m} {q}")
                reg[(r["planner"], W, m)].append(rg)
            c = coord(cu)
            if c != (float(r[f"{W}_coord_beta"]), int(r[f"{W}_coord_K"])): bad += 1; L.append(f"coord mismatch {W} {q}")
            if W != "N" and abs(cu[qN] / best - 1 - float(r[f"reg_{W}_optN"])) > 1e-5: bad += 1; L.append(f"optN mismatch {W} {q}")
            bo[(r["planner"], W)].append(float(r[f"reg_{W}_bo20"]))
    L.append(f"design questions {len(ch)}; mismatches {bad}")
    V = []
    for pl in sorted({r["planner"] for r in ch}, key=lambda x: ["cyc", "cluster_patrol"].index(x)):
        m = lambda W, k: float(np.mean(reg[(pl, W, k)]))
        for W in ("F", "FI"):
            V.append((pl, f"G1 {W}", m(W, "screen10_eff") <= 0.003))
            V.append((pl, f"G2 {W}", m(W, "screen10_eff") <= m(W, "coord")))
            V.append((pl, f"G3 {W}", m(W, "screen10_eff") < float(np.mean(bo[(pl, W)]))))
            V.append((pl, f"G4 {W}", m(W, "optN") <= 0.005 and max(reg[(pl, W, "optN")]) <= 0.03))
        V.append((pl, "G5a N", m("N", "screen10_eff") <= m("N", "drl20")))
        V.append((pl, "G5b N", m("N", "alg1_eff") < m("N", "drl0")))
    # G6 from the delay-model file with simulated penalties recomputed from the runs file
    dm = list(csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_delaymodel.csv"), newline="")))
    for W in ("F", "FI"):
        re, rn = [], []
        for d in dm:
            if d["world"] != W: continue
            q = (d["planner"], d["layout"], int(d["M"]), float(d["Emax"]), int(d["seed"]), float(d["ga"]), float(d["Wt"]))
            bK = (float(d["beta"]), int(d["K"])); J = rel[(W,) + q + (float(d["gb"]), d["env"])][bK]
            Rs = J - col[W][q + (bK,)]
            if abs(Rs - float(d["R_sim"])) > 1e-6 * max(1, abs(Rs)): bad += 1
            if Rs > 0.05 * J: re.append(float(d["R_eff"]) / Rs); rn.append(float(d["R_nom"]) / Rs)
        V.append(("all", f"G6 {W}", abs(math.log(np.median(re))) <= abs(math.log(np.median(rn)))))
        L.append(f"G6 {W}: {len(re)} points; median ratio effective {np.median(re):.3f}, nominal {np.median(rn):.3f}")
    # P6 from the runs file alone: optimal split over g_b per series, nominal world
    def qcvx(v):
        i = int(np.argmin(v)); return all(v[j] >= v[j + 1] for j in range(i)) and all(v[j] <= v[j + 1] for j in range(i, len(v) - 1))
    ser = defaultdict(dict)
    for k, cu in rel.items():
        if k[0] != "N": continue
        ser[k[1:8] + (k[9],)][k[8]] = min(cu, key=lambda x: (cu[x], x))[0]
    pr = open(os.path.join(HERE, f"heldout18{part}_props.txt")).read()
    for pl in ("cyc", "cluster_patrol"):
        Q = [qcvx([d[g] for g in sorted(d)]) for k, d in ser.items() if k[0] == pl and len(d) >= 3]
        if not Q: continue
        sh = f"{100 * np.mean(Q):.1f}%"
        ok = (f"world N, planner {pl}:" in pr) and (f"quasiconvex {sh}" in pr.split(f"world N, planner {pl}:")[1].split("==")[0])
        L.append(f"P6 {pl}: {len(Q)} series, quasiconvex {sh} ({'PASS' if np.mean(Q) >= 0.95 else 'FAIL'}); "
                 f"props file {'agrees' if ok else 'DIFFERS'}")
    sc = open(os.path.join(HERE, f"heldout18{part}_score.txt")).read().splitlines()
    rep = {}
    for line in sc:
        t = line.split()
        if len(t) >= 4 and t[3] in ("PASS", "FAIL") and t[1] in ("G1", "G2", "G3", "G4", "G5a", "G5b", "G6"):
            rep[(t[0], f"{t[1]} {t[2]}")] = t[3] == "PASS"
    agree = sum(rep.get((v[0], v[1])) == v[2] for v in V)
    for v in V: L.append(f"{v[0]:15s} {v[1]:6s} {'PASS' if v[2] else 'FAIL'}" + ("" if rep.get((v[0], v[1])) == v[2] else "  <-- differs from score file"))
    L.append(f"verdicts recomputed {len(V)}, passed {sum(v[2] for v in V)}, agree with score file {agree}/{len(V)}; "
             f"total mismatches {bad}")
    out = os.path.join(HERE, f"verify_heldout18{part}.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L[-30:]))


if __name__ == "__main__":
    main(sys.argv[1])

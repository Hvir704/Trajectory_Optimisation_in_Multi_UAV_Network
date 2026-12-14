"""Independent recompute of test 19 (HELDOUT19_CHANNELS.md) with its own loader; does not import heldout19_channels.py.
From the runs file: the grid optimum of every design question in each world, the nominal optimum's regret (H4), and
coordinate descent (H2). From the choices file: every reported choice re-scored against the runs file (screen-10,
Algorithm 1). BO-20 is randomised and taken from the scorer (H3). H5 from the recomputed optima. Verdicts compared with
the score file.  Usage: python twc/verify_heldout19.py a|b"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WT = [2e5, 1e6]
WORLDS = ["N", "F3", "F6", "F10", "R0", "U6", "IU"]
FADED = WORLDS[1:]


def load(path):
    rel = defaultdict(dict); seen = set()
    for r in csv.DictReader(open(path, newline="")):
        k = (r["world"], r["planner"], r["layout"], r["K"], r["Wa"], r["ga"], r["mode"], r["Wb"], r["snr1km_db"], r["env"])
        if k in seen: raise SystemExit(f"repeated row {k}")
        seen.add(k)
        if r["mode"] != "relay": continue
        Wa = float(r["Wa"]); Wb = float(r["Wb"])
        for Wt in WT:
            b = round(Wa / Wt, 4)
            if b not in B or abs(Wb - (1 - b) * Wt) > 1: continue
            gb = float(10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * Wb)))
            rel[(r["world"], r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), Wt, gb,
                 r["env"])][(b, int(r["K"]))] = float(r["J_del"])
    return rel


def coord(cu):
    kl = lambda b: sorted(k for bb, k in cu if bb == b); bl = lambda k: sorted(b for b, kk in cu if kk == k)
    b, k = 0.7, None
    for _ in range(50):
        k2 = min(kl(b), key=lambda x: (cu[(b, x)], x)); b2 = min(bl(k2), key=lambda x: (cu[(x, k2)], x))
        if (b2, k2) == (b, k): break
        b, k = b2, k2
    return b, k


def main(part):
    rel = load(os.path.join(HERE, f"heldout19{part}_runs.csv"))
    ch = list(csv.DictReader(open(os.path.join(HERE, f"heldout19{part}_choices.csv"), newline="")))
    L = [f"Independent recompute of test 19{part} (verify_heldout19.py; own loader)."]
    bad = 0; reg = defaultdict(list); bo = defaultdict(list); opt = defaultdict(dict)
    for r in ch:
        q = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]),
             float(r["gb"]), r["env"])
        cuN = rel[("N",) + q]; qN = min(cuN, key=lambda x: (cuN[x], x))
        for W in WORLDS:
            cu = rel[(W,) + q]; best = min(cu.values()); o = min(cu, key=lambda x: (cu[x], x)); opt[W][q] = o
            if (float(r[f"{W}_opt_beta"]), int(r[f"{W}_opt_K"])) != o: bad += 1; L.append(f"opt mismatch {W} {q}")
            for m in ("screen10", "alg1"):
                x = (float(r[f"{W}_{m}_beta"]), int(r[f"{W}_{m}_K"]))
                rg = cu[x] / best - 1
                if abs(rg - float(r[f"reg_{W}_{m}"])) > 1e-5: bad += 1; L.append(f"regret mismatch {W} {m} {q}")
                reg[(r["planner"], W, m)].append(rg)
            c = coord(cu); rc = cu[c] / best - 1
            if abs(rc - float(r[f"reg_{W}_coord"])) > 1e-5: bad += 1; L.append(f"coord mismatch {W} {q}")
            reg[(r["planner"], W, "coord")].append(rc)
            ro = cu[qN] / best - 1
            if abs(ro - float(r[f"reg_{W}_optN"])) > 1e-5: bad += 1; L.append(f"optN mismatch {W} {q}")
            reg[(r["planner"], W, "optN")].append(ro); bo[(r["planner"], W)].append(float(r[f"reg_{W}_bo20"]))
    L.append(f"design questions {len(ch)}; mismatches {bad}")
    V = []
    for pl in ("cyc", "cluster_patrol"):
        if not reg[(pl, "F6", "screen10")]: continue
        m = lambda W, k: float(np.mean(reg[(pl, W, k)]))
        for W in FADED:
            V.append((pl, f"H1 {W}", m(W, "screen10") <= 0.003))
            V.append((pl, f"H2 {W}", m(W, "screen10") <= m(W, "coord")))
            V.append((pl, f"H3 {W}", m(W, "screen10") <= float(np.mean(bo[(pl, W)]))))
        V.append((pl, "H4", m("F3", "optN") >= 0.005))
        qs = [q for q in opt["F6"] if q[0] == pl]
        V.append((pl, "H5", np.mean([opt["IU"][q][1] == opt["F6"][q][1] for q in qs]) >= 0.9))
    rep = {}
    for line in open(os.path.join(HERE, f"heldout19{part}_score.txt")).read().splitlines():
        t = line.split()
        if len(t) >= 3 and t[1] in ("H1", "H2", "H3") and len(t) >= 4 and t[3] in ("PASS", "FAIL"): rep[(t[0], f"{t[1]} {t[2]}")] = t[3] == "PASS"
        elif len(t) >= 3 and t[1] in ("H4", "H5") and t[2] in ("PASS", "FAIL"): rep[(t[0], t[1])] = t[2] == "PASS"
    agree = sum(rep.get((v[0], v[1])) == v[2] for v in V)
    for v in V: L.append(f"{v[0]:15s} {v[1]:7s} {'PASS' if v[2] else 'FAIL'}" + ("" if rep.get((v[0], v[1])) == v[2] else "  <-- differs"))
    L.append(f"verdicts recomputed {len(V)}, passed {sum(v[2] for v in V)}, agree with score file {agree}/{len(V)}; mismatches {bad}")
    out = os.path.join(HERE, f"verify_heldout19{part}.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L[:2] + L[-3:]))


if __name__ == "__main__":
    main(sys.argv[1])

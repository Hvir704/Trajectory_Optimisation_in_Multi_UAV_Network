"""Post hoc (test-18 nominal-world data; no new simulation): can a learned correction of the delay model close
Algorithm 1's gap? A gradient-boosted regressor predicts log(R_model / R_sim) at each grid point from (split, K/Kmax,
log g_a, log W_t, log g_b, path-loss model, planner, log(R_model/J_c), log J_c); Algorithm 1 then minimises
J_c + R_model exp(-prediction). Trained on one part of test 18 and tested on the other (synthetic -> measured layout
and back). Also reports Algorithm 1's regret under simulator 1 and SIM2 from test 17 (heldout17*_sim{1,2}_score16.txt).
Usage: python twc/check_learned_correction.py -> twc/check_learned_correction.txt"""
import csv, math, os, re, sys
from collections import defaultdict
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
HERE = os.path.dirname(os.path.abspath(__file__))


def load(part):
    Q = defaultdict(list)
    for d in csv.DictReader(open(os.path.join(HERE, f"heldout18{part}_delaymodel.csv"), newline="")):
        if d["world"] != "N": continue
        J = float(d["J"]); Rs = float(d["R_sim"]); Rn = float(d["R_nom"])
        Q[(d["planner"], d["layout"], d["ga"], d["Wt"], d["gb"], d["env"])].append(dict(
            b=float(d["beta"]), K=int(d["K"]), J=J, Rs=Rs, Rn=Rn, Jc=J - Rs, ga=float(d["ga"]), Wt=float(d["Wt"]),
            gb=float(d["gb"]), fs=d["env"] == "fs", cyc=d["planner"] == "cyc"))
    return Q


def feats(p, Km):
    return [p["b"], p["K"] / Km, math.log10(p["ga"]), math.log10(p["Wt"]), math.log10(p["gb"]), p["fs"], p["cyc"],
            math.log(max(p["Rn"], 1) / p["Jc"]), math.log(p["Jc"])]


def XY(Q):
    X, Y = [], []
    for pts in Q.values():
        Km = max(p["K"] for p in pts)
        for p in pts:
            if p["Rs"] > 0 and p["Rn"] > 0: X.append(feats(p, Km)); Y.append(math.log(p["Rn"] / p["Rs"]))
    return np.array(X), np.array(Y)


def regret(Q, m=None):
    r = []
    for pts in Q.values():
        Km = max(p["K"] for p in pts); best = min(p["J"] for p in pts)
        if m is None: tot = [p["Jc"] + p["Rn"] for p in pts]
        else:
            g = np.clip(m.predict(np.array([feats(p, Km) for p in pts])), -3, 3)
            tot = [p["Jc"] + p["Rn"] * math.exp(-gi) for p, gi in zip(pts, g)]
        r.append(pts[int(np.argmin(tot))]["J"] / best - 1)
    return float(np.mean(r)), float(np.max(r))


L = ["Post hoc: learned correction of the delay model inside Algorithm 1 (check_learned_correction.py)."]
A, B = load("a"), load("b")
for tr, te, name in ((A, B, "train part a (synthetic) -> test part b (measured)"), (B, A, "train part b -> test part a")):
    X, Y = XY(tr)
    m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(X, Y)
    n0, n1 = regret(te), regret(te, m); ins = regret(tr, m)
    L.append(f"{name}: Algorithm 1 mean/max regret {100 * n0[0]:.3f}%/{100 * n0[1]:.2f}% -> corrected {100 * n1[0]:.3f}%/"
             f"{100 * n1[1]:.2f}% (in-sample corrected {100 * ins[0]:.3f}%, uncorrected {100 * regret(tr)[0]:.3f}%)")
for part in "ab":
    for sim in (1, 2):
        txt = open(os.path.join(HERE, f"heldout17{part}_sim{sim}_score16.txt")).read()
        vals = re.findall(r"^\s+alg1\s+([\d.]+)\s+([\d.]+)", txt, re.M)
        L.append(f"test 17{part}, truth from simulator {sim}: Algorithm 1 mean/max regret per planner " +
                 ", ".join(f"{a}%/{b}%" for a, b in vals))
out = os.path.join(HERE, "check_learned_correction.txt"); open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))

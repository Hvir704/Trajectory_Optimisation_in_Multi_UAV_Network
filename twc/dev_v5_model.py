"""Development on seen data (test-11 curves at K0, diag_anchor_curves11.csv): delay-model variants of delay_rbm3 against
the simulated penalty, and the split each gives with the anchored collection-age model (split error only, scored by the
simulated optimum over K at the chosen split). Usage: python twc/dev_v5_model.py CURVES.csv STEP"""
import csv, math, os, sys, statistics as st
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
from theory_v3 import field
import theory_v35 as v35
from delay_rbm3 import relay_term_rbm3
_part, _PC = v35.partition, {}
def _cached(pos, home, K, kind, key=None):
    ck = (id(pos), K, kind)
    if ck not in _PC: _PC[ck] = _part(pos, home, K, kind, key)
    return _PC[ck]
v35.partition = _cached
EM = {("paper", 100): 1.5e6, ("ring", 100): 1.5e6, ("core", 100): 1.5e6, ("paper", 200): 3e6, ("ring", 200): 3e6, ("core", 200): 3e6}
c1 = lambda Wt, b, ga: b * Wt * math.log2(1 + ga / (b * Wt))
VARS = {"base": dict(), "ncond": dict(ncond=True), "cv2=0.5": dict(cv2=0.5), "cv2=1": dict(cv2=1.0), "ncond+cv2=1": dict(ncond=True, cv2=1.0)}
cfg = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    k = (r["planner"], r["layout"], int(r["M"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), int(r["K0"]))
    cfg[k].append({x: float(r[x]) for x in ("beta", "Jc_model", "Jc_sim", "R_sim", "J_sim_bestK", "J_best", "J_sim_K0")})
STEP = int(sys.argv[2]); fc = {}; ratio = defaultdict(list); reg = defaultdict(list)
for i, (k, rows) in enumerate(sorted(cfg.items())):
    if i % STEP: continue
    pl, lay, M, s, ga, Wt, gb, K0 = k
    if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
    p, F = fc[(lay, M, s)]; side = "strong" if gb >= 1e8 else "weak"
    bstar = min(rows, key=lambda x: x["J_sim_bestK"])["beta"]
    for name, kw in VARS.items():
        Rm = {x["beta"]: relay_term_rbm3(p, F, K0, c1(Wt, x["beta"], ga), x["Jc_model"], (1 - x["beta"]) * Wt, gb, "fs", **kw) for x in rows}
        for x in rows:
            if x["R_sim"] > 0.01 * x["J_sim_K0"]: ratio[(side, name)].append(Rm[x["beta"]] / x["R_sim"])
        ch = min(rows, key=lambda x: x["Jc_model"] + Rm[x["beta"]])
        reg[(side, name)].append((ch["J_sim_bestK"] / ch["J_best"] - 1, ch["beta"] - bstar, lay))
for side in ("weak", "strong"):
    print(f"== {side} backhaul ({len(reg[(side, 'base')])} configs, every {STEP}th)")
    for name in VARS:
        rr = np.array(ratio[(side, name)]); v = reg[(side, name)]
        by = " ".join(f"{lay} {st.mean(x[0] for x in v if x[2] == lay) * 100:+.2f}" for lay in ("core", "paper", "ring"))
        print(f"  {name:12} model/sim median {np.median(rr):.2f} mean|log| {np.mean(np.abs(np.log(rr))):.3f} within x1.5 {np.mean(np.abs(np.log(rr)) < math.log(1.5)) * 100:.0f}% | "
              f"split regret {st.mean(x[0] for x in v) * 100:+.2f}% (beta-beta* {st.mean(x[1] for x in v):+.3f}) | {by}")

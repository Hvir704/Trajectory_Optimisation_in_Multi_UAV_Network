"""Independent recompute of test 22: own CSV reader, own grid assembly, regrets, correlations and margins. Imports neither
heldout22_effrate.py nor heldout19_channels.py; for E4's fixed-kappa0 model it recomputes f from the paper's definitions (k-means
centroids from theory_v35.partition, effective rates from channel_params). Written and registered before the runs.
  python twc/verify_heldout22.py a|b > twc/verify_heldout22{a,b}.txt"""
import csv, json, math, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import channel_params as cp, theory_v35 as v35
from theory_v3 import field
part = sys.argv[1]; FAD = ["F3", "F6", "F10", "R0", "U6", "IU"]
CH = {"F3": cp.Channel(sig_a=3.0, sig_b=3.0), "F6": cp.Channel(), "F10": cp.Channel(sig_a=10.0, sig_b=10.0), "R0": cp.Channel(ka_db=0.0, k0_db=0.0, k90_db=10.0),
      "U6": cp.Channel(unit_mean=True), "IU": cp.Channel(interference="urban")}
B = [.1, .2, .3, .35, .4, .5, .6, .7, .8, .9]; WT = [2e5, 1e6]
cset = {}; rset = {}; ident = set()
for r in csv.DictReader(open(os.path.join(HERE, f"heldout22{part}_runs.csv"))):
    ident.add((r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))); k = (r["world"], r["planner"], float(r["ga"]), int(r["K"]))
    if r["mode"] == "collect": assert k + (round(float(r["Wa"])),) not in cset; cset[k + (round(float(r["Wa"])),)] = float(r["J_del"])
    elif r["mode"] == "relay":
        gb = float(r["Wb"]) * 10 ** (float(r["snr1km_db"]) / 10); rset[k + (round(float(r["Wa"])), round(float(r["Wb"])), round(math.log10(gb)), r["env"])] = float(r["J_del"])
assert len(ident) == 1; lay, M, E, seed = ident.pop(); assert seed == {"a": 260, "b": 261}[part]
side = float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"]) if lay.startswith("real:") else 12600.0
p, F = field(lay, M, E, side, seed); U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
gas = sorted({k[2] for k in cset}); gbs = sorted({k[6] for k in rset}); envs = sorted({k[7] for k in rset}); Ks = sorted({k[3] for k in cset}); parts = {}


def f(w, Wa, ga, K):
    if K not in parts: parts[K] = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
    tc = 2 * np.mean([math.dist(F.pos[o].mean(axis=0), p.home) for o in parts[K]]) / p.v
    C = Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(CH[w], Wa, ga, p, F, K); h = Lam / (K * C)
    return max(1 - h - tc * K * p.Pf / U - tc * K * (p.Ph - p.Pf) * h / U, 0.02)


out = []; amin = lambda d: min(d, key=lambda q: (d[q], q))
for pl in ("cyc", "cluster_patrol"):
    reg = {w: [] for w in FAD}; mg = []; pairs = {w: {} for w in FAD}; nq = 0
    for ga in gas:
        for W in WT:
            c = lambda w, q: cset[(w, pl, ga, q[1], round(q[0] * W))]
            for gb in gbs:
                for env in envs:
                    J = lambda w, q: rset[(w, pl, ga, q[1], round(q[0] * W), round((1 - q[0]) * W), gb, env)]
                    G = [(b, K) for b in B for K in Ks if ("N", pl, ga, K, round(b * W), round((1 - b) * W), gb, env) in rset]; nq += 1
                    N = {q: J("N", q) for q in G}; qn = amin(N); V = {K: min(N[q] for q in G if q[1] == K) for K in Ks}; i = Ks.index(qn[1])
                    m = min(math.log(V[K] / V[qn[1]]) for K in Ks[max(i - 1, 0):i + 2] if K != qn[1])
                    for w in FAD:
                        T = {q: J(w, q) for q in G}; lo = min(T.values()); qe = amin({q: c("E:" + w, q) + N[q] - c("N", q) for q in G}); qj = amin({q: J("E:" + w, q) for q in G})
                        reg[w].append([T[qn] / lo - 1, T[qe] / lo - 1, T[qj] / lo - 1]); mg.append((m, min(T[q] for q in G if q[1] == qn[1]) / lo - 1))
            for b in B:
                for K in Ks:
                    for w in FAD: pairs[w][(round(b * W), ga, K)] = (c(w, (b, K)) / c("N", (b, K)), c("E:" + w, (b, K)) / c("N", (b, K)), f("N", b * W, ga, K) / f(w, b * W, ga, K))
    a = np.array([x for w in FAD for x in reg[w]]); mw = {w: np.mean(reg[w], axis=0) for w in FAD}
    co = {w: np.corrcoef(np.log(np.array(list(pairs[w].values()))).T)[0, 1:] for w in FAD}; m = np.array(mg); hi = m[m[:, 0] >= 0.10, 1]
    v = [("E1", a[:, 1].mean() <= .02, 100 * a[:, 1].mean()), ("E2", a[:, 1].mean() <= .5 * a[:, 0].mean(), a[:, 1].mean() / a[:, 0].mean()),
         ("E3", sum(x[1] < x[0] for x in mw.values()) >= 5, sum(x[1] < x[0] for x in mw.values())),
         ("E4", sum(x[0] >= .6 for x in co.values()) >= 5 and all(x[0] > x[1] for x in co.values()), sum(x[0] >= .6 for x in co.values())), ("E5", len(hi) > 0 and hi.mean() <= .005, 100 * hi.mean() if len(hi) else math.nan)]
    print(pl, nq, "questions; mean regret nominal / effective-rate / argmin J_E: " + " / ".join(f"{100*x:.2f}" for x in a.mean(axis=0)) + "; correlations " + " ".join(f"{w} {x[0]:.2f}/{x[1]:.2f}" for w, x in co.items()))
    out += [(pl, n, bool(ok), val) for n, ok, val in v]
S = open(os.path.join(HERE, f"heldout22{part}_score.txt")).read(); agree = 0
for pl, n, ok, val in out:
    l = re.search(rf"{n} (PASS|FAIL)\s+{pl}\s+(.*)", S); same = (l.group(1) == "PASS") == ok; tok = f"{val:.2f}" if n in ("E1", "E2", "E5") else str(int(val)); same &= tok in l.group(2); agree += same
    print(f"  {pl:15s} {n} {'PASS' if ok else 'FAIL'} {tok} {'agrees' if same else 'DIFFERS: ' + l.group(0)}")
print(f"{agree}/{len(out)} verdicts and values agree with the registered scorer")

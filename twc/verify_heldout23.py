"""Independent recompute of test 23. H, T and E: the recompute scripts of tests 19, 20 and 22 (own loaders, none imports the scorer it
checks), with only their file names and the seed replaced in the source text. N1-N4: recomputed here with an own loader and an own convex fit
(bounded least squares on slopes, scipy lsq_linear, instead of nonnegative least squares on hinges). N3's model choice needs the delay model: the point is
recomputed with the anchored formula written out here and delay_fade/channel_params for the penalty.
Written and registered before the runs.   python twc/verify_heldout23.py > twc/verify_heldout23.txt"""
import contextlib, csv, io, math, os, re, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]


def reuse(name, subs, argv):
    s = open(os.path.join(HERE, name)).read()
    for a, b in subs: assert a in s, (name, a); s = s.replace(a, b)
    old = sys.argv; sys.argv = [name] + argv; buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf): exec(compile(s, os.path.join(HERE, name), "exec"), {"__name__": "__main__", "__file__": os.path.join(HERE, name)})
    finally: sys.argv = old
    return buf.getvalue()


def fit(u, y):
    """increasing convex least squares (relative errors): value at the smallest u free, slope increments >= 0"""
    from scipy.optimize import lsq_linear
    k = np.unique(u); s = k[-1]; X = lambda x: np.column_stack([np.ones(len(x)), x / s] + [np.clip(x - q, 0, None) / s for q in k[1:-1]])
    r = lsq_linear(X(np.asarray(u)) / np.asarray(y)[:, None], np.ones(len(u)), bounds=(0, np.inf), method="bvls", tol=1e-14, max_iter=5000)
    return lambda x: X(np.atleast_1d(np.asarray(x, float))) @ r.x


def new():
    import channel_params as cp, theory_v35 as v35, json
    from theory_v3 import field
    F_ = ["F3", "F6", "F10", "R0", "U6", "IU"]; CH = dict(F3=cp.Channel(sig_a=3.0, sig_b=3.0), F6=cp.Channel(), F10=cp.Channel(sig_a=10.0, sig_b=10.0),
              R0=cp.Channel(ka_db=0.0, k0_db=0.0, k90_db=10.0), U6=cp.Channel(unit_mean=True), IU=cp.Channel(interference="urban"))
    B = [.1, .2, .3, .35, .4, .5, .6, .7, .8, .9]; WT = [2e5, 1e6]; c = {}; J = {}
    for r in csv.DictReader(open(os.path.join(HERE, "heldout23_runs.csv"))):
        k = (r["world"], r["planner"], float(r["ga"]), int(r["K"]), round(float(r["Wa"])))
        if r["mode"] == "collect": assert k not in c; c[k] = float(r["J_del"]); idt = (r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
        else: J[k + (round(float(r["Wb"])), round(math.log10(float(r["Wb"]) * 10 ** (float(r["snr1km_db"]) / 10))), r["env"])] = float(r["J_del"])
    lay, M, E, sd = idt; assert idt == ("real:metr_la", 151, 3.04e6, 262)
    p, F = field(lay, M, E, float(json.load(open(os.path.join(ROOT, "layouts", "metr_la.json")))["L"]), sd); Ub = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits
    cache = {}; PT = {}
    def u(w, Wa, ga, K):
        k = (w, round(Wa), ga, K if w == "IU" else 0)
        if k not in cache: cache[k] = 1 / (Wa * math.log2(1 + ga / Wa) if w == "N" else cp.c1_model(CH[w], Wa, ga, p, F, K))
        return cache[k]
    def f(w, Wa, ga, K):
        if K not in PT: PT[K] = 2 * np.mean([math.dist(F.pos[o].mean(axis=0), p.home) for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]) / p.v
        h = min(Lam * u(w, Wa, ga, K) / K, .95); return max(1 - h - PT[K] * K * (p.Pf + (p.Ph - p.Pf) * h) / Ub, .02)
    gas = sorted({k[2] for k in c}); Ks = sorted({k[3] for k in c}); gbs = sorted({k[6] for k in J}); env = sorted({k[7] for k in J}); out = []; am = lambda d: min(d, key=lambda q: (d[q], q))
    for pl in ("cyc", "cluster_patrol"):
        S = {}; ep = {w: [] for w in F_}; left = []
        for ga in gas:
            for W in WT:
                for K in Ks:
                    g = lambda w: [c[(w, pl, ga, K, round(b * W))] for b in B]; h = fit([u("N", b * W, ga, K) for b in B], g("N")); s0 = h([u("N", b * W, ga, K) for b in B])
                    for b, v in zip(B, s0): S[(ga, W, b, K)] = v
                    for w in F_:
                        sw = h([u(w, b * W, ga, K) for b in B])
                        ep[w] += [(math.log(x / a), math.log(y / z), math.log(e / z)) for x, a, y, e, z in zip(g("N"), s0, g(w), g("E:" + w), sw) if z < 1.5 * min(sw)]
        for K in Ks:
            x = {(round(b * W), ga): (u("N", b * W, ga, K), c[("N", pl, ga, K, round(b * W))]) for ga in gas for W in WT for b in B}; a = np.array(list(x.values())); left.append(np.log(a[:, 1] / fit(a[:, 0], a[:, 1])(a[:, 0])).std())
        R = []; A = []
        for ga in gas:
            for W in WT:
                for gb in gbs:
                    for en in env:
                        G = [(b, K) for b in B for K in Ks]; T = lambda w: {(b, K): J[(w, pl, ga, K, round(b * W), round((1 - b) * W), gb, en)] for b, K in G}
                        N = T("N"); qn = am(N); q0 = am({q: S[(ga, W) + q] + N[q] - c[("N", pl, ga, q[1], round(q[0] * W))] for q in G})
                        for w in F_:
                            t = T(w); lo = min(t.values()); R.append((t[qn] / lo - 1, t[q0] / lo - 1)); H = {}
                            for b, K in G:
                                jc = c[(w, pl, ga, K, round(.9 * W))] * f(w, .9 * W, ga, K) / f(w, b * W, ga, K)
                                H[(b, K)] = jc + cp.penalty(CH[w], p, F, K, 1 / u(w, b * W, ga, K), jc, (1 - b) * W, 10.0 ** gb, en)
                            t9 = {q for q in G if q[0] == .9}; ten = [q for q in sorted(H, key=lambda q: (H[q], q)) if q not in t9][:10]; A.append((t[am(H)] / lo - 1, min(t[q] for q in t9 | set(ten)) / lo - 1))
        R, A = 100 * np.array(R), 100 * np.array(A); e = np.vstack([ep[w] for w in F_]); r = np.corrcoef(e.T)[1]; n = sum(np.corrcoef(np.array(ep[w]).T)[1, 2] > np.corrcoef(np.array(ep[w]).T)[1, 0] for w in F_)
        m = R.mean(0); a = A.mean(0); out += [("N1", pl, m[1] < m[0], f"{m[1]:.2f}% < nominal design {m[0]:.2f}%"), ("N2", pl, r[2] >= .4 and n >= 5, f"channel's {r[2]:.2f} for the effective-rate run (>= 0.4), {r[0]:.2f} for"),
                      ("N3", pl, a[0] >= .75 and a[0] > a[1], f"mean regret {a[0]:.2f}% >= 0.75%"), ("N4", pl, np.median(left) <= .05, f"median sd left {100*np.median(left):.2f}% <=")]
    return out


if __name__ == "__main__":
    ex = lambda n: [(f'f"heldout{n}{{part}}_', f'f"heldout23_t{n}_')]
    print("== H (test 19's verdicts)"); print(reuse("verify_heldout19.py", [('f"heldout19{part}_runs.csv"', '"heldout23_runs.csv"')] + ex(19) + [('f"verify_heldout19{part}.txt"', '"verify_heldout23_t19.txt"')], ["c"]))
    print("== T (test 20's verdicts)"); print(reuse("verify_heldout20.py", [('f"heldout20{part}_runs.csv"', '"heldout23_runs.csv"')] + ex(20), ["c"]))
    print("== E (test 22's verdicts)"); print(reuse("verify_heldout22.py", [('f"heldout22{part}_runs.csv"', '"heldout23_runs.csv"')] + ex(22) + [('{"a": 260, "b": 261}[part]', "262")], ["c"]))
    print("== N (new verdicts)"); t = open(os.path.join(HERE, "heldout23_new_score.txt")).read(); ok = 0; V = new()
    for n, pl, v, txt in V:
        l = re.search(rf"{n} (PASS|FAIL)\s+{pl}\s+(.*)", t); same = (l.group(1) == "PASS") == bool(v) and txt in l.group(2); ok += same; print(f"  {pl:15s} {n} {'PASS' if v else 'FAIL'} {txt} {'agrees' if same else 'DIFFERS: ' + l.group(0)}")
    print(f"{ok}/{len(V)} new verdicts and values agree")

"""TWC held-out test 24: the fleet bought before the channel is known as an UPPER LIMIT. Protocol: twc/HELDOUT24_UPPER.md.
Before deployment: Algorithm 2 in the nominal channel gives the fleet K_A. On site, once the channel is known: Algorithm 2 (screen-10) in the
channel, restricted to fleet sizes K <= K_A; it chooses the number of UAVs that fly together with the split. Test 19's channels, bands and planners.
  part u1: Los Angeles layout, 3.04 MJ (K_reach 4), seeds 263, 264;   part u2: the same layout, 4.39 MJ (K_reach 6, same inventory rule), seed 265.
  python twc/heldout24_upper.py run u1|u2 --procs 2      python twc/heldout24_upper.py score --procs 2      python twc/heldout24_upper.py dev --procs 2"""
import math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import numpy as np
import heldout19_channels as t19, heldout22_effrate as t22
from heldout23_layout import surface

C1_, C2_ = ("real:metr_la", 151, 3.04e6), ("real:metr_la", 151, 4.39e6); BARS = dict(U1=0.0075, U2=0.005, U3=0.0030, U4=0.10)
PART = dict(u1=dict(t19.PART["b"], SEEDS=[263, 264], CELLS=[C1_], KGRID={C1_: list(range(1, 10))}),
            u2=dict(t19.PART["b"], SEEDS=[265], CELLS=[C2_], KGRID={C2_: list(range(2, 11))}))
f_ = lambda x: os.path.join(HERE, "heldout24_" + x)
am = lambda d: min(d, key=lambda q: (d[q], q))


def scr(cu, Jh, cap, m=10):
    """Algorithm 2 on the grid points with K <= cap: the line b = 0.9 and the m best other points of the model surface; best simulated one"""
    s9 = {q for q in cu if q[0] == 0.9 and q[1] <= cap}; rest = [q for q in sorted(Jh, key=lambda q: (Jh[q], q)) if q[1] <= cap and q not in s9][:m]
    return min(s9 | set(rest), key=lambda q: (cu[q], q)), len(s9) + len(rest)


def question(task):
    t19._setup(); key, cu, c = task; pl, lay, M, E, s, ga, Wt, gb, env = key; p, F = t22.fld(lay, M, E, s); JN = cu["N"]
    KA = t19.screen(p, F, JN, c["N"], Wt, ga, gb, env, None)[0][1]; KN = am(JN)[1]; r = {}
    V = {K: min(v for q, v in JN.items() if q[1] == K) for K in {q[1] for q in JN}}; mg = [math.log(V[K] / V[KN]) if K in V else np.nan for K in (KN - 1, KN + 1)]
    for w in t19.FADED:
        J = cu[w]; best = min(J.values()); sub = lambda cap: ({q: v for q, v in J.items() if q[1] <= cap}, {q: v for q, v in c[w].items() if q[1] <= cap})
        Jh = surface(p, F, sub(KA + 1)[1], sub(KA + 1)[0], Wt, ga, gb, env, t19.CH[w]); q1, n1 = scr(J, Jh, KA); q2, n2 = scr(J, Jh, KA + 1)
        r[w] = dict(cap=J[q1] / best - 1, spare=J[q2] / best - 1, fixed=min(v for q, v in J.items() if q[1] == KA) / best - 1, capgrid=min(v for q, v in J.items() if q[1] <= KA) / best - 1,
                    nominal=J[am(JN)] / best - 1, Kw=am(J)[1], Kfly=q1[1], n=n1, edge=am(J)[1] in (min(V), max(V)))
    return key, dict(KA=KA, KN=KN, mg=mg, r=r)


def tasks(sim, col):
    n = max(len(v) for v in sim["N"].values())
    return [(k, {w: sim[w][k] for w in t19.WORLDS}, {w: col[w][k[:7]] for w in t19.WORLDS}) for k in sorted(sim["N"]) if all(len(sim[w].get(k, {})) == n for w in t19.WORLDS)]


def score(sims, procs, head):
    from multiprocessing import Pool
    T = [t for sim, col in sims for t in tasks(sim, col)]
    with Pool(procs) as pool: res = dict(pool.imap_unordered(question, T, chunksize=1))
    L = [head + f"; {len(res)} design questions, six faded channels"]; V = []
    for pl in t19.PLANNERS:
        k = [x for x in sorted(res) if x[0] == pl]; A = lambda f: 100 * np.array([[res[x]["r"][w][f] for w in t19.FADED] for x in k], float); cap, spare, fixed, grid, nom = (A(f) for f in ("cap", "spare", "fixed", "capgrid", "nominal"))
        up = np.mean([[res[x]["r"][w]["Kw"] > res[x]["KA"] for w in t19.FADED] for x in k]); dn = np.mean([[res[x]["r"][w]["Kw"] < res[x]["KA"] for w in t19.FADED] for x in k]); n = A("n") / 100
        for v, ok, txt in (("U1", cap.mean() <= 100 * BARS["U1"], f"nominal fleet as upper limit, Algorithm 2 on site with K <= K_A: mean loss {cap.mean():.2f}% <= {100*BARS['U1']:.2f}% (max {cap.max():.1f}%, {n.min():.0f}-{n.max():.0f} runs)"),
                           ("U2", cap.mean() <= max(fixed.mean() / 2, 100 * BARS["U2"]), f"at most half the loss of the fixed fleet K_A with its best split, or {100*BARS['U2']:.1f}% if that is more: {cap.mean():.2f}% against {fixed.mean():.2f}% (max {fixed.max():.1f}%)"),
                           ("U3", spare.mean() <= 100 * BARS["U3"], f"one spare UAV, K <= K_A + 1: mean loss {spare.mean():.2f}% <= {100*BARS['U3']:.2f}% (max {spare.max():.1f}%)"),
                           ("U4", up <= BARS["U4"], f"the channel's best fleet exceeds K_A in {100*up:.1f}% <= {100*BARS['U4']:.0f}% of the pairs (is below it in {100*dn:.1f}%)")): V.append(ok); L.append(f"   {v} {'PASS' if ok else 'FAIL'}  {pl:15s} {txt}")
        mg = 100 * np.array([res[x]["mg"] for x in k])
        L.append(f"      reported: any K <= K_A and split (grid) {grid.mean():.2f}% (max {grid.max():.1f}); nominal design {nom.mean():.2f}%; K_A = K_N in {100*np.mean([res[x]['KA']==res[x]['KN'] for x in k]):.0f}%; K_A counts "
                 + str({K: sum(res[x]["KA"] == K for x in k) for K in sorted({res[x]["KA"] for x in k})}) + f"; median nominal margin one UAV fewer / more {np.nanmedian(mg[:,0]):.1f} / {np.nanmedian(mg[:,1]):.1f}%; optimum at the grid's end {100*np.mean([[res[x]['r'][w]['edge'] for w in t19.FADED] for x in k]):.1f}%")
        L.append("      by channel, upper limit / fixed: " + "; ".join(f"{w} {cap[:,j].mean():.2f}/{fixed[:,j].mean():.2f}" for j, w in enumerate(t19.FADED)) + "; by seed: " + "; ".join(f"{s} {cap[m].mean():.2f}/{fixed[m].mean():.2f}" for s in sorted({x[4] for x in k}) for m in [np.array([x[4] == s for x in k])]))
    return L, V, res


def main():
    cmd = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if cmd == "count": print({x: len(t19.jobs(P)) for x, P in PART.items()})
    elif cmd == "run":
        P = PART[sys.argv[2]]; t22.repair(f_(sys.argv[2] + "_runs.csv"), P); t0 = __import__("time").time(); t19.run_all(t19.jobs(P), f_(sys.argv[2] + "_runs.csv"), procs); print(f"RUN COMPLETE {sys.argv[2]} {(__import__('time').time()-t0)/60:.0f} min")
    elif cmd == "score":
        import csv
        L = []; V = []; R = {}
        for x, P in PART.items():
            l, v, r = score([t19.load_runs(P, f_(x + "_runs.csv"))], procs, f"== TWC held-out test 24, part {x} (seeds {P['SEEDS']}; {P['CELLS'][0]})"); L += l; V += v; R.update(r); print("\n".join(l), flush=True)
        L.append(f"verdicts: {sum(V)}/{len(V)} pass"); print(L[-1]); open(f_("score.txt"), "w").write("\n".join(L) + "\n")
        with open(f_("choices.csv"), "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "KA", "KN"] + [f"{a}_{w}" for w in t19.FADED for a in ("cap", "spare", "fixed", "Kw")])
            for k in sorted(R): wr.writerow(list(k) + [R[k]["KA"], R[k]["KN"]] + [round(R[k]["r"][w][a], 6) for w in t19.FADED for a in ("cap", "spare", "fixed", "Kw")])
    elif cmd == "dev":
        out = []
        for name, part, seed, path in (("22a", "a", 260, "heldout22a_runs.csv"), ("20a", "a", 252, "heldout20a_runs.csv"), ("23", "c", 262, "heldout23_runs.csv"), ("22b", "b", 261, "heldout22b_runs.csv"), ("20b", "b", 253, "heldout20b_runs.csv")):
            P = dict(t19.PART[part], SEEDS=[seed]); l, v, _ = score([t19.load_runs(P, os.path.join(HERE, path))], procs, f"== DEV, SEEN runs of test {name}"); out += l; print("\n".join(l), flush=True); open(os.path.join(HERE, "dev_t24.txt"), "w").write("\n".join(out) + "\n")
        print("DEV DONE")


if __name__ == "__main__": main()

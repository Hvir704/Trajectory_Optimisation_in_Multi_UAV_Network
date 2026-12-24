"""TWC held-out test 25: one additional UAV on the other two layouts, and what a purchased UAV is worth. Protocol: twc/HELDOUT25_PRICE.md.
Purchase before deployment, from nominal runs only; on site: Algorithm 2 (screen-10) in the actual channel over the fleets up to the purchased one and the split.
Price rho: the relative age increase (100 ln) that the owner accepts to save one UAV. Priced nominal age: J exp(rho K / 100); K_rho = its fleet by Algorithm 2.
  parts a1, a2: paper layout, 1.5 MJ (seeds 266, 267) and 2.17 MJ (268, 269);   b1, b2: Chicago, 3.46 MJ (270) and 5.00 MJ (271)
  python twc/heldout25_price.py count | run PART.. --procs 2 | check | score --procs 2 | dev --procs 2"""
import csv, io, math, os, sys, time
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import numpy as np
import heldout19_channels as t19, heldout22_effrate as t22
from heldout23_layout import surface
from heldout24_upper import scr, tasks, am

A1, A2, B1, B2 = ("paper", 100, 1.5e6), ("paper", 100, 2.17e6), ("real:chicago_aot", 93, 3.46e6), ("real:chicago_aot", 93, 5.0e6)
PART = dict(a1=dict(t19.PART["a"], SEEDS=[266, 267], CELLS=[A1], KGRID={A1: list(range(2, 9))}), a2=dict(t19.PART["a"], SEEDS=[268, 269], CELLS=[A2], KGRID={A2: list(range(2, 11))}),
            b1=dict(t19.PART["b"], SEEDS=[270], CELLS=[B1], KGRID={B1: list(range(1, 10))}), b2=dict(t19.PART["b"], SEEDS=[271], CELLS=[B2], KGRID={B2: list(range(2, 11))}))
RHO = [0.5, 2.0, 5.0, 10.0]; TAU, RHO1 = 5.0, 1.0                      # one additional UAV if its (priced) nominal margin is below TAU and the price is at most RHO1
BARS = dict(P1=0.30, P2=0.30, P3=1.0, P4=0.05, P5=5.0, P6=1.0, P7=0.10)
f_ = lambda x: os.path.join(HERE, "heldout25_" + x)
jk = lambda r: (r["world"], r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), round(float(r["Wa"]), 1), float(r["ga"]))


def question(task):
    t19._setup(); key, cu, c = task; pl, lay, M, E, s, ga, Wt, gb, env = key; p, F = t22.fld(lay, M, E, s); JN = cu["N"]; Ks = sorted({q[1] for q in JN}); top = Ks[-1]
    HN = surface(p, F, c["N"], JN, Wt, ga, gb, env, None); g = lambda d, K: min(v for q, v in d.items() if q[1] == K); ln = lambda x: 100 * math.log(x)

    def buy(rho):
        J, H = ({q: v * math.exp(rho * q[1] / 100) for q, v in d.items()} for d in (JN, HN)); K = scr(J, H, top)[0][1]                # Algorithm 2 on the priced nominal age
        return K, (ln(g(J, K + 1) / g(J, K)) if K < top else math.inf)                                                           # its nominal margin: ten splits at K and K + 1
    KA, mA = buy(0.0); fleets = {"KA": KA, "KA+1": min(KA + 1, top), "gate": min(KA + 1, top) if mA < TAU else KA}
    for r in RHO: K, m = buy(r); fleets[f"rho{r:g}"] = min(K + 1, top) if (m < TAU and r <= RHO1) else K
    loss = {n: [] for n in fleets}; v = {K: [] for K in Ks}; Kw = []
    for w in t19.FADED:
        J = cu[w]; best = min(J.values()); hi = max(fleets.values()); H = surface(p, F, c[w], {q: x for q, x in J.items() if q[1] <= hi}, Wt, ga, gb, env, t19.CH[w]); memo = {}   # the model only for fleets that can be bought
        for n, K in fleets.items():
            if K not in memo: memo[K] = ln(J[scr(J, H, K)[0]] / best)
            loss[n].append(memo[K])
        for K in Ks: v[K].append(ln(min(x for q, x in J.items() if q[1] <= K) / best))
        Kw.append(am(J)[1])
    return key, dict(KA=KA, mA=mA, fleets=fleets, loss=loss, v=v, Kw=Kw)


def score(sims, procs, head):
    from multiprocessing import Pool
    T = [t for sim, col in sims for t in tasks(sim, col)]
    with Pool(procs) as pool: res = dict(pool.imap_unordered(question, T, chunksize=1))
    L = [head + f"; {len(res)} design questions, six faded channels; ages in 100 ln"]; V = []
    for pl in t19.PLANNERS:
        R = [res[x] for x in sorted(res) if x[0] == pl]; ls = lambda n: np.array([r["loss"][n] for r in R]); nan = [np.nan] * 6
        worth = lambda j: np.array([np.subtract(r["v"].get(r["KA"] + j - 1, nan), r["v"].get(r["KA"] + j, nan)) for r in R])                 # value of the UAV that makes K_A + j
        w1, w0 = worth(1), worth(0); far = np.array([r["mA"] >= 20 for r in R]); cap, one, gate = ls("KA"), ls("KA+1"), ls("gate"); nb = np.mean([r["fleets"]["gate"] > r["KA"] for r in R])
        ex = {}
        for rho in RHO:
            ref = [min(rho * K + np.mean(r["v"][K]) for K in r["v"]) for r in R]; cost = lambda n: np.array([rho * r["fleets"][n] + np.mean(r["loss"][n]) for r in R]) - ref
            ex[rho] = {n: cost(n) for n in (f"rho{rho:g}", "KA", "KA+1")}
        W = [ex[rho][f"rho{rho:g}"].mean() for rho in RHO]; WA, WB = (np.mean([ex[rho][n].mean() for rho in RHO]) for n in ("KA", "KA+1"))
        far1 = w1[far].mean() if far.any() else 0.0
        for v, ok, txt in (("P1", one.mean() <= BARS["P1"], f"one additional UAV, K <= K_A + 1: mean loss {one.mean():.2f} <= {BARS['P1']:.2f} (max {one.max():.1f}); without it {cap.mean():.2f} (max {cap.max():.1f})"),
                           ("P2", gate.mean() <= BARS["P2"], f"bought only where its nominal margin is below {TAU:g}: mean loss {gate.mean():.2f} <= {BARS['P2']:.2f} (max {gate.max():.1f}); bought in {100*nb:.0f}% of the questions"),
                           ("P3", np.nanmean(w1) <= BARS["P3"], f"the additional UAV is worth {np.nanmean(w1):.3f} on average <= {BARS['P3']:.1f} (max {np.nanmax(w1):.1f}; wanted in {100*np.mean([[k > r['KA'] for k in r['Kw']] for r in R]):.1f}% of the pairs)"),
                           ("P4", far1 <= BARS["P4"], f"where its nominal margin is at least 20 ({far.sum()} questions) it is worth {far1:.3f} <= {BARS['P4']:.2f}"),
                           ("P5", np.nanmean(w0) >= BARS["P5"], f"the last UAV of K_A is worth {np.nanmean(w0):.2f} on average >= {BARS['P5']:.1f}"),
                           ("P6", np.mean(W) <= BARS["P6"], f"priced purchase K_rho: mean excess cost over the best purchase in hindsight, averaged over rho = {'/'.join(f'{r:g}' for r in RHO)}: {np.mean(W):.2f} <= {BARS['P6']:.1f} (by rho {'/'.join(f'{x:.2f}' for x in W)})"),
                           ("P7", np.mean(W) <= WA + BARS["P7"] and np.mean(W) < WB, f"the same average for K_rho {np.mean(W):.2f}: at most that of K_A {WA:.2f} + {BARS['P7']:.2f}, and below that of K_A + 1 {WB:.2f}")):
            V.append(bool(ok)); L.append(f"   {v} {'PASS' if ok else 'FAIL'}  {pl:15s} {txt}")
        L.append("      reported: K_A " + str(dict(sorted(Counter(r["KA"] for r in R).items()))) + "; mean K bought at each rho " + "/".join(f"{np.mean([r['fleets'][f'rho{x:g}'] for r in R]):.2f}" for x in RHO) + f" (K_A {np.mean([r['KA'] for r in R]):.2f}); margin of the additional UAV median {np.median([r['mA'] for r in R]):.1f}, below {TAU:g} in {100*np.mean([r['mA'] < TAU for r in R]):.0f}%"
                 + "; excess cost of K_A " + "/".join(f"{ex[x]['KA'].mean():.2f}" for x in RHO) + ", of K_A + 1 " + "/".join(f"{ex[x]['KA+1'].mean():.2f}" for x in RHO))
    return L, V, res


def state(P, fn, write):
    """complete jobs (all rows present, identified with the seed); with write, incomplete ones are dropped from the file"""
    if not os.path.exists(fn): return 0, 0
    raw = open(fn).read(); hdr = ",".join(t19.FIELDS); body = [x for x in raw.split("\n")[1:] if x]
    if body and not raw.endswith("\n"): body = body[:-1]
    body = [x for x in body if len(x.split(",")) == len(t19.FIELDS)]; rows = list(csv.DictReader(io.StringIO("\n".join([hdr] + body)))); c = Counter(map(jk, rows))
    exp = {(j[0], j[1], j[2], j[3], float(j[4]), j[5], j[6], round(j[7], 1), float(j[8])): len(j[9]) + 1 for j in t19.jobs(P)}; good = {k for k, n in c.items() if exp.get(k) == n}
    if write:
        tmp = fn + ".tmp"; open(tmp, "w").write("\n".join([hdr] + [x for x, r in zip(body, rows) if jk(r) in good]) + "\n"); os.replace(tmp, fn)
    return len(good), len(c) - len(good)


def main():
    cmd = sys.argv[1]; procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    if cmd == "count": print({x: len(t19.jobs(P)) for x, P in PART.items()})
    elif cmd == "check":
        for x, P in PART.items(): print(x, "complete, incomplete jobs:", state(P, f_(x + "_runs.csv"), False), "of", len(t19.jobs(P)))
    elif cmd == "run":
        import fast_relay, fast_uavj
        fast_uavj.install(); fast_relay.install()                          # C loops, bit-identical to the Python code (fast_uavj.txt, fast_relay.txt)
        for x in [a for a in sys.argv[2:] if a in PART]:
            fn = f_(x + "_runs.csv"); print(x, "complete jobs kept, incomplete dropped:", state(PART[x], fn, True), flush=True)
            if os.path.exists(fn) and os.path.getsize(fn) < 300: os.remove(fn)
            t0 = time.time(); t19.run_all(t19.jobs(PART[x]), fn, procs); print(f"RUN COMPLETE {x} {(time.time() - t0) / 60:.0f} min", flush=True)
    elif cmd == "score":
        L = []; V = []; R = {}
        for x, P in PART.items():
            l, v, r = score([t19.load_runs(P, f_(x + "_runs.csv"))], procs, f"== TWC held-out test 25, part {x} (seeds {P['SEEDS']}; {P['CELLS'][0]})"); L += l; V += v; R.update(r); print("\n".join(l), flush=True)
        L.append(f"verdicts: {sum(V)}/{len(V)} pass"); print(L[-1]); open(f_("score.txt"), "w").write("\n".join(L) + "\n")
        with open(f_("choices.csv"), "w", newline="") as fh:
            wr = csv.writer(fh); nm = list(next(iter(R.values()))["fleets"]); wr.writerow(["planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env", "KA", "margin"] + ["buy_" + n for n in nm] + [f"{a}_{w}" for w in t19.FADED for a in ("Kw", "loss_KA", "loss_KA+1")])
            for k in sorted(R): r = R[k]; wr.writerow(list(k) + [r["KA"], round(r["mA"], 4)] + [r["fleets"][n] for n in nm] + [x for i in range(6) for x in (r["Kw"][i], round(r["loss"]["KA"][i], 5), round(r["loss"]["KA+1"][i], 5))])
    elif cmd == "dev":
        import heldout24_upper as h
        S = [(n, dict(t19.PART[p], SEEDS=[s]), f) for n, p, s, f in (("20a", "a", 252, "heldout20a_runs.csv"), ("22a", "a", 260, "heldout22a_runs.csv"), ("20b", "b", 253, "heldout20b_runs.csv"), ("22b", "b", 261, "heldout22b_runs.csv"))]
        S += [(f"21 s{s}", dict(t19.PART[p], SEEDS=[s]), f"heldout21{p}_s{s}_runs.csv") for p, ss in (("a", (254, 255, 256)), ("b", (257, 258, 259))) for s in ss] + [("24 " + x, P, f"heldout24_{x}_runs.csv") for x, P in h.PART.items()]
        out = []; pick = [a for a in sys.argv[2:] if a in {n for n, _, _ in S}]           # dev NAME.. replays only these and appends
        if pick: S = [x for x in S if x[0] in pick]; out = open(os.path.join(HERE, "dev_t25.txt")).read().rstrip("\n").split("\n")
        for name, P, path in S:
            l, v, _ = score([t19.load_runs(P, os.path.join(HERE, path))], procs, f"== DEV, SEEN runs of test {name}"); out += l; print("\n".join(l), flush=True); open(os.path.join(HERE, "dev_t25.txt"), "w").write("\n".join(out) + "\n")
        print("DEV DONE")


if __name__ == "__main__": main()

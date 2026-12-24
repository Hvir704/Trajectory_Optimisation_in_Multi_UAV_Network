"""Independent recompute of test 25: own loader, own model surface and priced ranking, own statistics; nothing is imported from heldout25_price, heldout24_upper or
heldout23_layout. At price 0 the pick is checked against heldout19_channels.screen. Written and registered before the runs.
  python twc/verify_heldout25.py > twc/verify_heldout25.txt"""
import csv, math, os, re, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as h19, channel_params as cp
FAD = ["F3", "F6", "F10", "R0", "U6", "IU"]; B = [.1, .2, .3, .35, .4, .5, .6, .7, .8, .9]; PRICES = [0.5, 2.0, 5.0, 10.0]
SEEDS = dict(a1={266, 267}, a2={268, 269}, b1={270}, b2={271})


def load(path):
    C = {}; J = {}
    for r in csv.DictReader(open(path)):
        k = (r["world"], r["planner"], int(r["seed"]), float(r["ga"]), int(r["K"]), round(float(r["Wa"])))
        if r["mode"] == "collect": assert k not in C; C[k] = float(r["J_del"]); idt = (r["layout"], int(r["M"]), float(r["Emax"]))
        else:
            q = k + (round(float(r["Wb"])), round(math.log10(float(r["Wb"]) * 10 ** (float(r["snr1km_db"]) / 10))), r["env"]); assert q not in J; J[q] = float(r["J_del"])
    return C, J, idt


def model(p, F, c, Ks, W, ga, gb, en, ch):
    """model age on the grid: J_c anchored at the simulated split 0.9 of each fleet, scaled by the energy-time fraction, plus the delivery penalty"""
    import theory_v35 as v35
    usable = (1 - p.rho) * p.Emax; load_ = F.wi_base.size * p.lam_bits; H = {}
    for K in Ks:
        cen = [F.pos[o].mean(axis=0) for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]; tc = 2 * float(np.mean([np.hypot(*(x - p.home)) for x in cen])) / p.v; fr = {}; C1 = {}
        for b in B:
            C1[b] = cp.c1_model(ch, b * W, ga, p, F, K); hov = min(load_ / (K * C1[b]), .95); fr[b] = max(1 - hov - tc * K * (p.Pf + (p.Ph - p.Pf) * hov) / usable, .02)
        for b in B: jc = c[(.9, K)] * fr[.9] / fr[b]; H[(b, K)] = jc + h19._pen(ch, p, F, K, C1[b], jc, (1 - b) * W, gb, en)
    return H


def pick(J, H, lim, price=0.0):
    s = lambda d, q: math.log(d[q]) + price * q[1] / 100; q9 = [q for q in J if q[0] == .9 and q[1] <= lim]; o = sorted((q for q in J if q[0] != .9 and q[1] <= lim), key=lambda q: (s(H, q), q))[:10]
    return min(q9 + o, key=lambda q: (s(J, q), q))


def one(a):
    from theory_v3 import field
    h19._setup(); (pl, s, ga, W, g, en), idt, cu, c = a; p, F = field(*idt, h19.side(idt[0]), s); gb = 10.0 ** g; Ks = sorted({q[1] for q in cu["N"]}); N = cu["N"]; H = {"N": model(p, F, c["N"], Ks, W, ga, gb, en, None)}; lim = min(max(pick(N, H["N"], Ks[-1], r)[1] for r in [0.0] + PRICES) + 1, Ks[-1]); H.update({w: model(p, F, c[w], [K for K in Ks if K <= lim], W, ga, gb, en, h19.CH[w]) for w in FAD})
    assert pick(N, H["N"], Ks[-1]) == h19.screen(p, F, N, c["N"], W, ga, gb, en, None)[0]
    row = lambda d, K: 100 * math.log(min(d[(b, K)] for b in B)); L = lambda w, K: 100 * math.log(cu[w][pick(cu[w], H[w], K)] / min(cu[w].values()))
    V = {K: [100 * math.log(min(v for q, v in cu[w].items() if q[1] <= K) / min(cu[w].values())) for w in FAD] for K in Ks}
    KA = pick(N, H["N"], Ks[-1])[1]; m = row(N, KA + 1) - row(N, KA) if KA < Ks[-1] else math.inf; up = min(KA + 1, Ks[-1]); G = up if m < 5 else KA
    o = dict(cap=[L(w, KA) for w in FAD], one=[L(w, up) for w in FAD], gate=[L(w, G) for w in FAD], m=m, ex=[])
    o["w1"] = list(np.subtract(V[KA], V[KA + 1])) if KA + 1 in V else [np.nan] * 6; o["w0"] = list(np.subtract(V[KA - 1], V[KA])) if KA - 1 in V else [np.nan] * 6
    for r in PRICES:
        K = pick(N, H["N"], Ks[-1], r)[1]
        if r <= 1 and K < Ks[-1] and row(N, K + 1) - row(N, K) + r < 5: K += 1
        o["ex"].append(r * K + np.mean([L(w, K) for w in FAD]) - min(r * k + np.mean(V[k]) for k in Ks))
    for n, K, x in (("e0", KA, o["cap"]), ("e1", up, o["one"])): o[n] = [r * K + np.mean(x) - min(r * k + np.mean(V[k]) for k in Ks) for r in PRICES]
    return pl, o


if __name__ == "__main__":
    txt = open(os.path.join(HERE, "heldout25_score.txt")).read().split("== ")[1:]; ok = tot = 0
    for part, seeds in SEEDS.items():
        C, J, idt = load(os.path.join(HERE, f"heldout25_{part}_runs.csv")); sd = sorted({k[2] for k in C}); assert set(sd) == seeds; Ks = sorted({k[4] for k in C}); G = [(b, K) for b in B for K in Ks]; T = []
        for pl in ("cyc", "cluster_patrol"):
            for s in sd:
                for ga in sorted({k[3] for k in C}):
                    for W in (2e5, 1e6):
                        for gb in sorted({k[7] for k in J}):
                            for en in sorted({k[8] for k in J}):
                                cu = {w: {(b, K): J[(w, pl, s, ga, K, round(b * W), round((1 - b) * W), gb, en)] for b, K in G} for w in ["N"] + FAD}
                                T.append(((pl, s, ga, W, gb, en), idt, cu, {w: {(b, K): C[(w, pl, s, ga, K, round(b * W))] for b, K in G} for w in ["N"] + FAD}))
        with Pool(2) as P: res = P.map(one, T, chunksize=2)
        block = next(x for x in txt if f"part {part} " in x)
        for pl in ("cyc", "cluster_patrol"):
            R = [o for q, o in res if q == pl]; A = lambda n: np.array([o[n] for o in R]); far = A("m") >= 20; w1 = A("w1"); f1 = w1[far].mean() if far.any() else 0.0; ex = A("ex").mean(0); e0 = A("e0").mean(0); e1 = A("e1").mean(0)
            for v, good, t in (("P1", A("one").mean() <= .3, f"mean loss {A('one').mean():.2f} <= 0.30 (max {A('one').max():.1f}); without it {A('cap').mean():.2f} "), ("P2", A("gate").mean() <= .3, f"mean loss {A('gate').mean():.2f} <= 0.30"),
                               ("P3", np.nanmean(w1) <= 1, f"is worth {np.nanmean(w1):.3f} on average"), ("P4", f1 <= .05, f"({far.sum()} questions) it is worth {f1:.3f} <="), ("P5", np.nanmean(A("w0")) >= 5, f"is worth {np.nanmean(A('w0')):.2f} on average"),
                               ("P6", ex.mean() <= 1, f": {ex.mean():.2f} <= 1.0 (by rho " + "/".join(f"{x:.2f}" for x in ex) + ")"),
                               ("P7", ex.mean() <= e0.mean() + .1 and ex.mean() < e1.mean(), f"for K_rho {ex.mean():.2f}: at most that of K_A {e0.mean():.2f} + 0.10, and below that of K_A + 1 {e1.mean():.2f}")):
                l = re.search(rf"{v} (PASS|FAIL)\s+{pl}\s+(.*)", block); same = (l.group(1) == "PASS") == bool(good) and t in l.group(2); ok += same; tot += 1
                print(f"part {part} {pl:15s} {v} {'PASS' if good else 'FAIL'} {t} {'agrees' if same else 'DIFFERS: ' + l.group(0)}", flush=True)
    print(f"{ok}/{tot} verdicts and values agree with the registered scorer")

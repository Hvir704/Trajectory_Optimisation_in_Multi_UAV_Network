"""Independent recompute of test 24 (own loader and statistics; Algorithm 2 through heldout19_channels.screen on the grids cut at the fleet limit, not
through heldout24_upper's surface and scr). Written and registered before the runs.   python twc/verify_heldout24.py > twc/verify_heldout24.txt"""
import csv, math, os, re, sys
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as h19
FAD = ["F3", "F6", "F10", "R0", "U6", "IU"]; B = [.1, .2, .3, .35, .4, .5, .6, .7, .8, .9]


def load(path):
    C = {}; J = {}
    for r in csv.DictReader(open(path)):
        k = (r["world"], r["planner"], int(r["seed"]), float(r["ga"]), int(r["K"]), round(float(r["Wa"])))
        if r["mode"] == "collect": assert k not in C; C[k] = float(r["J_del"]); idt = (r["layout"], int(r["M"]), float(r["Emax"]))
        else:
            q = k + (round(float(r["Wb"])), round(math.log10(float(r["Wb"]) * 10 ** (float(r["snr1km_db"]) / 10))), r["env"]); assert q not in J; J[q] = float(r["J_del"])
    return C, J, idt


def one(a):
    from theory_v3 import field
    h19._setup(); (pl, s, ga, W, gb, en), idt, cu, c = a; p, F = field(*idt, h19.side(idt[0]), s); cut = lambda d, K: {q: v for q, v in d.items() if q[1] <= K}
    go = lambda w, K: cu[w][h19.screen(p, F, cut(cu[w], K), cut(c[w], K), W, ga, 10.0 ** gb, en, h19.CH[w])[0]]
    KA = h19.screen(p, F, cu["N"], c["N"], W, ga, 10.0 ** gb, en, None)[0][1]; o = []
    for w in FAD:
        lo = min(cu[w].values()); kb = min(cu[w], key=lambda q: (cu[w][q], q))[1]; o.append((go(w, KA) / lo - 1, go(w, KA + 1) / lo - 1, min(v for q, v in cu[w].items() if q[1] == KA) / lo - 1, kb > KA))
    return pl, o


if __name__ == "__main__":
    txt = open(os.path.join(HERE, "heldout24_score.txt")).read().split("== ")[1:]; ok = tot = 0
    for part, seeds in (("u1", {263, 264}), ("u2", {265})):
        C, J, idt = load(os.path.join(HERE, f"heldout24_{part}_runs.csv")); sd = sorted({k[2] for k in C}); assert set(sd) == seeds; Ks = sorted({k[4] for k in C}); G = [(b, K) for b in B for K in Ks]; T = []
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
            a = 100 * np.array([o for q, o in res if q == pl], float).reshape(-1, 4); m = a.mean(0)
            for v, good, s in (("U1", m[0] <= .75, f"mean loss {m[0]:.2f}% <="), ("U2", m[0] <= max(m[2] / 2, .5), f"{m[0]:.2f}% against {m[2]:.2f}%"), ("U3", m[1] <= .3, f"mean loss {m[1]:.2f}% <="), ("U4", m[3] <= 10, f"in {m[3]:.1f}% <=")):
                l = re.search(rf"{v} (PASS|FAIL)\s+{pl}\s+(.*)", block); same = (l.group(1) == "PASS") == bool(good) and s in l.group(2); ok += same; tot += 1
                print(f"part {part} {pl:15s} {v} {'PASS' if good else 'FAIL'} {s} {'agrees' if same else 'DIFFERS: ' + l.group(0)}")
    print(f"{ok}/{tot} verdicts and values agree with the registered scorer")

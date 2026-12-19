"""Independent recompute of test 21 (HELDOUT21_SEEDS.md). Uses verify_heldout20's own CSV loader (load) and repeats its
regret code here; does not import heldout21_seeds.py, heldout20_twostage.py or heldout19_channels' scorer.
heldout19_channels is imported only for screen() (Algorithm 2, the registered rule) and side(); field() from theory_v3.
  python twc/verify_heldout21.py a|b > twc/verify_heldout21{a,b}.txt
Compares every value with heldout21{a,b}_choices.csv and every verdict with heldout21{a,b}_score.txt."""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import verify_heldout20 as v20

SEEDS = {"a": [254, 255, 256], "b": [257, 258, 259]}


def best_key(d): return sorted(d.items(), key=lambda kv: (kv[1], kv[0]))[0][0]


def one_seed(path):
    import heldout19_channels as h19
    from theory_v3 import field
    rel, col = v20.load(path); out = []; FC = {}
    W = v20.WORLDS; FA = v20.FADED
    for key in [k for k in sorted(rel["N"]) if all(k in rel[w] and len(rel[w][k]) == len(rel["N"][k]) for w in W)]:
        pl, lay, M, E, s, ga, Wt, gb, env = key
        J = {w: rel[w][key] for w in W}
        reg = {w: {x: J[w][x] / min(J[w].values()) - 1 for x in J[w]} for w in W}
        X = sorted(J["N"]); Ks = sorted({k for _, k in X}); bN, KN = best_key(J["N"])
        if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, h19.side(lay), s)
        p, F = FC[(lay, M, E, s)]
        KA = h19.screen(p, F, J["N"], col["N"][key[:7]], Wt, ga, gb, env, None)[0][1]
        t1 = [reg[w][(min([b for b, k in X if k == KA], key=lambda b: (J[w][(b, KA)], b)), KA)] for w in FA]
        P1 = min(max(reg[w][x] for w in W) for x in X)
        m2 = {K: max(min(reg[w][x] for x in X if x[1] == K) for w in W) for K in Ks}
        K2 = min(Ks, key=lambda K: (m2[K], K))
        out.append((key, P1, K2 == KN, m2[KN], max(min(reg[w][x] for x in X if x[0] == bN) for w in W), t1))
    stab = {w: [0, 0] for w in FA}
    for inst in sorted(col["N"]):
        for b in v20.BETAS:
            Ks = sorted(k for bb, k in col["N"][inst] if bb == b)
            if len(Ks) < 3: continue
            kn = min(Ks, key=lambda K: (col["N"][inst][(b, K)], K))
            for w in FA:
                cw = col[w].get(inst, {})
                if all((b, K) in cw for K in Ks):
                    stab[w][0] += min(Ks, key=lambda K: (cw[(b, K)], K)) == kn; stab[w][1] += 1
    return out, stab


def main(part):
    allq = []; per = {}; stab = {w: [0, 0] for w in v20.FADED}
    for s in SEEDS[part]:
        out, st = one_seed(os.path.join(HERE, f"heldout21{part}_s{s}_runs.csv")); per[s] = out; allq += out
        for w in v20.FADED: stab[w][0] += st[w][0]; stab[w][1] += st[w][1]
    ver = []
    for pl in ("cyc", "cluster_patrol"):
        rr = [o for o in allq if o[0][0] == pl]
        if not rr: continue
        t1 = np.mean([x for o in rr for x in o[5]]); P1 = np.median([o[1] for o in rr]); k2 = np.mean([o[2] for o in rr])
        ff = np.mean([o[3] for o in rr]); sf = np.mean([o[4] for o in rr])
        ver += [(pl, "T1", t1 <= 0.015), (pl, "T2", P1 >= 0.010), (pl, "T3", k2 >= 0.85), (pl, "T4", ff < sf)]
        ver.append((pl, "S1", all(np.mean([x for o in per[s] if o[0][0] == pl for x in o[5]]) <= 0.015 for s in SEEDS[part])))
        print(f"{pl}: T1 {t1:.6f} T2 {P1:.6f} T3 {k2:.6f} fleet fixed {ff:.6f} split fixed {sf:.6f}")
    for w in v20.FADED:
        a, n = stab[w]; ver.append(("both", f"T5 {w}", n > 0 and a / n >= 0.60)); print(f"T5 {w}: {a}/{n}")
    print(f"verdicts: {sum(v[2] for v in ver)}/{len(ver)} pass")
    reg_v = {}
    for line in open(os.path.join(HERE, f"heldout21{part}_score.txt")):
        t = line.split()
        if len(t) > 3 and (t[1].startswith("T") or t[1] == "S1"):
            lab = t[1] if t[1] != "T5" else "T5 " + t[2]; st = t[2] if t[1] != "T5" else t[3]; reg_v[(t[0], lab)] = st
    agree = sum(reg_v.get((pl, v)) == ("PASS" if ok else "FAIL") for pl, v, ok in ver)
    mine = {}
    for o in allq: mine[(o[0][0], o[0][1], int(o[0][4]), round(float(o[0][5])), round(float(o[0][6])), round(float(o[0][7])), o[0][8])] = o
    mism = n = 0
    for r in csv.DictReader(open(os.path.join(HERE, f"heldout21{part}_choices.csv"))):
        k = (r["planner"], r["layout"], int(r["seed"]), round(float(r["ga"])), round(float(r["Wt"])), round(float(r["gb"])), r["env"])
        o = mine.get(k)
        if o is None: mism += 1; continue
        a = [o[1], int(o[2]), o[3], o[4]] + list(o[5])
        b = [float(r["P1"]), int(r["K2eq"]), float(r["fleet_fixed"]), float(r["split_fixed"])] + [float(r[f"t1_{w}"]) for w in v20.FADED]
        n += 1; mism += any(abs(x - y) > 1e-5 for x, y in zip(a, b))
    print(f"registered scorer: {agree}/{len(ver)} verdicts agree; questions compared {n}, mismatches {mism}")


if __name__ == "__main__":
    main(sys.argv[1])

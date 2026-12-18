"""Independent recompute of test 20's verdicts (protocol HELDOUT20_TWOSTAGE.md). Own CSV loader and regret code; does
not import heldout20_twostage.py. heldout19_channels is imported only for screen() (Algorithm 2, the registered rule)
and side(); field() from theory_v3.
  python twc/verify_heldout20.py a|b [runs.csv] > twc/verify_heldout20{a,b}.txt
Compares every value with heldout20{a,b}_choices.csv and every verdict with heldout20{a,b}_score.txt."""
import csv, math, os, sys
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)

BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
WORLDS = ["N", "F3", "F6", "F10", "R0", "U6", "IU"]; FADED = WORLDS[1:]
WTS = [2e5, 1e6]


def load(path):
    rel = defaultdict(lambda: defaultdict(dict)); col = defaultdict(lambda: defaultdict(dict))
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            Wa = float(r["Wa"]); K = int(r["K"])
            inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]))
            for Wt in WTS:
                hit = [b for b in BETAS if abs(b * Wt - Wa) <= 0.5]
                if not hit: continue
                b = hit[0]
                if r["mode"] == "collect":
                    col[r["world"]][inst + (Wt,)][(b, K)] = float(r["J_del"])
                elif r["mode"] == "relay":
                    Wb = float(r["Wb"])
                    if abs(Wb - (1 - b) * Wt) >= 1: continue
                    gb = float(10 ** round(math.log10(10 ** (float(r["snr1km_db"]) / 10) * Wb)))
                    rel[r["world"]][inst + (Wt, gb, r["env"])][(b, K)] = float(r["J_del"])
    return rel, col


def best_key(d): return sorted(d.items(), key=lambda kv: (kv[1], kv[0]))[0][0]


def main(part, runs=None):
    import numpy as np
    import heldout19_channels as h19
    from theory_v3 import field
    runs = runs or os.path.join(HERE, f"heldout20{part}_runs.csv")
    rel, col = load(runs)
    out = []; FC = {}
    keys = [k for k in sorted(rel["N"]) if all(k in rel[w] and len(rel[w][k]) == len(rel["N"][k]) for w in WORLDS)]
    for key in keys:
        pl, lay, M, E, s, ga, Wt, gb, env = key
        J = {w: rel[w][key] for w in WORLDS}
        reg = {w: {x: J[w][x] / min(J[w].values()) - 1 for x in J[w]} for w in WORLDS}
        X = sorted(J["N"]); Ks = sorted({k for _, k in X})
        bN, KN = best_key(J["N"])
        if (lay, M, E, s) not in FC: FC[(lay, M, E, s)] = field(lay, M, E, h19.side(lay), s)
        p, F = FC[(lay, M, E, s)]
        KA = h19.screen(p, F, J["N"], col["N"][key[:7]], Wt, ga, gb, env, None)[0][1]
        t1 = []
        for w in FADED:
            bb = min([b for b, k in X if k == KA], key=lambda b: (J[w][(b, KA)], b)); t1.append(reg[w][(bb, KA)])
        P1 = min(max(reg[w][x] for w in WORLDS) for x in X)
        m2 = {K: max(min(reg[w][x] for x in X if x[1] == K) for w in WORLDS) for K in Ks}
        K2 = min(Ks, key=lambda K: (m2[K], K))
        ff = m2[KN]; sf = max(min(reg[w][x] for x in X if x[0] == bN) for w in WORLDS)
        out.append((key, P1, K2 == KN, ff, sf, t1))
    stab = {w: [0, 0] for w in FADED}
    for inst in sorted(col["N"]):
        for b in BETAS:
            Ks = sorted(k for bb, k in col["N"][inst] if bb == b)
            if len(Ks) < 3: continue
            kn = min(Ks, key=lambda K: (col["N"][inst][(b, K)], K))
            for w in FADED:
                cw = col[w].get(inst, {})
                if all((b, K) in cw for K in Ks):
                    stab[w][0] += min(Ks, key=lambda K: (cw[(b, K)], K)) == kn; stab[w][1] += 1
    L = [f"Independent recompute of test 20{part} from {os.path.basename(runs)}: {len(out)} questions"]
    ver = []
    for pl in ("cyc", "cluster_patrol"):
        rr = [o for o in out if o[0][0] == pl]
        if not rr: continue
        t1 = float(np.mean([x for o in rr for x in o[5]])); P1 = float(np.median([o[1] for o in rr]))
        k2 = float(np.mean([o[2] for o in rr])); ff = float(np.mean([o[3] for o in rr])); sf = float(np.mean([o[4] for o in rr]))
        ver += [(pl, "T1", t1 <= 0.015, t1), (pl, "T2", P1 >= 0.010, P1), (pl, "T3", k2 >= 0.85, k2), (pl, "T4", ff < sf, ff - sf)]
    for w in FADED:
        a, n = stab[w]; ver.append(("both", f"T5 {w}", n > 0 and a / n >= 0.60, a / max(n, 1)))
    for pl, v, ok, val in ver: L.append(f"{pl:15s} {v:6s} {'PASS' if ok else 'FAIL'}  value {val:.6f}")
    L.append(f"verdicts: {sum(v[2] for v in ver)}/{len(ver)} pass")
    # comparison with the registered scorer's outputs
    sc = os.path.join(HERE, f"heldout20{part}_score.txt"); ch = os.path.join(HERE, f"heldout20{part}_choices.csv")
    if runs.endswith(f"heldout20{part}_runs.csv") and os.path.exists(sc) and os.path.exists(ch):
        reg_v = {}
        for line in open(sc):
            parts = line.split()
            if len(parts) > 3 and parts[1].startswith("T"):
                lab = parts[1] if parts[1] != "T5" else "T5 " + parts[2]
                st = parts[2] if parts[1] != "T5" else parts[3]
                reg_v[(parts[0], lab)] = st
        agree = sum(reg_v.get((pl, v)) == ("PASS" if ok else "FAIL") for pl, v, ok, _ in ver)
        mine = {tuple(str(x) for x in o[0]): o for o in out}; mism = 0; n = 0
        for r in csv.DictReader(open(ch)):
            k = tuple(r[c] for c in ("planner", "layout", "M", "Emax", "seed", "ga", "Wt", "gb", "env"))
            o = next((v for kk, v in mine.items() if kk[0] == k[0] and kk[1] == k[1] and abs(float(kk[5]) - float(k[5])) < 1
                      and abs(float(kk[6]) - float(k[6])) < 1 and abs(float(kk[7]) - float(k[7])) < 1 and kk[8] == k[8]), None)
            if o is None: mism += 1; continue
            vals = [o[1], int(o[2]), o[3], o[4]] + list(o[5])
            reg_vals = [float(r["P1"]), int(r["K2eq"]), float(r["fleet_fixed"]), float(r["split_fixed"])] + [float(r[f"t1_{w}"]) for w in FADED]
            n += 1; mism += any(abs(a - b) > 1e-5 for a, b in zip(vals, reg_vals))
        L.append(f"registered scorer: {agree}/{len(ver)} verdicts agree; questions compared {n}, mismatches {mism}")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)

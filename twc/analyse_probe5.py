"""Probe 5b, simulator analysis.
Usage: python twc/analyse_probe5.py twc/probe5_shadow_runs.csv [SUR_HET.csv]
Baseline (no shadowing) = twc/heldout_link_c4_runs.csv. Per instance and link:
  K*_none, K*_het (simulated C4 optima), moved, decision cost  J_het(K*_none) / min J_het - 1,
  J ratio min J_het / min J_none.
If SUR_HET.csv (surrogate_c4_shadow output on seeds 100-104) is given: regret on the simulated heterogeneous curve of
the heterogeneous surrogate's K_hat, of its 'none' K_hat (= surrogate_c4_ovf), and of its 'matched' K_hat."""
import csv, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def curves(rows, shadow=None):
    c = defaultdict(dict)
    for r in rows:
        if shadow is not None and r.get("shadow", "none") != shadow: continue
        c[(r["layout"], r["M"], r["C1"], r["seed"], r["link"])][int(r["K"])] = float(r["J"])
    return c


def argmin(cu): return min(cu, key=lambda k: (cu[k], k))


base = curves(csv.DictReader(open(os.path.join(HERE, "heldout_link_c4_runs.csv"))))
rows = list(csv.DictReader(open(sys.argv[1])))
sur = None
if len(sys.argv) > 2:
    sur = {}
    for r in csv.DictReader(open(sys.argv[2])):
        lk = {"shared": "shared_ps"}.get(r["link"], r["link"])
        sur[(r["layout"], r["M"], r["C1"], r["seed"], lk, r["scen"], r["variant"])] = \
            int(r["K_hat"]) if r["K_hat"] not in ("", "None") else None

for scen in sorted({r["shadow"] for r in rows}):
    het = curves(rows, scen)
    print(f"\n== {scen}")
    for link in ["fixed", "shared_ps", "reserved"]:
        dK, cost, ratio, edge, n_inc = [], [], [], 0, 0
        per = defaultdict(list); sr = defaultdict(list)
        for key, ch in sorted(het.items()):
            if key[4] != link: continue
            cb = base.get(key)
            if not cb or set(ch) != set(cb): n_inc += 1; continue
            kb, kh = argmin(cb), argmin(ch)
            if kh in (min(ch), max(ch)) and kh > 2: edge += 1
            dK.append(kh - kb); c = ch[kb] / ch[kh] - 1; cost.append(c); ratio.append(ch[kh] / cb[kb])
            per[key[0] + key[1] + "@" + key[2][:3]].append((kh - kb, c))
            if sur is not None:
                for var, s in [("het", scen), ("none", "none"), ("matched", scen)]:
                    vv = "het" if var == "none" else var
                    k = sur.get(key[:5] + (s, vv))
                    if k is None: continue
                    k = min(max(k, min(ch)), max(ch))          # below/above the swept range: score at its edge
                    sr[var].append(ch[k] / ch[kh] - 1)
        if not dK: continue
        dK = np.array(dK); cost = np.array(cost)
        print(f"  {link:9s} n={len(dK)}{' (incomplete ' + str(n_inc) + ')' if n_inc else ''}: optimum moved "
              f"{np.mean(dK != 0) * 100:.0f}% (|dK|>1 {np.mean(np.abs(dK) > 1) * 100:.0f}%, median {np.median(dK):+.0f}, "
              f"range {dK.min():+d}..{dK.max():+d}); cost of sizing without shadowing: mean {cost.mean() * 100:+.1f}%, "
              f"median {np.median(cost) * 100:+.1f}%, p90 {np.percentile(cost, 90) * 100:+.1f}%, max {cost.max() * 100:+.1f}%, "
              f">5% in {np.mean(cost > 0.05) * 100:.0f}%; min J het/none median {np.median(ratio):.3f} "
              f"({min(ratio):.3f}-{max(ratio):.3f}); optimum on top edge {edge}")
        print("     per cell (moved, mean cost): " + "  ".join(
            f"{c} {sum(1 for d, _ in v if d)}/{len(v)} {np.mean([x for _, x in v]) * 100:+.1f}%" for c, v in sorted(per.items())))
        if sur is not None:
            print("     surrogate K_hat regret on the simulated shadowed curve: " + "  ".join(
                f"{v}: mean {np.mean(x) * 100:+.1f}% median {np.median(x) * 100:+.1f}% max {np.max(x) * 100:+.1f}% (n {len(x)})"
                for v, x in sr.items()))

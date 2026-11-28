"""Probe 5b analysis: heterogeneous link (het) vs no shadowing (none) and vs the matched homogeneous link (matched).
Usage: python twc/analyse_shadow.py twc/surrogate_c4_shadow_a.csv twc/surrogate_c4_shadow_b.csv"""
import csv, sys
from collections import defaultdict
import numpy as np

rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
idx = {(r["layout"], r["M"], r["C1"], r["seed"], r["scen"], r["variant"], r["link"]): r for r in rows}
inst = sorted({(r["layout"], r["M"], r["C1"], r["seed"]) for r in rows})
print(f"{len(rows)} rows, {len(inst)} instances")


def k(r): return int(r["K_hat"]) if r and r["K_hat"] not in ("", "None") else None
def J(r): return float(r["J_hat"]) if r and r["J_hat"] not in ("", "None") else None


for scen in ["sh4", "sh8", "dense", "high"]:
    hm = [float(r["rho_hm"]) for r in rows if r["scen"] == scen and r["variant"] == "het" and r["link"] == "fixed"]
    mn = [float(r["rho_min"]) for r in rows if r["scen"] == scen and r["variant"] == "het" and r["link"] == "fixed"]
    print(f"\n== {scen}: rate factor harmonic mean median {np.median(hm):.3f} (range {min(hm):.3f}-{max(hm):.3f}), "
          f"min over sensors median {np.median(mn):.3f}")
    for link in ["fixed", "shared", "reserved"]:
        d_none, d_match, jr, js, miss = [], [], [], [], 0
        per = defaultdict(list)
        for i in inst:
            h = idx.get(i + (scen, "het", link)); n = idx.get(i + ("none", "het", link)); m = idx.get(i + (scen, "matched", link))
            if None in (k(h), k(n), k(m)): miss += 1; continue
            d_none.append(k(h) - k(n)); d_match.append(k(h) - k(m))
            jr.append(J(h) / J(m)); js.append(int(h["j_hat"]) - int(m["j_hat"]))
            per[i[0]].append(k(h) - k(m))
        a = np.array(d_none); b = np.array(d_match)
        print(f"  {link:8s} n={len(a)} (missing {miss})  vs none: moved {np.mean(a != 0) * 100:.0f}% "
              f"(|dK|>1 {np.mean(np.abs(a) > 1) * 100:.0f}%, median {np.median(a):+.0f}, range {a.min():+d}..{a.max():+d})"
              f" | vs matched: moved {np.mean(b != 0) * 100:.0f}% (|dK|>1 {np.mean(np.abs(b) > 1) * 100:.0f}%, "
              f"median {np.median(b):+.0f}, range {b.min():+d}..{b.max():+d}); J het/matched median {np.median(jr):.3f} "
              f"(range {min(jr):.3f}-{max(jr):.3f}); extra stranded median {np.median(js):+.0f} (max {max(js):+d})")
        print("           per layout, moved vs matched: " +
              "  ".join(f"{L} {np.mean(np.array(v) != 0) * 100:.0f}%" for L, v in sorted(per.items())))

# decision cost: size the fleet ignoring heterogeneity (K_hat of 'none' / 'matched'), pay the heterogeneous curve
import json
print("\nCost of ignoring heterogeneity, on the heterogeneous surrogate curve: J_het(K_hat_baseline)/min J_het - 1")
for scen in ["sh4", "sh8", "dense", "high"]:
    for link in ["fixed", "shared", "reserved"]:
        out = {}
        for base in ["none", "matched"]:
            reg = []
            for i in inst:
                h = idx.get(i + (scen, "het", link)); b = idx.get(i + (base, "het", link) if base == "none" else i + (scen, base, link))
                if None in (k(h), k(b)): continue
                cu = {int(q): v for q, v in json.loads(h["curve"]).items()}
                jb = cu.get(k(b))
                reg.append(np.inf if jb is None else jb / min(cu.values()) - 1)
            reg = np.array(reg); fin = reg[np.isfinite(reg)]
            out[base] = (f"mean {fin.mean() * 100:+.1f}%, median {np.median(fin) * 100:+.1f}%, p90 "
                         f"{np.percentile(fin, 90) * 100:+.1f}%, max {fin.max() * 100:+.1f}%, >5%: {np.mean(reg > 0.05) * 100:.0f}%"
                         + (f", infeasible {int((~np.isfinite(reg)).sum())}" if (~np.isfinite(reg)).any() else ""))
        print(f"  {scen:5s} {link:8s} K from none: {out['none']} | K from matched: {out['matched']}")

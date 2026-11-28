"""Probe 6b analysis: C4 under frequency reuse vs the uncontended fixed link and the orthogonal shared band (both from
twc/heldout_link_c4_runs.csv, seeds 100-104). Usage: python twc/analyse_probe6.py twc/probe6_reuse_runs.csv [SUR.csv]
SUR.csv (optional): probe_reuse.py output on seeds 100-104; scores its K_hat for each (SNR, S) on the simulated curve."""
import csv, json, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def curves(rows, f):
    c = defaultdict(dict)
    for r in rows:
        if f(r): c[(r["layout"], r["M"], r["C1"], r["seed"])][int(r["K"])] = float(r["J"])
    return c


def am(cu): return min(cu, key=lambda k: (cu[k], k))


base = list(csv.DictReader(open(os.path.join(HERE, "heldout_link_c4_runs.csv"))))
fixed = curves(base, lambda r: r["link"] == "fixed"); shared = curves(base, lambda r: r["link"] == "shared_ps")
rows = list(csv.DictReader(open(sys.argv[1])))
sur = {}
if len(sys.argv) > 2:
    for r in csv.DictReader(open(sys.argv[2])):
        if r["K_hat"] in ("", "None"): continue
        sur[(r["layout"], r["M"], r["C1"], r["seed"], float(r["snr0_db"]), r["link"])] = int(r["K_hat"])
for cfg in sorted({(float(r["snr0_db"]), int(r["S"])) for r in rows}):
    ru = curves(rows, lambda r: (float(r["snr0_db"]), int(r["S"])) == cfg)
    jr, js, dk, cost, edge, hm, reg_s, reg_f = [], [], [], [], 0, [], [], []
    per = defaultdict(list)
    for key, cu in sorted(ru.items()):
        cf = fixed[key]
        if set(cu) != set(cf): continue
        kr, kf = am(cu), am(cf)
        if kr == max(cu) and kr > 2: edge += 1
        jr.append(cu[kr] / cf[kf]); dk.append(kr - kf); cost.append(cu[kf] / cu[kr] - 1)
        if key in shared: js.append(shared[key][am(shared[key])] / cf[kf])
        per[key[0] + key[1] + "@" + key[2][:3]].append(cu[kr] / cf[kf])
        Hs = [float(r["H_meas"]) for r in rows if (r["layout"], r["M"], r["C1"], r["seed"]) == key
              and (float(r["snr0_db"]), int(r["S"])) == cfg and int(r["K"]) == kr]
        hm += Hs
        k_s = sur.get(key + (cfg[0], f"reuse{cfg[1]}"))
        if k_s is not None:
            k_s = min(max(k_s, min(cu)), max(cu)); reg_s.append(cu[k_s] / cu[kr] - 1)
        k_f = sur.get(key + (cfg[0], "fixed"))
        if k_f is not None:
            k_f = min(max(k_f, min(cu)), max(cu)); reg_f.append(cu[k_f] / cu[kr] - 1)
    if not jr: continue
    jr = np.array(jr); dk = np.array(dk); cost = np.array(cost)
    print(f"\n== SNR0 {cfg[0]:.0f} dB, S = {cfg[1]}: n = {len(jr)}, optimum on top edge {edge}")
    print(f"   min J reuse / min J fixed: median {np.median(jr):.3f} (range {jr.min():.3f}-{jr.max():.3f}); "
          f"orthogonal shared / fixed on the same instances: median {np.median(js):.3f} ({min(js):.3f}-{max(js):.3f})")
    print(f"   K*_reuse - K*_fixed: moved {np.mean(dk != 0) * 100:.0f}% (|dK|>1 {np.mean(np.abs(dk) > 1) * 100:.0f}%, "
          f"range {dk.min():+d}..{dk.max():+d}); cost of sizing with K*_fixed: mean {cost.mean() * 100:+.1f}%, "
          f"max {cost.max() * 100:+.1f}%, >5% in {np.mean(cost > 0.05) * 100:.0f}%")
    print("   per cell (median J reuse/fixed): " + "  ".join(f"{c} {np.median(v):.3f}" for c, v in sorted(per.items())))
    if reg_s:
        print(f"   surrogate regret on the simulated reuse curve: reuse-aware K_hat mean {np.mean(reg_s) * 100:+.1f}% "
              f"(max {np.max(reg_s) * 100:+.1f}%, n {len(reg_s)}); fixed-link K_hat mean {np.mean(reg_f) * 100:+.1f}% "
              f"(max {np.max(reg_f) * 100:+.1f}%)")

"""Probe 6a analysis. Usage: python twc/analyse_reuse.py twc/probe_reuse.csv"""
import csv, sys
from collections import defaultdict
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
d = defaultdict(dict)
for r in rows:
    if r["K_hat"] in ("", "None"): continue
    d[(r["layout"], r["M"], r["C1"], r["seed"], r["snr0_db"])][r["link"]] = r
for snr in sorted({k[4] for k in d}, key=float):
    keys = [k for k in d if k[4] == snr]
    sstar, j1, jbest, jsh, jres, dk1, dkb, r1 = [], [], [], [], [], [], [], []
    for k in keys:
        v = d[k]; fx = float(v["fixed"]["J_hat"]); Kf = int(v["fixed"]["K_hat"])
        reu = {int(n[5:]): v[n] for n in v if n.startswith("reuse")}
        S = min(reu, key=lambda s: float(reu[s]["J_hat"]))
        sstar.append(S); jbest.append(float(reu[S]["J_hat"]) / fx); j1.append(float(reu[1]["J_hat"]) / fx)
        dk1.append(int(reu[1]["K_hat"]) - Kf); dkb.append(int(reu[S]["K_hat"]) - Kf); r1.append(float(reu[1]["Rmean_over_C1"]))
        if "shared" in v: jsh.append(float(v["shared"]["J_hat"]) / fx)
        if "reserved" in v: jres.append(float(v["reserved"]["J_hat"]) / fx)
    c = np.bincount(sstar, minlength=5)
    print(f"SNR0 {snr} dB, n={len(keys)}: best S counts {dict((s, int(c[s])) for s in range(1, 5))}")
    print(f"   J / J_fixed (median, range): reuse S=1 {np.median(j1):.3f} ({min(j1):.3f}-{max(j1):.3f}); best S "
          f"{np.median(jbest):.3f} ({min(jbest):.3f}-{max(jbest):.3f}); orthogonal shared {np.median(jsh):.3f} "
          f"({min(jsh):.3f}-{max(jsh):.3f}); reserved {np.median(jres):.3f}")
    print(f"   K shift vs fixed: S=1 moved {np.mean(np.array(dk1) != 0) * 100:.0f}% (range {min(dk1):+d}..{max(dk1):+d}); "
          f"best S moved {np.mean(np.array(dkb) != 0) * 100:.0f}% (range {min(dkb):+d}..{max(dkb):+d}); "
          f"S=1 rate/C1 at K_hat median {np.median(r1):.2f} ({min(r1):.2f}-{max(r1):.2f})")
    for L in ["paper", "ring", "core"]:
        kk = [k for k in keys if k[0] == L]
        print(f"      {L}: J S=1/fixed " + " ".join(f"{float(d[k]['reuse1']['J_hat']) / float(d[k]['fixed']['J_hat']):.2f}" for k in sorted(kk))
              + " | best S " + " ".join(str(min((int(n[5:]) for n in d[k] if n.startswith('reuse')), key=lambda s: float(d[k][f'reuse{s}']['J_hat']))) for k in sorted(kk)))

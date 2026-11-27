"""C4 validation summary: simulated optima per (cell, seed, link) vs the surrogate (full-buffer / backlog-aware reach)
and J ratios at each link's own optimum. Usage: python analyse_c4.py REPO_DIR"""
import sys, csv, collections, os
from analyse_validation_sur import SUR
D = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(sys.argv[1], "twc", "validate_c4.csv"))):
    D[(r["layout"], r["M"], r["seed"], r["link"])][int(r["K"])] = r
LINKS = [("fixed", 0), ("shared_ps", 1), ("reserved", 2)]
hits = collections.Counter(); tot = collections.Counter(); exact = collections.Counter()
print(f"{'cell':12s} seed | " + " | ".join(f"{l:24s}" for l, _ in LINKS) + " | J shared/fixed reserved/shared")
for key in sorted({k[:3] for k in D}):
    opt = {}; cells = []; Jo = {}
    for l, i in LINKS:
        d = D[key + (l,)]; K = min(d, key=lambda k: float(d[k]["J"])); opt[l] = K; Jo[l] = float(d[K]["J"])
        edge = "*" if K in (min(d), max(d)) else ""
        cells.append(f"K={K}{edge} J={Jo[l]/1e3:.0f}k [sur {SUR[key]['full'][i]}/{SUR[key]['backlog'][i]}]")
    print(f"{key[0]+' M'+key[1]:12s} s{key[2]:3s} | " + " | ".join(f"{c:24s}" for c in cells) +
          f" | {Jo['shared_ps']/Jo['fixed']:.2f} {Jo['reserved']/Jo['shared_ps']:.2f}")
    for l, i in LINKS[1:]:
        for v in ("full", "backlog"):
            sf, sl = SUR[key][v][0], SUR[key][v][i]
            if sl is None: continue
            tot[(l, v)] += 1; d_ = (sl - sf) - (opt[l] - opt["fixed"])
            hits[(l, v)] += abs(d_) <= 1; exact[(l, v)] += d_ == 0
    for v in ("full", "backlog"):
        tot[("fixed level", v)] += 1; hits[("fixed level", v)] += abs(SUR[key][v][0] - opt["fixed"]) <= 1
        exact[("fixed level", v)] += SUR[key][v][0] == opt["fixed"]
print("\n* = optimum on the edge of the simulated K range")
print("within one UAV (exact): shifts relative to the fixed-rate optimum; 'fixed level' = the fixed-rate optimum itself")
for (l, v), n in sorted(tot.items()):
    print(f"   {l:12s} {v:8s}: {hits[(l, v)]}/{n} ({exact[(l, v)]} exact)")

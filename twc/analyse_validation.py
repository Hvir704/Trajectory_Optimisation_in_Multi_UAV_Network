"""Validation summary: simulated optimum per (cell, seed, link) vs the surrogate's, and J at each link's own optimum.
Reads twc/validate_link.csv (fixed rows; shared rows with planner rate C1 = control) and twc/validate_link2.csv
(shared with planner rate ps; reserved). Surrogate optima are passed in as a dict printed by surrogate_cells.py.
Usage: python analyse_validation.py REPO_DIR"""
import sys, csv, collections, os
REPO = sys.argv[1]
D = collections.defaultdict(dict)
for f in ("validate_link.csv", "validate_link2.csv"):
    for r in csv.DictReader(open(os.path.join(REPO, "twc", f))):
        D[(r["layout"], r["M"], r["seed"], r["link"] + ("" if r["link"] == "fixed" else "/" + r["plan_rate"]))][int(r["K"])] = r
# surrogate optima (surrogate_cells.py, 28 Nov): (layout, M, seed) -> {variant: (fixed, shared, reserved)}
SUR = {("paper", "200", "1"): {"full": (9, 8, 4), "backlog": (9, 9, 4)}, ("paper", "200", "2"): {"full": (8, 8, 6), "backlog": (9, 9, 6)},
       ("ring", "200", "1"): {"full": (6, 5, None), "backlog": (6, 5, None)}, ("ring", "200", "2"): {"full": (6, 5, None), "backlog": (6, 5, None)},
       ("paper", "100", "1"): {"full": (4, 3, None), "backlog": (4, 3, None)}, ("paper", "100", "2"): {"full": (4, 3, None), "backlog": (4, 3, None)},
       ("core", "100", "1"): {"full": (4, 7, 3), "backlog": (5, 5, 9)}, ("core", "100", "2"): {"full": (5, 4, 3), "backlog": (6, 6, 12)},
       ("core", "200", "1"): {"full": (25, 18, 7), "backlog": (31, 31, 23)}, ("core", "200", "2"): {"full": (25, 18, 7), "backlog": (31, 31, 22)}}
LINKS = [("fixed", 0), ("shared_ps/ps", 1), ("reserved/exact", 2)]
print(f"{'cell':14s} {'seed':4s} | " + " | ".join(f"{l:15s}" for l, _ in LINKS) + " | shared/c1 (control)")
hits = collections.Counter(); tot = collections.Counter()
for key in sorted({k[:3] for k in D}):
    cells = []; opt = {}
    for l, i in LINKS + [("shared_ps/c1", None)]:
        d = D.get(key + (l,))
        if not d: cells.append("-"); continue
        K = min(d, key=lambda k: float(d[k]["J"])); opt[l] = K
        edge = "*" if K in (min(d), max(d)) and len(d) > 1 else ""
        s = f"K={K}{edge} J={float(d[K]['J'])/1e3:.0f}k"
        if i is not None:
            f, b = SUR[key]["full"][i], SUR[key]["backlog"][i]; s += f" [sur {f}/{b}]"
        cells.append(s)
    print(f"{key[0]+' M'+key[1]:14s} s{key[2]:3s} | " + " | ".join(f"{c:27s}" for c in cells))
    if "fixed" in opt:
        for l, i in LINKS[1:]:
            if l not in opt: continue
            sim_shift = opt[l] - opt["fixed"]
            for v in ("full", "backlog"):
                sf, sl = SUR[key][v][0], SUR[key][v][i]
                if sl is None: continue
                tot[(l, v)] += 1; hits[(l, v)] += abs((sl - sf) - sim_shift) <= 1
print("\n* = optimum on the edge of the simulated K range")
print("Shift predicted within one UAV (surrogate shift vs simulated shift, both relative to the fixed-rate optimum):")
for (l, v), n in sorted(tot.items()):
    print(f"   {l:15s} {v:8s}: {hits[(l, v)]}/{n}")

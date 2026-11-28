"""Score surrogate predictions against the C4 simulator runs: within one UAV of the simulated optimum, shift within one
UAV, and regret = J_sim(K_hat) / min_K J_sim - 1 (K_hat not simulated: nearest simulated K, flagged '~').
Usage: python twc/analyse_c4_v35.py SIM.csv PRED.csv [--by-C1]   (PRED.csv from surrogate_c4_link.py)"""
import csv, sys, collections
import numpy as np
sim = collections.defaultdict(dict)
LMAP = {"fixed": "fixed", "shared_ps": "shared", "reserved": "reserved"}
USE_C1 = len(sys.argv) > 3 and sys.argv[3] == "--by-C1"
def c1(r): return (f"{float(r['C1']):g}",) if USE_C1 else ()
for r in csv.DictReader(open(sys.argv[1])):
    sim[(r["layout"], r["M"], r["seed"]) + c1(r) + (LMAP[r["link"]],)][int(r["K"])] = float(r["J"])
pred = {}
for r in csv.DictReader(open(sys.argv[2])):
    pred[(r["layout"], str(int(float(r["M"]))), str(int(float(r["seed"])))) + c1(r) + (r["link"],)] = (int(r["K_hat"]) if r["K_hat"] else None)
rows = []
for key, d in sorted(sim.items()):
    if key not in pred or pred[key] is None: continue
    Ks = sorted(d); Kopt = min(d, key=d.get); Kh = pred[key]
    Kn = min(Ks, key=lambda k: (abs(k - Kh), k)); approx = Kn != Kh
    reg = d[Kn] / d[Kopt] - 1
    rows.append((key, Kopt, Kh, reg, approx))
print(f"{'cell':22s} {'link':9s} {'sim K*':>6s} {'K_hat':>6s} {'regret':>8s}")
for key, Kopt, Kh, reg, ap in rows:
    print(f"{' '.join(key[:-1]):22s} {key[-1]:9s} {Kopt:>6d} {Kh:>6d} {reg:>+7.1%}{'~' if ap else ''}")
print("\nsummary by link: within one UAV | mean regret | p90 | worst")
for link in ("fixed", "shared", "reserved"):
    R = [x for x in rows if x[0][-1] == link]
    if not R: continue
    reg = np.array([x[3] for x in R])
    print(f"   {link:9s}: {sum(abs(x[1] - x[2]) <= 1 for x in R)}/{len(R)} | {reg.mean():+.1%} | "
          f"{np.quantile(reg, .9):+.1%} | {reg.max():+.1%}")
# shift within one UAV, relative to the fixed-rate optimum
byc = collections.defaultdict(dict)
for key, Kopt, Kh, reg, ap in rows: byc[key[:-1]][key[-1]] = (Kopt, Kh)
for link in ("shared", "reserved"):
    n = h = 0
    for c, v in byc.items():
        if link in v and "fixed" in v:
            n += 1; h += abs((v[link][1] - v["fixed"][1]) - (v[link][0] - v["fixed"][0])) <= 1
    print(f"   shift within one UAV, {link}: {h}/{n}")

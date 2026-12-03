"""Round E (E3-S1 follow-up): Remark 4 numbers from checks_E/fixedpoint_check_out.csv and the registered results.
usage: python checks_E/remark4_summary.py REPO"""
import sys, os, csv, collections
REPO = sys.argv[1]; os.chdir(REPO)
out = list(csv.DictReader(open("checks_E/fixedpoint_check_out.csv")))
J = collections.defaultdict(dict)
for t, path in ((3, "theory_v3_results/heldout3_v3.csv"), (4, "theory_v3_results/heldout4_v3.csv")):
    for r in csv.DictReader(open(path)):
        J[(t, r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))][int(r["K"])] = float(r["J"])
for t in (3, 4):
    rows = [r for r in out if int(r["test"]) == t]
    rep = sum(int(r["iter20"]) == int(float(r["reg_v34"])) for r in rows)
    print(f"test {t}: 20 iterations reproduce {rep} of {len(rows)} registered v3.4 predictions")
    for m in ("fixed", "iter19", "iter21"):
        print(f"  {m}: prediction differs from registered in {sum(int(r[m]) != int(float(r['reg_v34'])) for r in rows)}")
    for pl in ("sa", "rr_tour"):
        for m in ("iter20", "fixed"):
            worst = []
            for r in rows:
                k = (t, pl, r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
                v = J.get(k)
                if not v: continue
                c = int(r[m]); ks = min(v, key=v.get)
                if c in v: worst.append((v[c] / v[ks] - 1, r["layout"], r["M"], r["Emax"], r["seed"], c, ks))
            worst.sort(reverse=True)
            print(f"  {pl} {m}: worst rule-alone regret {worst[0][0]*100:.1f}% at {worst[0][1:]} "
                  f"(sizes not swept skipped: {len(rows) - len(worst)})")

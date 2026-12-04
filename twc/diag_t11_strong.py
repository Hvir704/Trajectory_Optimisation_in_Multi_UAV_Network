"""Post hoc diagnosis of test 11 (seen data now; no rule change follows from it on these seeds): where does rule v4 lose to
rule v2 at strong backhaul (Y3 failed for both planners)? Splits the v4 - v2 regret difference into the part from
configurations where both rules choose the same split but different fleet sizes (fleet step) and the part where the
splits differ (split step); reports the bias of each rule's split against the simulated optimum.
Usage: python twc/diag_t11_strong.py twc/heldout11_delivery_score.txt twc/heldout11_delivery_rule.csv"""
import csv, re, statistics as st, sys
from collections import defaultdict, Counter
pat = re.compile(r"\('(\w+)', '(\w+)', (\d+), (\d+), ([\d.e+]+), ([\d.e+]+), ([\d.e+]+), 'fs'\): sim \(([\d.]+), (\d+)\) \| "
                 r"v4 \(([\d.]+), (\d+)\) ([+-][\d.]+)% \| v2 \(([\d.]+), (\d+)\) ([+-][\d.]+)%")
D = defaultdict(list)
for l in open(sys.argv[1]):
    m = pat.match(l)
    if not m: continue
    g = m.groups(); gb = float(g[6])
    D[(g[0], "strong g_b>=1e8" if gb >= 1e8 else "weak g_b<=1e6")].append(
        dict(lay=g[1], sameb=g[9] == g[12], samek=g[10] == g[13], r4=float(g[11]), r2=float(g[14])))
for k, v in sorted(D.items()):
    n = len(v); kd = [x for x in v if x["sameb"] and not x["samek"]]; bd = [x for x in v if not x["sameb"]]
    print(f"{k[0]} {k[1]}: n {n}; mean v4 - v2 {sum(x['r4'] - x['r2'] for x in v) / n:+.2f} pts = fleet step "
          f"{sum(x['r4'] - x['r2'] for x in kd) / n:+.2f} ({len(kd)} configs) + split step {sum(x['r4'] - x['r2'] for x in bd) / n:+.2f} ({len(bd)} configs)")
    for lay in ("core", "paper", "ring"):
        a = [x for x in v if x["lay"] == lay]
        print(f"   {lay} ({len(a)}): v4 {st.mean(x['r4'] for x in a):+.2f}% v2 {st.mean(x['r2'] for x in a):+.2f}%")
R = list(csv.DictReader(open(sys.argv[2])))
for side, f in (("strong", lambda g: g >= 1e8), ("weak", lambda g: g <= 1e6)):
    sel = [r for r in R if f(float(r["gb"]))]
    for lab in ("beta_v4", "beta_v2"):
        print(f"{side}: mean({lab} - beta*) {st.mean(float(r[lab]) - float(r['beta_star']) for r in sel):+.3f}")
    c = Counter("v4 higher" if float(r["beta_v4"]) > float(r["beta_v2"]) else "v4 lower" for r in sel if r["beta_v4"] != r["beta_v2"])
    print(f"{side}: splits differ in {sum(c.values())} of {len(sel)}: {dict(c)}")

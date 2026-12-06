"""Post hoc look at test 13 (Chicago; now seen): where does Algorithm 1 (v5) lose, by backhaul strength, inventory and g_a;
how often it picks the simulated-optimal split and fleet; mean split bias. Parses the score file's detail lines.
Usage: python twc/diag_t13.py twc/heldout13_delivery_score.txt"""
import re, sys, collections, statistics as st
pat = re.compile(r"\('(\w+)', '([^']+)', (\d+), ([\d.e+]+), (\d+), ([\d.e+]+), ([\d.e+]+), ([\d.e+]+), '(\w+)'\): sim \(([\d.]+), (\d+)\) \| "
                 r"v5 \(([\d.]+), (\d+)\) ([+-][\d.]+)% \| v4 \(([\d.]+), (\d+)\) ([+-][\d.]+)% \| v2 \(([\d.]+), (\d+)\) ([+-][\d.]+)%")
D = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = pat.match(l)
    if not m: continue
    g = m.groups()
    D[g[0]].append(dict(E=float(g[3]), ga=float(g[5]), gb=float(g[7]), bs=float(g[9]), ks=int(g[10]), b5=float(g[11]), k5=int(g[12]),
                        r5=float(g[13]), r2=float(g[19])))
for pl, v in D.items():
    print(f"{pl} ({len(v)} configs)")
    for name, f in (("g_b <= 1e7", lambda x: x["gb"] <= 1e7), ("g_b >= 1e8", lambda x: x["gb"] >= 1e8)):
        a = [x for x in v if f(x)]
        print(f"  {name}: v5 {st.mean(x['r5'] for x in a):.2f}% v2 {st.mean(x['r2'] for x in a):.2f}% | optimal split chosen "
              f"{100 * st.mean(x['b5'] == x['bs'] for x in a):.0f}%, mean beta - beta* {st.mean(x['b5'] - x['bs'] for x in a):+.3f} | optimal K chosen "
              f"{100 * st.mean(x['k5'] == x['ks'] for x in a):.0f}%")
        for E in sorted({x["E"] for x in a}):
            b = [x for x in a if x["E"] == E]
            print(f"     E {E / 1e6:.2f} MJ: v5 {st.mean(x['r5'] for x in b):.2f}% v2 {st.mean(x['r2'] for x in b):.2f}%")

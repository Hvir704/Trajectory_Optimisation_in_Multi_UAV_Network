"""Main results table of the TWC paper (tests 7-13), parsed from the committed registered score files only.
Run from the repo root: python twc/make_main_table.py  ->  twc/paper/tab_main.tex and twc/paper/numbers_main.txt.
Columns per planner: Algorithm 1 (rule v6; scored in tests 14-15), its anchored variant (rule v5; tests 12-15), basic
rule (v2), TVT-style design (beta 0.9, fleet for collection age). Means over the test's instance-configurations; regret against the test's grid optimum."""
import os, re, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
F = lambda t: open(os.path.join(HERE, f"heldout{t}_delivery_score.txt")).read()
PL = ["cyc", "cluster_patrol"]


def blocks(txt):
    out = {}; pl = None
    for line in txt.split("\n"):
        if line.startswith("('"): break
        m = re.match(r"== planner (\w+): (\d+)", line)
        if m: pl = m.group(1); out[pl] = [int(m.group(2))]; continue
        if pl: out[pl].append(line)
    return out


def grab(lines, pat):
    for l in lines[1:]:
        m = re.search(pat, l)
        if m: return float(m.group(1))
    raise ValueError(pat)


rows = []; log = []
for t, setting, grid in ((7, "synthetic, $g_b$ $10^7$--$10^{10}$, fs + urban", 6), (8, "Chicago, $g_b$ $10^7$--$10^{10}$, fs + urban", 6),
                         (9, "synthetic, $g_b$ $10^4$--$10^7$, fs", 6), (10, "synthetic, $g_b$ $10^4$--$10^{10}$, fs", 6),
                         (11, "as test 10, new seeds", 10), (12, "as test 10, new seeds", 10),
                         (13, "Chicago, $g_b$ $10^6$--$10^{10}$, fs + urban", 10), (14, "as test 10, new seeds", 10),
                         (15, "as test 13, new seeds", 10)):
    b = blocks(F(t)); cells = []
    for pl in PL:
        L = b[pl]; n = L[0]
        if t in (7, 8):
            alg, anc, basic, tvt = None, None, grab(L, r"V1 split rule v2 mean regret ([+-][\d.]+)%"), grab(L, r"V5 TVT-style \(0.9\) mean regret ([+-][\d.]+)%")
        elif t == 9:   # per-cell lines, 30 configs each: equal-weight mean
            r = [float(x) for x in re.findall(r"rule ([+-][\d.]+)%", "\n".join(L[1:]))]; v = [float(x) for x in re.findall(r"TVT ([+-][\d.]+)%", "\n".join(L[1:]))]
            assert len(r) == len(v) == 8   # cell values are printed to 0.1; mean of the rounded values
            alg, anc, basic, tvt = None, None, st.mean(r), st.mean(v)
        elif t == 10:
            alg, anc, basic, tvt = None, None, grab(L, r"secondary: v2 ([+-][\d.]+)%"), grab(L, r"TVT-style ([+-][\d.]+)%")
        elif t == 11:
            alg, anc, basic, tvt = None, None, grab(L, r"secondary: v2 ([+-][\d.]+)%"), grab(L, r"TVT-style \(full duplex\) ([+-][\d.]+)%")
        elif t == 12:
            alg, anc, basic, tvt = None, grab(L, r"Z1 rule v5 mean regret.*? ([+-][\d.]+)%"), grab(L, r"v2 ([+-][\d.]+)%, TVT-style"), grab(L, r"TVT-style ([+-][\d.]+)%")
        elif t == 13:
            alg, anc, basic, tvt = None, grab(L, r"W1 rule v5 mean regret.*? ([+-][\d.]+)%"), grab(L, r"v2 ([+-][\d.]+)%, best fixed"), grab(L, r"W6 TVT-style \(0.9\) mean regret ([+-][\d.]+)%")
        elif t == 14:
            alg, anc, basic, tvt = grab(L, r"U1 rule v6 mean regret.*? ([+-][\d.]+)%"), grab(L, r"secondary: v5 ([+-][\d.]+)%"), grab(L, r", v2 ([+-][\d.]+)%"), grab(L, r"U6 TVT-style \(0.9\) mean regret ([+-][\d.]+)%")
        else:
            alg, anc, basic, tvt = grab(L, r"V1 rule v6 mean regret.*? ([+-][\d.]+)%"), grab(L, r"secondary: v5 ([+-][\d.]+)%"), grab(L, r", v2 ([+-][\d.]+)%"), grab(L, r"V6 TVT-style \(0.9\) mean regret ([+-][\d.]+)%")
        cells += [alg, anc, basic, tvt]; log.append(f"test {t} {pl}: n {n} alg1 {alg} anchored {anc} basic {basic} tvt {tvt}")
    rows.append((t, setting, grid, n, cells))
fmt = lambda x, d=1: "--" if x is None else f"{x:.{d}f}"   # one decimal: tests 7-9 report one
tex = [r"\begin{tabular}{@{}rlrr|rrrr|rrrr@{}}", r"\toprule",
       r" & & & & \multicolumn{4}{c|}{C4} & \multicolumn{4}{c}{Cluster patrol}\\",
       r"Test & Setting & $|\beta|$ & $n$ & Alg.~1 & anch. & basic & TVT & Alg.~1 & anch. & basic & TVT\\", r"\midrule"]
for t, setting, grid, n, c in rows:
    tex.append(f"{t} & {setting} & {grid} & {n} & " + " & ".join(fmt(x) for x in c) + "\\\\")
tex += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "paper", "tab_main.tex"), "w").write("\n".join(tex) + "\n")
open(os.path.join(HERE, "paper", "numbers_main.txt"), "w").write("\n".join(log) + "\n")
print("\n".join(log))

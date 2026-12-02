"""LaTeX tables for the TWC paper, from committed files only (run from the repo root: python twc/make_tables.py).
Writes twc/paper/tab_tests.tex, tab_rules.tex and twc/paper/numbers.txt (every table number with its source).
Sources: heldout3..8_delivery_score.txt (registered scores), heldout7/8_delivery_rule.csv (beta*), heldout7/8 runs
(post hoc literature baselines on the final tests, not registered verdicts)."""
import csv, json, math, os, re, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "paper"); os.makedirs(OUT, exist_ok=True)
NAMES = {"cyc": "C4", "cluster_patrol": "Cluster patrol", "sa": "SA"}
log = []


def blocks(path):
    """{planner: {verdict key: (mean, max)}} from a test-4..8 score file; test 3 handled separately."""
    out = {}; pl = None
    for line in open(path):
        m = re.match(r"== planner (\w+): (\d+)", line)
        if m: pl = m.group(1); out[pl] = {"n": int(m.group(2))}; continue
        if not line.strip(): break
        if pl is None: continue
        for key, pat in [("tvt", r"(?:Q1|V5) TVT-style.*?mean(?: regret)? ([+-][\d.]+)%"), ("int", r"Q2 interior beta\* (\d+)%"),
                         ("d2", r"Q3 D2.*?mean ([+-][\d.]+)%"), ("sep", r"(?:Q5|V6) separability mean ([+-][\d.]+)%"),
                         ("A", r"^A  analytical.*?mean ([+-][\d.]+)%"), ("rule", r"V1 split rule v2 mean regret ([+-][\d.]+)%")]:
            m = re.search(pat, line)
            if m: out[pl][key] = float(m.group(1))
        if "max:" in line or "secondary:" in line:
            m = re.search(r"max: TVT ([+-][\d.]+)%", line) or re.search(r"TVT max ([+-][\d.]+)%", line) or re.search(r"TVT ([+-][\d.]+)%", line)
            if m: out[pl]["tvtmax"] = float(m.group(1))
    return out


def interior_78(t):
    rows = list(csv.DictReader(open(os.path.join(HERE, f"heldout{t}_delivery_rule.csv"))))
    r = defaultdict(list)
    for x in rows: r[x["planner"]].append(0.1 < float(x["beta_star"]) < 0.9)
    return {k: 100 * float(np.mean(v)) for k, v in r.items()}


def tests_table():
    T = []
    t3 = open(os.path.join(HERE, "heldout3_delivery_score.txt")).read()
    g = lambda pat: float(re.search(pat, t3).group(1))
    T.append(("3", "free space", "cyc", 120, g(r"P1 .*?mean ([+-][\d.]+)%"), g(r"max ([+-][\d.]+)%\n"), g(r"P2 interior beta\*: (\d+)%"),
              g(r"P5 .*?mean ([+-][\d.]+)%")))
    env = {4: "free space", 5: "urban", 6: "suburban, dense", 7: "free space, urban", 8: "free space, urban"}
    for t in (4, 5, 6, 7, 8):
        b = blocks(os.path.join(HERE, f"heldout{t}_delivery_score.txt")); ints = interior_78(t) if t >= 7 else {}
        for pl, d in b.items():
            T.append((str(t) + (" (Chicago)" if t == 8 else ""), env[t], pl, d["n"], d["tvt"], d.get("tvtmax", float("nan")),
                      d.get("int", ints.get(pl, float("nan"))), d["sep"]))
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r"Test, backhaul & Planner & $n$ & TVT-style split & Interior $\beta^*$ & Separability \\",
             r"\midrule"]
    for t, e, pl, n, tvt, tmax, it, sep in T:
        lines.append(f"{t}, {e} & {NAMES[pl]} & {n} & {tvt:+.1f}\\% ({tmax:+.0f}) & {it:.0f}\\% & {sep:+.1f}\\% \\\\")
        log.append(f"tab_tests: test {t} {pl}: n {n}, TVT {tvt:+.1f} (max {tmax:+.0f}), interior {it:.0f}%, sep {sep:+.1f} "
                   f"<- heldout{t.split()[0]}_delivery_score.txt" + (" + rule.csv (interior)" if t[0] in "78" else ""))
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_tests.tex"), "w").write("\n".join(lines) + "\n")


def rules_table():
    """Split rules on tests 7 and 8: registered (rule v2, fixed 0.5, fixed 0.7) parsed from the score detail lines;
    literature rules computed post hoc from the runs with baseline_splits' definitions (g_a as a parameter)."""
    import delivery as dv
    from theory_v3 import field
    res = {}
    for t in (7, 8):
        mod = __import__(f"heldout{t}_delivery"); sim, col = mod.load_runs(); fc = {}; R = defaultdict(list)
        L = mod.side() if t == 8 else 12600.0
        EM = {(l, M): e for l, M, e in mod.CELLS} if t == 7 else None
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < 6: continue
            if t == 7: pl, lay, M, s, ga, Wt, gb, env = key; E = EM[(lay, M)]; c = col[key[:6]]
            else: pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
            best = min(cu.values()); kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
            p, F = fc[(lay, M, E, s)]; d = np.linalg.norm(F.pos - p.home, axis=1); K0 = kc(0.9)
            c1 = lambda b: b * Wt * math.log2(1 + ga / (b * Wt))
            snr = lambda b, dd: dv.snr_b(dd, 10 * math.log10(gb / ((1 - b) * Wt)), env)
            cbl = lambda b: (1 - b) * Wt * math.log2(1 + float(snr(b, d.mean())))
            cbs = lambda b: float(np.mean((1 - b) * Wt * np.log2(1 + K0 * snr(b, d))))
            g = lambda b: cu[(b, kc(b))] / best - 1
            B = mod.BETAS
            R["rate_eq"].append(g(min(B, key=lambda b: abs(math.log(c1(b) / cbl(b))))))
            R["thr_bal"].append(g(max(B, key=lambda b: (min(K0 * c1(b), cbs(b)), b))))
            R["load_bal"].append(g(max([b for b in B if cbs(b) >= M * p.lam_bits] or [B[0]])))
            for b in (0.5, 0.7, 0.9): R[f"f{b}"].append(g(b))
        sc = [l for l in open(os.path.join(HERE, f"heldout{t}_delivery_score.txt")) if l.startswith("('")]
        R["rule"] = [float(re.search(r"rule \([\d.]+, \d+\) ([+-][\d.]+)%", l).group(1)) / 100 for l in sc]
        res[t] = {k: (100 * float(np.mean(v)), 100 * float(np.max(v)), len(v)) for k, v in R.items()}
    rows = [("rule", "Closed-form rule (Alg.~1)"), ("f0.5", "Fixed $\\beta=0.5$"), ("f0.7", "Fixed $\\beta=0.7$"),
            ("f0.9", "Fixed $\\beta=0.9$ (TVT-style)"), ("load_bal", "Load balance"), ("rate_eq", "Two-hop rate balance"),
            ("thr_bal", "Fleet throughput balance")]
    lines = [r"\begin{tabular}{lrr}", r"\toprule", r"Split rule & Test 7 (synthetic) & Test 8 (Chicago) \\", r"\midrule"]
    for k, lab in rows:
        lines.append(f"{lab} & {res[7][k][0]:+.1f}\\% ({res[7][k][1]:+.0f}) & {res[8][k][0]:+.1f}\\% ({res[8][k][1]:+.0f}) \\\\")
        log.append(f"tab_rules: {k}: test7 {res[7][k][0]:+.2f} (max {res[7][k][1]:+.1f}, n {res[7][k][2]}), "
                   f"test8 {res[8][k][0]:+.2f} (max {res[8][k][1]:+.1f}, n {res[8][k][2]}) <- heldout7/8 runs + score files")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_rules.tex"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(OUT, "rules.json"), "w"), indent=1)


def carry_table():
    """Probe 7 (development seeds 1-3, C4, access rate 2 Mb/s; analyse_probe7.txt): GS-side optimum vs collection-age
    optimum for carry-only delivery and relay at several backhaul settings."""
    txt = open(os.path.join(HERE, "analyse_probe7.txt")).read(); rows = []
    for m in re.finditer(r"^(carry|relay W(\d+)k S(-?\d+)dB (\w+)): n (\d+); J\*_del / J\*_collect median ([\d.]+) \(([\d.]+)-([\d.]+)\); "
                         r"K\* moved (\d+)%.*?cost of the collection-age K\*: mean ([+-][\d.]+)%, max ([+-][\d.]+)%", txt, re.M):
        lab = "Carry to depot" if m.group(1) == "carry" else f"Relay, $W_b$ {m.group(2)} kHz, {m.group(3)} dB ({'FS' if m.group(4) == 'fs' else 'urban'})"
        rows.append((lab, m.group(6), m.group(7), m.group(8), m.group(9), m.group(10), m.group(11)))
        log.append(f"tab_carry: {m.group(1)}: ratio {m.group(6)} ({m.group(7)}-{m.group(8)}), moved {m.group(9)}%, cost {m.group(10)} (max {m.group(11)}) <- analyse_probe7.txt")
    order = lambda r: (r[0] != "Carry to depot", -float(r[1]))
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Delivery & $J^*/J_c^*$ & $K^*$ moved & Cost of $K_c$ \\", r"\midrule"]
    for lab, med, lo, hi, mv, c, mx in sorted(rows, key=order):
        lines.append(f"{lab} & {float(med):.2f} ({float(lo):.2f}--{float(hi):.2f}) & {mv}\\% & {c}\\% ({mx}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_carry.tex"), "w").write("\n".join(lines) + "\n")


def breakdown_table():
    """Tests 7-8 by planner and total band W_t: rule, fixed 0.5, fixed 0.7, TVT-style (score detail lines)."""
    lines = [r"\begin{tabular}{llrrrrr}", r"\toprule", r"Test & Planner & $W_t$ & Rule & $\beta{=}0.5$ & $\beta{=}0.7$ & TVT-style \\", r"\midrule"]
    for t in (7, 8):
        R = defaultdict(list)
        for l in open(os.path.join(HERE, f"heldout{t}_delivery_score.txt")):
            m = re.search(r"^\('(\w+)'.*?, ([\d.]+), ([\d.]+), ([\d.]+), '(\w+)'\): sim .*?rule \([\d.]+, \d+\) ([+-][\d.]+)% \| fixed 0.5 ([+-][\d.]+)% \| "
                          r"fixed 0.7 ([+-][\d.]+)% \| TVT ([+-][\d.]+)%", l)
            if m: R[(m.group(1), float(m.group(3)))].append([float(m.group(i)) for i in (6, 7, 8, 9)])
        for (pl, Wt), v in sorted(R.items()):
            a = np.mean(v, axis=0)
            lines.append(f"{t} & {NAMES[pl]} & {Wt / 1e3:.0f} kHz & {a[0]:+.1f}\\% & {a[1]:+.1f}\\% & {a[2]:+.1f}\\% & {a[3]:+.1f}\\% \\\\")
            log.append(f"tab_breakdown: test {t} {pl} Wt {Wt:.0f}: rule {a[0]:+.2f}, f0.5 {a[1]:+.2f}, f0.7 {a[2]:+.2f}, TVT {a[3]:+.2f} (n {len(v)}) <- heldout{t}_delivery_score.txt")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_breakdown.tex"), "w").write("\n".join(lines) + "\n")


def miss_asymmetry():
    """Tests 7-8: regret of the rule by grid steps between beta_A and beta* (rule.csv + score detail, same order)."""
    B = [0.1, 0.2, 0.35, 0.5, 0.7, 0.9]
    for t in (7, 8):
        rows = list(csv.DictReader(open(os.path.join(HERE, f"heldout{t}_delivery_rule.csv"))))
        sc = [l for l in open(os.path.join(HERE, f"heldout{t}_delivery_score.txt")) if l.startswith("('")]
        assert len(rows) == len(sc)
        D = defaultdict(list)
        for r, l in zip(rows, sc):
            m = re.search(r"sim \(([\d.]+), \d+\) \| rule \(([\d.]+), \d+\) ([+-][\d.]+)%", l)
            assert abs(float(m.group(1)) - float(r["beta_star"])) < 1e-9 and abs(float(m.group(2)) - float(r["beta_A"])) < 1e-9
            D[B.index(float(r["beta_A"])) - B.index(float(r["beta_star"]))].append(float(m.group(3)))
        n = sum(len(v) for v in D.values())
        log.append(f"miss test {t}: " + "; ".join(f"{k:+d} steps: {len(v)} ({100 * len(v) / n:.0f}%), mean {np.mean(v):+.1f}%" for k, v in sorted(D.items())))


def weak_table():
    """Test 9 (weak backhaul): per (g_b, W_t) means of beta*, rule, TVT-style and separability regret, both planners
    pooled with equal weight (score secondary lines; 30 configurations per planner and cell of the table)."""
    R = defaultdict(list)
    for l in open(os.path.join(HERE, "heldout9_delivery_score.txt")):
        m = re.match(r"\s+g_b ([\de+.]+), W_t (\d+) kHz \((\d+)\): mean beta\* ([\d.]+), rule ([+-][\d.]+)%, TVT ([+-][\d.]+)%, sep ([+-][\d.]+)%", l)
        if m: R[(float(m.group(1)), int(m.group(2)))].append([float(m.group(i)) for i in (4, 5, 6, 7)])
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule", r"$g_b$ (Hz) & $W_t$ & mean $\beta^*$ & Rule & TVT-style & Separability \\", r"\midrule"]
    for (g, w), v in sorted(R.items(), key=lambda x: (-x[0][0], x[0][1])):
        a = np.mean(v, axis=0); e = int(round(math.log10(g)))
        lines.append(f"$10^{{{e}}}$ & {w} kHz & {a[0]:.2f} & {a[1]:+.1f}\\% & {a[2]:+.1f}\\% & {a[3]:+.1f}\\% \\\\")
        log.append(f"tab_weak: gb {g:.0e} Wt {w}: beta* {a[0]:.3f}, rule {a[1]:+.2f}, TVT {a[2]:+.2f}, sep {a[3]:+.2f} (mean of {len(v)} planners) <- heldout9_delivery_score.txt")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(OUT, "tab_weak.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    weak_table(); tests_table(); carry_table(); breakdown_table(); miss_asymmetry(); rules_table()
    open(os.path.join(OUT, "numbers.txt"), "w").write("\n".join(log) + "\n"); print("\n".join(log))

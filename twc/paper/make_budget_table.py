"""Table of test 16 (matched simulation budget) from the scorer's choices files: mean regret (maximum) and mean runs per
design question, per part and planner. Writes paper/tab_budget.tex and paper/numbers_budget.txt.
Usage: python twc/paper/make_budget_table.py [CHOICES_A CHOICES_B]"""
import csv, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE)
A = sys.argv[1] if len(sys.argv) > 2 else os.path.join(TWC, "heldout16a_choices.csv")
Bf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(TWC, "heldout16b_choices.csv")
ROWS = [("alg1", "Algorithm 1"), ("anchored", "Anchored variant"), ("tvt", "TVT-style"), ("screen5", "Screened, $m=5$"),
        ("screen10", "Screened, $m=10$"), ("coord", "Coordinate descent"), ("random40", "Random, 40"),
        ("bo20", "Bayesian opt., 20"), ("bo40", "Bayesian opt., 40"), ("exhaustive", "Exhaustive")]
COLS = [("a", "cluster_patrol", "synth., patrol"), ("a", "cyc", "synth., C4"), ("b", "cluster_patrol", "Chicago, patrol"),
        ("b", "cyc", "Chicago, C4")]


def main():
    data = {"a": list(csv.DictReader(open(A, newline=""))), "b": list(csv.DictReader(open(Bf, newline="")))}
    stat = {}; ledger = []
    for part, pl, _ in COLS:
        R = [r for r in data[part] if r["planner"] == pl]
        for m, _ in ROWS:
            g = np.array([float(r[f"reg_{m}"]) for r in R]); u = np.array([float(r[f"runs_{m}"]) for r in R])
            stat[(part, pl, m)] = (100 * g.mean(), 100 * g.max(), u.mean(), len(R))
            ledger.append(f"{part} {pl} {m}: mean {100 * g.mean():.3f}% max {100 * g.max():.2f}% runs {u.mean():.2f} n {len(R)}")
    L = [r"\begin{table*}[!t]", r"\centering", r"\caption{Test 16: mean regret (\%) against the grid optimum, with the maximum in parentheses, and simulator runs per design question (one run gives the collection and the GS-side age at one grid point). Synthetic: the design of test 14; Chicago: that of test 15; 480 and 720 design questions per planner. Random search and Bayesian optimisation: mean over 20 and 5 draws.}",
         r"\label{tab:budget}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{l" + "rr" * len(COLS) + "}", r"\hline",
         "Method & " + " & ".join(r"\multicolumn{2}{c}{" + h + "}" for _, _, h in COLS) + r" \\",
         " & " + " & ".join(["regret & runs"] * len(COLS)) + r" \\", r"\hline"]
    for m, name in ROWS:
        cells = []
        for part, pl, _ in COLS:
            mean, mx, runs, n = stat[(part, pl, m)]
            cells.append(f"{mean:.2f} ({mx:.1f}) & {runs:.0f}")
        L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(HERE, "tab_budget.tex"), "w").write("\n".join(L) + "\n")
    open(os.path.join(HERE, "numbers_budget.txt"), "w").write("\n".join(ledger) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

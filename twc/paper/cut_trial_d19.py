"""Measure the page saving of moving blocks of draft 19 to the supplement (19 Dec 2026). Each block is deleted from a
copy, which is compiled twice; length = pages - 1 + (lines on the last page / lines on a full page). References to
deleted labels become undefined, which does not change the length measurably.
  python twc/paper/cut_trial_d19.py > twc/paper/CUT_MENU_d19.txt"""
import os, re, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "drafts", "main_t20_draft19.tex")
L = open(SRC).read().split("\n")
def proofs():
    out = []; start = None
    for i, l in enumerate(L, 1):
        if l.startswith(r"\begin{proof}"): start = i
        if l.startswith(r"\end{proof}") and start: out.append((start, i)); start = None
    return out
BLOCKS = {
    "B1 tests 3-8: Ignoring the backhaul is costly (+Table, Fig.)": [(927, 948)],
    "B2 Where the optimal split lies (+Fig.)": [(949, 961)],
    "B3 Split rules vs literature (+2 tables, Fig.)": [(962, 1038)],
    "B4 Weak-backhaul limit, test 9 + development summary (+Table)": [(1039, 1077)],
    "B5 Second implementation of the delivery layer": [(1132, 1155)],
    "B6 When the backhaul moves the fleet size (+Table)": [(1241, 1272)],
    "B7 Robustness": [(1273, 1281)],
    "B8 Appendix: Computing the Delay": [(1358, 1365)],
    "B9 every proof in Sections IV-V (to the supplement)": [p for p in proofs() if 300 < p[0] < 860],
}
def measure(lines, tag):
    d = tempfile.mkdtemp(); open(os.path.join(d, "m.tex"), "w").write("\n".join(lines))
    for f in os.listdir(HERE):
        if (f.startswith("tab_") and f.endswith(".tex")) or f == "IEEEtran.cls": shutil.copy(os.path.join(HERE, f), d)
    os.symlink(os.path.join(HERE, "figs"), os.path.join(d, "figs"))
    for _ in range(2): subprocess.run(["pdflatex", "-interaction=nonstopmode", "m.tex"], cwd=d, capture_output=True)
    pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", os.path.join(d, "m.pdf")], capture_output=True, text=True).stdout).group(1))
    last = subprocess.run(["pdftotext", "-f", str(pages), "-l", str(pages), "-layout", os.path.join(d, "m.pdf"), "-"], capture_output=True, text=True).stdout
    n = sum(1 for l in last.split("\n") if l.strip())
    shutil.rmtree(d); return pages - 1 + min(n / 130, 1.0)
base = measure(L, "base"); print(f"draft 19 base length {base:.2f} pages (lines on last page / 130)")
tot = []
for name, ranges in BLOCKS.items():
    drop = set(i for a, b in ranges for i in range(a, b + 1))
    v = measure([l for i, l in enumerate(L, 1) if i not in drop], name); tot.append((name, base - v))
    print(f"{name:65s} saves {base - v:5.2f} pages", flush=True)
drop = set(i for rs in BLOCKS.values() for a, b in rs for i in range(a, b + 1))
v = measure([l for i, l in enumerate(L, 1) if i not in drop], "all"); print(f"ALL blocks together: {v:.2f} pages (saves {base - v:.2f})")

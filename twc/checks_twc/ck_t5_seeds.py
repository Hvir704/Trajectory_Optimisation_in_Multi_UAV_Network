"""Check round TWC: T5 (collection-optimal fleet unchanged from the nominal world) per seed, tests 20-21, and the
verdicts under test 20's first-draft bars (T1 <= 1.0%, T2 >= 2.0%, T5 >= 70%) as recorded in HELDOUT20_TWOSTAGE.md.
  python twc/checks_twc/ck_t5_seeds.py > twc/checks_twc/ck_t5_seeds.txt"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ck_load import load_worlds
from ck_t18_21 import stability
for f in ["heldout20a_runs.csv"] + [f"heldout21a_s{s}_runs.csv" for s in (254, 255, 256)] + ["heldout20b_runs.csv"] + [f"heldout21b_s{s}_runs.csv" for s in (257, 258, 259)]:
    J, Jc, _ = load_worlds(os.path.join(TWC, f)); st = stability(Jc)
    print(f"{f:26s} " + ", ".join(f"{w} {100*a/n:.0f}%" for w, (a, n) in st.items()) +
          "; below 70%: " + (", ".join(w for w, (a, n) in st.items() if a / n < 0.7) or "none"))

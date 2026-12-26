"""Development for test 31 on 12 SEEN settings of test 30 (26 Dec 2026): ours and Bayesian optimisation with the same reach margin (method32.py) over the run number, and references tuned with that margin; own simulator (draws 1-7) and ns-3 (draws 1-3) for the references, 40 and 160 runs.
python twc/check_method32.py run | table"""
import csv, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
from multiprocessing import Pool
import heldout31_curve as h, heldout30_margin as h30
DEV = [k for k in h30.REG if k[4] in (315, 318, 319)]; assert len(DEV) == 12
if __name__ == "__main__":
    f = os.path.join(HERE, "dev_t31_runs.csv")
    h.FINAL = False
    if sys.argv[1] == "run": h.go(f, DEV, ev=())
    else: print(__doc__); h.tables(h.load(f))

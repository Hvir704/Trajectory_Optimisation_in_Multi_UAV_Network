"""check8.py -- read-only: recompute v3.7's Gao prediction on 6 test-8 instances and compare with the registered file."""
import csv, numpy as np
from theory_v3 import field
from run_grid import k_range
from exante_rc import exante
import theory_v37
P = {(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"])): r for r in csv.DictReader(open("heldout8_predictions.csv"))}
picks = [("paper", 50, 3e6, 151), ("paper", 100, 3e6, 153), ("ring", 100, 3e6, 152), ("ring", 50, 1.5e6, 154), ("core", 50, 1.5e6, 155), ("paper", 200, 1.5e6, 151)]
same = 0
for lay, M, E, s in picks:
    p, F = field(lay, M, E, 12600.0, s); r = np.linalg.norm(F.pos - p.home, axis=1)
    rc, Pb, _ = exante(p, r, np.full(M, p.lam_bits), F.pos, min(k_range(lay, M, E, s, 12600.0)))
    K, j, c2 = theory_v37.rule(p, F, rc, Pb, "gzz_rev", s, key=(lay, M, 12600.0, s))
    reg = P[(lay, M, E, s)]; ok = (str(K) == reg["v37"] and ("" if c2 is None else str(c2)) == reg["v37c2"])
    same += ok; print(lay, M, E, s, "recomputed", K, c2, "registered", reg["v37"], reg["v37c2"], "SAME" if ok else "DIFFERENT", flush=True)
print(f"{same} of {len(picks)} identical")

"""Check of the single-crossing condition (paper: Proposition on unimodality) on the 10-point split grid, using the
test-11 curves at the reference fleet K0 (diag_anchor_curves11.csv: anchored collection-age model, corrected delay
model of delay_rbm2, simulated collection age and penalty). For each configuration:
  - is the modelled J = Jc_model + R_model unimodal on the grid (at most one sign change of the first differences,
    from - to +)?  is the simulated J at K0 (J_sim_K0) and at the best K per split (J_sim_bestK) unimodal?
  - does the discrete condition hold: phi_i = dR_i / |dJc_i| nondecreasing over the steps after the first step with
    dR > 0 (and dR does not turn negative again)?  The proposition says condition => unimodal.
Usage: python twc/check_unimodal.py twc/diag_anchor_curves11.csv"""
import csv, sys
from collections import defaultdict
cfg = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    cfg[(r["planner"], r["layout"], r["M"], r["seed"], r["ga"], r["Wt"], r["gb"])].append({k: float(r[k]) for k in ("beta", "Jc_model", "R_model", "J_sim_K0", "J_sim_bestK", "Jc_sim", "R_sim")})


def unimodal(v, tol=1e-9):
    d = [b - a for a, b in zip(v, v[1:])]
    s = [x for x in d if abs(x) > tol * max(abs(y) for y in v)]
    changes = [(a < 0) != (b < 0) for a, b in zip(s, s[1:])]
    return sum(changes) == 0 or (sum(changes) == 1 and s[0] < 0)


def condition(Jc, R):
    dJ = [b - a for a, b in zip(Jc, Jc[1:])]; dR = [b - a for a, b in zip(R, R[1:])]
    if any(x >= 0 for x in dJ): return None                      # proposition needs Jc decreasing
    first = next((i for i, x in enumerate(dR) if x > 0), None)
    if first is None: return True                                 # R nonincreasing: J decreasing, unimodal
    if any(x < 0 for x in dR[first:]): return False               # R turns down again
    phi = [dR[i] / -dJ[i] for i in range(first, len(dR))]
    return all(b >= a - 1e-12 for a, b in zip(phi, phi[1:]))


n = 0; um = us = usb = cond = cond_um = cond_viol = jcdec = 0; side = defaultdict(lambda: [0, 0, 0, 0])
for k, rows in cfg.items():
    rows.sort(key=lambda x: x["beta"]); rows = [x for x in rows if x["beta"] >= 0.2]   # f hits its floor at 0.1 in some configs
    Jc = [x["Jc_model"] for x in rows]; R = [x["R_model"] for x in rows]; J = [a + b for a, b in zip(Jc, R)]
    n += 1; u = unimodal(J); um += u; us += unimodal([x["J_sim_K0"] for x in rows]); usb += unimodal([x["J_sim_bestK"] for x in rows])
    c = condition(Jc, R)
    if c is None: continue
    jcdec += 1; cond += bool(c); cond_um += bool(c) and u; cond_viol += bool(c) and not u
    s = side["strong" if float(k[6]) >= 1e8 else "weak"]; s[0] += 1; s[1] += u; s[2] += bool(c); s[3] += unimodal([x["J_sim_bestK"] for x in rows])
print(f"configurations {n} (splits 0.2-0.9; 0.1 dropped: the productive fraction hits its floor there in some configs)")
print(f"modelled J unimodal on the grid: {um} ({100 * um / n:.0f}%); simulated J at K0 unimodal: {us} ({100 * us / n:.0f}%); "
      f"simulated J at best K unimodal: {usb} ({100 * usb / n:.0f}%)")
print(f"modelled Jc strictly decreasing on the grid: {jcdec}; discrete single-crossing condition holds: {cond} ({100 * cond / max(jcdec, 1):.0f}%); "
      f"condition holds and J unimodal: {cond_um}; condition holds but J not unimodal (would contradict the proposition): {cond_viol}")
for k, s in side.items():
    print(f"  {k} backhaul: {s[0]} configs, modelled J unimodal {100 * s[1] / s[0]:.0f}%, condition holds {100 * s[2] / s[0]:.0f}%, simulated J (best K) unimodal {100 * s[3] / s[0]:.0f}%")

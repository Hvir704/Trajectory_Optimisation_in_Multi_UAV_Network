"""Post hoc (22 Dec 2026): the delivery converse for ANY causal scheme (DELIVERY_THEORY 10ao).
The independent check (finding F4) noted that Proposition 16 and the LP assume store and forward per chunk, while the model
lets a UAV receive and transmit at once. Causal version: no bit of a chunk can leave its UAV before the chunk's upload
starts (t_a), and the chunk is complete at the GS no earlier than its upload ends (t_u). So for every causal scheme
    D >= min{ landing, max(t_u, t_a + tau_a) },   tau_a: time the UAV needs alone, with the whole band, from t_a,
whatever the rate profile of the upload (no assumption on when bits arrive between t_a and t_u). In the LP, release at
t_a and completion >= the time above; every other constraint as before.
Part 1: all 128 test-20 questions (Prop. 16, store-and-forward and causal). Part 2: the 72 questions of 10ag-10ak (LP).
  python twc/check_delivery_converse4.py > twc/check_delivery_converse4.txt    (resumable: check_delivery_converse4_rows.csv)"""
import csv, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import delivery as dv
from check_delivery_converse import lower_bound_deliveries
from check_delivery_converse2 import sim_trace
from check_delivery_converse3 import lp_poly, questions
ROWS = os.path.join(HERE, "check_delivery_converse4_rows.csv")
HEAD = ["key", "gb", "Jc", "Jeq", "LB_sf", "LB_causal", "pen_causal", "rounds", "upload_med"]


def one(task):
    part, key, core, bh, lp = task
    sim = sim_trace(core); p, F = sim.p, sim.field; tr, recs = sim.trace, sim.records
    A = lambda d: dv.age_J(d, F.M, F.wi_base, p.T_burnin, p.T_horizon); home = tuple(p.home)
    up = float(np.median([v[3] - v[2] for v in dv.visits(tr)]))
    row = [part + "|" + "|".join(map(str, key)), key[7], A(dv.collect(tr)), A(dv.relay(tr, recs, *bh, home=home)),
           A(lower_bound_deliveries(tr, recs, *bh, home)), A(lower_bound_deliveries(tr, recs, *bh, home, causal=True)), "", "", up]
    if lp:
        r = lp_poly(sim, *bh, causal=True); row[6], row[7] = r["pen_poly"], r["rounds"]
    return row


def main():
    from multiprocessing import Pool
    done = {r["key"] for r in csv.DictReader(open(ROWS))} if os.path.exists(ROWS) else set()
    lpset = {part + "|" + "|".join(map(str, key)) for part, key, _, _ in questions()}
    T = [(part, key, core, bh, part + "|" + "|".join(map(str, key)) in lpset)
         for part, key, core, bh in questions(gbs=(1e4, 1e6, 1e7, 1e8, 1e10), extra_a=())]
    T = [t for t in T if t[0] + "|" + "|".join(map(str, t[1])) not in done]
    with open(ROWS, "a", newline="") as f, Pool(2) as pool:
        wr = csv.writer(f)
        if not done: wr.writerow(HEAD)
        for row in pool.imap_unordered(one, T, chunksize=1): wr.writerow(row); f.flush()
    report()


def report():
    print("\nSUMMARY"); R = list(csv.DictReader(open(ROWS))); fl = lambda r, k: float(r[k])
    print(f"{len(R)} questions; causal bound <= store-and-forward bound <= equal share in "
          f"{sum(fl(r,'Jc') <= fl(r,'LB_causal') + 1e-6 <= fl(r,'LB_sf') + 2e-6 and fl(r,'LB_sf') <= fl(r,'Jeq') + 1e-6 for r in R)}; median upload "
          f"{np.median([fl(r,'upload_med') for r in R]):.0f} s")
    R3 = {r["key"]: r for r in csv.DictReader(open(os.path.join(HERE, "check_delivery_converse3_rows.csv")))}
    for gb in sorted({fl(r, "gb") for r in R}):
        Q = [r for r in R if fl(r, "gb") == gb]; g = lambda k: np.array([fl(r, "Jeq") / fl(r, k) - 1 for r in Q]) * 100
        line = (f"  g_b {gb:.0e} ({len(Q)}): equal share above Prop. 16, store-and-forward median {np.median(g('LB_sf')):.2f}% max {g('LB_sf').max():.2f}%; "
                f"any causal scheme median {np.median(g('LB_causal')):.2f}% max {g('LB_causal').max():.2f}%")
        L = [r for r in Q if r["pen_causal"]]
        if L:
            sf = np.array([fl(r, "Jeq") / (fl(r, "Jc") + float(R3[r["key"]]["pen_poly"])) - 1 for r in L]) * 100
            ca = np.array([fl(r, "Jeq") / (fl(r, "Jc") + fl(r, "pen_causal")) - 1 for r in L]) * 100
            be = np.array([min(float(R3[r["key"]][k]) for k in ("Jeq", "Jw", "Jlp")) / (fl(r, "Jc") + fl(r, "pen_causal")) - 1 for r in L]) * 100
            line += (f" | LP ({len(L)}): store-and-forward {np.median(sf):.2f}% / {sf.max():.2f}%, causal {np.median(ca):.2f}% / {ca.max():.2f}%; best scheduler "
                     f"above causal LP {np.median(be):.2f}% / {be.max():.2f}% (min {be.min():.2f}%); stopped at 30 rounds {sum(int(r['rounds']) >= 30 for r in L)}")
        print(line)


if __name__ == "__main__":
    print(__doc__.split("\n")[0]); report() if sys.argv[1:] == ["report"] else main()

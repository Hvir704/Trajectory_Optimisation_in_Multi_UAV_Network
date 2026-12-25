"""Does ONE run of an aligned design predict what staggering will gain? (26 Dec 2026, settings of tests 26 and 27, no fading, post hoc.) Aligned map: every station b backhaul slices, the same ones; staggered map: the same b, energy and fleets, slices side by side (stag.smap). From the log of the aligned run
the planner predicts the age of the staggered map (network.predict); then it is simulated. b = 1 .. S // G, energy and fleets from the collection model. 100 ln of the summed age, tour start 0.   python twc/check_stag_value.py"""
import csv, json, os, sys; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from stag import smap
from check_log_design import start
K = []
for t in (26, 27):
    for r in csv.DictReader(open(os.path.join(HERE, f"heldout{t}_runs.csv"))):
        k = (r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"]))
        if k not in K: K.append(k)
Z = []
for k in K:
    n = nw.Net(*k)
    for b in range(1, 12 // n.G + 1):
        d0, ok = start(n, 12 - b, b); s = (smap(n.G, 12, b), d0[1], d0[2]); r = n.run(d0, 0, ns=64); o = r[0]; J = o[:, 0].sum(); p = nw.predict(n, nw.log_of(n, r), d0, s).sum(); q = n.run(s, 0)[0]; Z.append((n.G, k[5], b, 100 * np.log(p / J) if p < 1e17 else np.nan, 100 * np.log(q[:, 0].sum() / J), 100 * o[:, 5].sum() / J, int(ok), int(o[:, 12].sum() == 0 and q[:, 12].sum() == 0)))
Z = np.array(Z); print(__doc__); np.savetxt(os.path.join(HERE, "check_stag_value_data.csv"), Z, delimiter=",", header="G,W,b,predicted,simulated,backhaul_price,start_ok,all_served", comments="", fmt="%.4f"); print(len(K), "settings,", len(Z), "pairs of maps; no prediction (called out of reach) in", int(np.isnan(Z[:, 3]).sum()))
for nm, q in (("all", Z[:, 0] > 0), ("every sensor served in both runs", Z[:, 7] == 1), ("200 kHz, served", (Z[:, 1] == 2e5) & (Z[:, 7] == 1)), ("1 MHz, served", (Z[:, 1] == 1e6) & (Z[:, 7] == 1))):
    x = Z[q & ~np.isnan(Z[:, 3])]; print(f"{nm}: n {len(x)}; gain of staggering, simulated: mean {x[:, 4].mean():+.1f}, median {np.median(x[:, 4]):+.1f}, range {x[:, 4].min():+.1f} to {x[:, 4].max():+.1f}; predicted from the aligned run: mean {x[:, 3].mean():+.1f}, median {np.median(x[:, 3]):+.1f}; correlation {np.corrcoef(x[:, 3], x[:, 4])[0, 1]:.2f}; mean |error| {np.abs(x[:, 3] - x[:, 4]).mean():.1f}; sign right in {np.mean(np.sign(x[:, 3]) == np.sign(x[:, 4])):.2f}; staggering helps in {int((x[:, 4] < 0).sum())}")

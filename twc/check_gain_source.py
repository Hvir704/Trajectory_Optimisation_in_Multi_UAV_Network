"""Where does the gain of ours (40 runs) over the tuned staggered split come from? (26 Dec 2026, post hoc, 30 settings of parts a-c of test 29, network_f, draws 1-7.) The best design of the full reference (R) gets, in turn, the energy shares and fleets of ours, or the band map of ours. 100 ln against R.
python twc/check_gain_source.py"""
import csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network_f as nf, heldout29_final as h
from check_log_links import full
D = {}
for r in csv.DictReader(open(os.path.join(HERE, "heldout29_runs.csv"))):
    if r["sim"] == "network" and r["part"] in "abc": d = json.loads(r["design"]); D.setdefault(tuple(r[c] for c in h.COL[:9]), {})[r["method"] + " " + r["runs"]] = ((np.array(d[0], np.int32), np.array(d[1]), np.array(d[2], np.int32)), float(r["J"]))
Z = []
for k, t in D.items():
    n = nf.NetF(k[1], int(k[2]), float(k[3]), int(k[4]), int(k[5]), float(k[6]), float(k[7]), float(k[8])); R = min(h.NEW, key=lambda m: t[m][1]); r, o = t[R][0], t["ours 40"][0]; g = lambda d: 100 * np.log(full(n, d)[0] / t[R][1]); Z.append((float(k[6]), g(o), g((r[0], o[1], o[2])), g((o[0], r[1], r[2])), float(np.ptp((o[0] == 2).sum(1)) > 0), float(((o[0] == 2).sum(0) > 1).sum()), float((o[0] == 0).sum())))
Z = np.array(Z); print(__doc__)
for nm, q in (("all", Z[:, 0] > 0), ("200 kHz", Z[:, 0] == 2e5), ("1 MHz", Z[:, 0] == 1e6)): x = Z[q]; print(f"{nm}: n {len(x)}; ours {x[:, 1].mean():+.1f} ({np.median(x[:, 1]):+.1f}); reference map with our energy and fleets {x[:, 2].mean():+.1f} ({np.median(x[:, 2]):+.1f}); our map with the reference energy and fleets {x[:, 3].mean():+.1f} ({np.median(x[:, 3]):+.1f}); different numbers of backhaul slices per station in {int(x[:, 4].sum())}; slices with backhaul at two or more stations, mean {x[:, 5].mean():.1f}; unused station-slices, mean {x[:, 6].mean():.1f}")

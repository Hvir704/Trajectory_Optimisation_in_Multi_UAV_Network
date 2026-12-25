"""Why does the log-priced search stop short? (25 Dec 2026, exploratory.) For every setting: our design (full, 64 runs) against the better design reached by 2000 more evolutionary runs. Which part of the difference matters
(band map, energy shares, fleets), and what does our own run's log predict for each part?  Changes in 100 ln J on tour start 0 (the one used for choosing) and on starts 1-7."""
import os, sys, json; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
from check_log_design import *
dec = lambda e: (np.array(e[0], np.int32), np.array(e[1], float), np.array(e[2], np.int32))
if __name__ == "__main__":
    print(__doc__); A = []
    for a, r, _ in map(json.loads, open(os.path.join(HERE, "check_log_search_v1_data.jsonl"))):
        lay, G, W, gb, D = a; n = nw.Net(*lay, G, W, 1e8, gb); x, y = dec(r["('full', 64)"][3]), dec(r["left"][2]); rx = n.run(x, 0, ns=64); lg = nw.log_of(n, rx); J0 = rx[0][:, 0].sum(); S0 = score(n, x); out = []
        for nm, d in (("all", y), ("map", (y[0], x[1], x[2])), ("energy", (x[0], y[1], x[2])), ("fleet", (x[0], x[1], y[2])), ("energy+fleet", (x[0], y[1], y[2])), ("map+energy", (y[0], y[1], x[2]))):
            q = nw.predict(n, lg, x, d).sum(); out.append((nm, 100 * np.log(q / J0) if q < 1e17 else np.nan, 100 * np.log(J1(n, d) / J0), 100 * np.log(score(n, d) / S0)))
        print(f"{lay[0]:17s} G {G} W {W/1e3:4.0f}: slices changed {int((x[0]!=y[0]).sum())}, energy moved {50*np.abs(x[1]-y[1]).sum():.0f}%, fleets {x[2].tolist()} -> {y[2].tolist()} | predicted/start 0/starts 1-7: " + "; ".join(f"{o[0]} {o[1]:+.0f}/{o[2]:+.0f}/{o[3]:+.0f}" for o in out)); A.append([o[1:] for o in out])
    A = np.array(A); print("mean:", "; ".join(f"{o[0]} {np.nanmean(A[:, i, 0]):+.1f}/{A[:, i, 1].mean():+.1f}/{A[:, i, 2].mean():+.1f}" for i, o in enumerate(out)))

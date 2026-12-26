"""Distance to the lower bound for the method in its FINAL form (method29.py: staggered start, prices, statistics) and for the tuned staggered split. Same 20 settings of tests 26 and 27 and the same stored bounds as check_gap_bound.py (no fading, tour start 0). Post hoc, seen seeds (26 Dec 2026).
100 ln(age / bound); in brackets against the cautious bound. "old" = the earlier form of the method, 40 runs, aligned start.   python twc/check_gap_final.py [run | table]"""
import json, os, sys, time; os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np
F = os.path.join(HERE, "check_gap_final_data.json"); Q = json.load(open(os.path.join(HERE, "check_gap_bound_data.json")))
def job(z):
    import network as nw, method29 as m; from check_staggered import staggered
    k, b, J = z; n = nw.Net(*k); t = time.time(); r = {f"ours {i}": float(j) for i, (d, j, s) in m.run(n, (4, 10, 40, 160)).items()}
    s = staggered(nw.Net(*k)); q = nw.Net(*k); r["staggered"] = min(float(q.run(d)[0][:, 0].sum()) for d in s.values()); r["old 40"], r["aligned"] = J["mid 40"][0], min(J["C 0"][0], J["C2 0"][0])
    return k, b, r, time.time() - t
if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        D = json.load(open(F)) if os.path.exists(F) else []; done = [d[0] for d in D]
        for z in Q:
            if z[0] in done: continue
            D.append(job(z)); json.dump(D, open(F, "w")); print(D[-1][0], round(D[-1][3]), "s", flush=True)
    D = json.load(open(F)); print(__doc__); g = lambda r, b: 100 * np.log(r / b); M = ("aligned", "staggered", "old 40", "ours 4", "ours 10", "ours 40", "ours 160")
    for k, b, r, s in D: print(f"{k[0]:17s} seed {k[3]} G {k[4]} W {k[5]/1e3:5.0f} ga {k[6]:.0e}: " + ", ".join(f"{m} {g(r[m], b[0]):.1f} ({g(r[m], b[1]):.1f})" for m in M))
    for w in (2e5, 1e6):
        for m in M: x = np.array([[g(r[m], y) for y in b] for k, b, r, s in D if k[5] == w]); print(f"W {w/1e3:.0f} kHz, {m:9s}: above the bound mean {x[:, 0].mean():.1f}, median {np.median(x[:, 0]):.1f}, largest {x[:, 0].max():.1f}, smallest {x[:, 0].min():.1f}; above the cautious bound {x[:, 1].mean():.1f}; {len(x)} settings")

"""Log-priced design at link budgets it was NOT developed on (25 Dec 2026, exploratory, seen seeds; method and settings frozen as in check_log_search.py: light and mid).
48 settings: 3 layouts x 3 or 4 stations x 200 kHz or 1 MHz x (g_a, g_b) in {(1e7,1e8), (1e8,1e7), (1e9,1e8), (1e8,1e9)}. Tuned conventional designs D and C as in check_log_design.py, evolutionary search with one seed up to 640 runs.
Scores on tour starts 1-7, 100 ln against D. "served": every sensor is still collected from at the end of the burn-in in all scored runs.   python twc/check_log_links.py"""
import json, os, sys, time; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import LAY, start, ours2, evo, conventional, enc, J1
VAR = {"light": (dict(kaps=(0.,), near=2, ns=24), (5, 10, 20)), "mid": (dict(near=2, ns=24, rst=2), (10, 20, 40))}; CE = (20, 80, 320, 640); GAINS = ((1e7, 1e8), (1e8, 1e7), (1e9, 1e8), (1e8, 1e9))
def full(n, d): z = [n.run(d, r)[0] for r in range(1, 8)]; return float(np.mean([x[:, 0].sum() for x in z])), bool(max(x[:, 12].max() for x in z) == 0)
def job(a):
    lay, G, W, ga, gb = a; n = nw.Net(*lay, G, W, ga, gb); d0, ok = start(n); r = {"ok": bool(ok), "start": (*full(n, d0), enc(d0))}
    for nm, (kw, B) in VAR.items():
        for b in B: t = time.time(); o, tp = ours2(n, d0, b, **kw); t = time.time() - t; d = o[b][0] if b in o else o[max(o)][0]; r[f"{nm} {b}"] = (*full(n, d), enc(d), t, tp)
    d, J = d0, None
    for i, c in enumerate(CE): x = evo(n, d, c if i == 0 else c - CE[i - 1], 7 + i, J=J); d, J = x[c if i == 0 else c - CE[i - 1]]; r[f"evo {c}"] = (*full(n, d), enc(d))
    D, C = conventional(n); r["D"] = (*full(n, D), enc(D)); r["C"] = (*full(n, C), enc(C)); return a, r
def report(Z, by=lambda a: a[3:]):
    ks = [k for k in Z[0][1] if k not in ("ok", "D")]; ln = lambda r, k: 100 * np.log(r[k][0] / r["D"][0]); M = {k: np.array([ln(r, k) for _, r in Z]) for k in ks}; S = {k: sum(r[k][1] for _, r in Z) for k in ks + ["D"]}
    for a, r in Z: print(f"{a[0][0]:17s} seed {a[0][3]} G {a[1]} W {a[2]/1e3:4.0f} ga {a[3]:.0e} gb {a[4]:.0e}{'' if r['ok'] else ' (start out of reach)'}: " + " | ".join(f"{k} {ln(r, k):+.1f}{'' if r[k][1] else '*'}" for k in ks) + ("" if r["D"][1] else " | D leaves sensors unserved"))
    print("(* some sensors not served)")
    for g in [None] + sorted({by(a) for a, _ in Z}, key=str):
        ix = [i for i, (a, _) in enumerate(Z) if g is None or by(a) == g]; print(f"{'all' if g is None else g} ({len(ix)}): " + " | ".join(f"{k} {M[k][ix].mean():+.1f}" for k in ks))
    print("median: " + " | ".join(f"{k} {np.median(M[k]):+.1f}" for k in ks)); best = np.minimum.reduce(list(M.values()))
    for k in ks: print(f"  {k:9s} better than C in {int((M[k] < M['C'] - 1e-9).sum())}, worse by more than 1 in {int((M[k] > M['C'] + 1).sum())}; against C mean {(M[k] - M['C']).mean():+.1f}; within 2 of the best here in {int((M[k] < best + 2).sum())}; serves all in {S[k]} of {len(Z)}")
if __name__ == "__main__":
    print(__doc__); J = [(l, G, W, ga, gb) for ga, gb in GAINS for l in LAY for G in (3, 4) for W in (2e5, 1e6)]
    with Pool(2) as P: Z = P.map(job, J, chunksize=1)
    json.dump(Z, open(os.path.join(HERE, "check_log_links_data.json"), "w")); report(Z)

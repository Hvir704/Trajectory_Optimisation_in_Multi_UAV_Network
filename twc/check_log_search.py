"""Log-priced design with all logs kept (check_log_design.ours2) against evolutionary search and conventional designs (25 Dec 2026, exploratory, seen seeds; the variant "mid" was chosen among several on these same 12 settings,
so its lead is partly selection; a test on new seeds is still to be done). 12 settings: 3 layouts x 3 or 4 stations x 200 kHz or 1 MHz, g_a = g_b = 1e8. Scores on tour starts 1-7, 100 ln of the summed age against conventional design D.
D: orthogonal bands and energy in proportion to load, best common split, best fleets. C: every station uses the whole band with one common split, energy by load, best split and fleets (both tuned with several hundred runs).
Evolutionary search: 2 seeds, up to 5120 runs, same start. "Best known": the best of everything run, including 2000 evolutionary runs continued from an earlier version of our result.
light: one plan per run, 2 nearest logs, no allowance; mid: 2 shaken restarts per plan, 2 nearest logs, allowance 0/1/2. Times: seconds on one of two busy cores, simulator plus planner.
  python twc/check_log_search.py           (long: runs everything)      python twc/check_log_search.py ours   (keeps the stored evolutionary runs)"""
import os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
from check_log_design import *
OUT2 = os.path.join(HERE, "check_log_search_v1_data.jsonl"); CK = (5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120); VAR = {"light": dict(kaps=(0.,), near=2, ns=24), "mid": dict(near=2, ns=24, rst=2)}; BS = (5, 10, 20, 40, 64); DATA = os.path.join(HERE, "check_log_search_data.json")
def evo_long(n, d, cap, seed, J=None, ck=CK):
    rng = np.random.default_rng(seed); cnt = 0; res = {}; t = time.time()
    if J is None: J = J1(n, d); cnt = 1
    while cnt < cap:
        q = mutate(rng, d, int(rng.integers(1, 7)))
        if not valid(n, q): continue
        Jq = J1(n, q); cnt += 1
        if Jq < J: d, J = q, Jq
        if cnt in ck: res[cnt] = (d, J, time.time() - t)
    res[cap] = (d, J, time.time() - t); return res
def job3(a):
    lay, G, W, gb, D, old = a; n = nw.Net(*lay, G, W, 1e8, gb); d0, _ = start(n); ln = lambda d: 100 * float(np.log(score(n, d) / D)); r = {}
    for nm, kw in VAR.items():
        for b in BS:
            t = time.time(); o, tp = ours2(n, d0, b, **kw); t = time.time() - t; k = [x for x in o if x <= b]; d, J = o[b] if b in o else o[max(k)] if k else (d0, 0); r[f"{nm} {b}"] = [ln(d), float(J), t, enc(d)]
    if old: r["evo"], r["left"] = old
    else:
        E = [evo_long(n, d0, CK[-1], s) for s in (0, 1)]; r["evo"] = [[ln(e[c][0]), float(e[c][1]), e[c][2]] for e in E for c in CK]; m = r["mid 64"]; x = evo_long(n, (np.array(m[3][0], np.int32), np.array(m[3][1]), np.array(m[3][2], np.int32)), 2000, 5, J=m[1])[2000]; r["left"] = [ln(x[0]), float(x[1]), enc(x[0])]
    return a[:5], r
if __name__ == "__main__":
    print(__doc__); first = {json.dumps(a): r for a, r in map(json.loads, open(OUT))}; old = {}
    if "ours" in sys.argv:
        src = json.load(open(DATA)) if os.path.exists(DATA) else [json.loads(l)[:2] for l in open(OUT2)]
        for a, r in src: old[json.dumps(a[:4])] = (r["evo"], r["left"])
    J = [(tuple(a[0]), *a[1:4], r["D"][0], old.get(json.dumps(a[:4]))) for a, r in ((json.loads(k), v) for k, v in first.items())]
    with Pool(2) as P: Z = P.map(job3, J, chunksize=1)
    k = len(CK); EV = np.array([z[1]["evo"] for z in Z], float).reshape(len(Z), 2, k, 3); C = np.array([100 * np.log(r["C"][0] / r["D"][0]) for r in first.values()]); S0 = np.array([100 * np.log(r["start"][0] / r["D"][0]) for r in first.values()]); M = {nm: np.array([[z[1][f"{nm} {b}"][0] for b in BS] for z in Z]) for nm in VAR}
    best = np.minimum.reduce([np.array([z[1]["left"][0] for z in Z]), EV[:, :, :, 0].min((1, 2)), M["mid"].min(1), M["light"].min(1)])
    json.dump([[list(z[0]), {**z[1], "C": float(c), "start": float(q)}] for z, c, q in zip(Z, C, S0)], open(DATA, "w"))
    for i, z in enumerate(Z): print(f"{z[0][0][0]:17s} G {z[0][1]} W {z[0][2]/1e3:4.0f}: C {C[i]:+6.1f} | light " + "/".join(f"{x:+.1f}" for x in M["light"][i]) + " | mid " + "/".join(f"{x:+.1f}" for x in M["mid"][i]) + " | evo 80/640/5120 " + "/".join(f"{EV[i, :, CK.index(c), 0].mean():+.1f}" for c in (80, 640, 5120)) + f" | best known {best[i]:+.1f}")
    print(f"mean over the 12 settings: start {S0.mean():+.1f}, C {C.mean():+.1f}, best known {best.mean():+.1f}")
    for nm in VAR: [print(f"  {nm:5s} {b:4d} runs {M[nm][:, j].mean():+6.1f}  {np.mean([z[1][f'{nm} {b}'][2] for z in Z]):6.2f} s; better than C in {int((M[nm][:, j] < C).sum())} of 12, mean {(M[nm][:, j] - C).mean():+.1f}; within 2 of the best known in {int((M[nm][:, j] < best + 2).sum())}") for j, b in enumerate(BS)]
    for i, c in enumerate(CK): print(f"  evo   {c:4d} runs {EV[:, :, i, 0].mean():+6.1f}  {EV[:, :, i, 2].mean():6.2f} s")

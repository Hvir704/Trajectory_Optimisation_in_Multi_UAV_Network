"""Probe 7: is the carry-only penalty W * E[D] with E[D] proportional to the sortie duration?
D = landing time - visit time. Reports per run: (J_carry - J_collect) / W  vs mean D (weighted) vs mean sortie T_s."""
import glob, gzip, pickle, sys, os, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import delivery as dv
out = []
for f in sorted(glob.glob(sys.argv[1] + "/*_2000000.pkl.gz")):
    d = pickle.load(gzip.open(f)); tr, recs, w = d["trace"], d["records"], d["w"]
    lay, M, E, K, s, _ = os.path.basename(f).split("_")
    M = len(w); W = w.sum()
    jc = dv.age_J(dv.collect(tr), M, w, d["Tb"], d["T"]); jk = dv.age_J(dv.carry(tr, recs), M, w, d["Tb"], d["T"])
    car = dv.carry(tr, recs); vis = {(v[1], v[2]): v for v in tr["visit"]}
    D = np.array([td - tg for j, td, tg in car if tg >= d["Tb"]]); wj = np.array([w[j] for j, td, tg in car if tg >= d["Tb"]])
    Ts = np.mean([r.t_land - r.t_launch for r in recs if r.t_launch >= d["Tb"]])
    # time-average weighting: each visit's delay counts for the interval until the next visit, so weight by w only
    if len(D) == 0 or wj.sum() <= 0: continue
    out.append((lay, int(M), int(K), int(s), (jk - jc) / W, float(np.average(D, weights=wj)), Ts))
print("layout M K seed | (Jcarry-Jcollect)/W | mean D | T_s | ratio dJ/W / T_s")
r = np.array([o[4] / o[6] for o in out])
for o in sorted(out): print(*o[:4], f"| {o[4]:8.1f} | {o[5]:8.1f} | {o[6]:8.1f} | {o[4] / o[6]:.3f}")
print(f"ratio (dJ/W)/T_s: median {np.median(r):.3f}, range {r.min():.3f}-{r.max():.3f}; (dJ/W)/meanD median {np.median([o[4]/o[5] for o in out]):.3f}")

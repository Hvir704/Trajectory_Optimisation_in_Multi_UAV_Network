"""Probe 7: fluid model of the in-flight relay, tested on the probe-7 traces (C1 = 2 Mb/s).

One UAV's backhaul queue fills at rate a (its share of the collected load) and drains at rate c over a sortie of
length T; what is left is delivered at landing. FIFO: the bit collected at time s (from the start of the working
phase) is delivered at min(s a/c, T), so D(s) = min(s (rho - 1), T - s), rho = a/c, and
    E[D] = (T/2) (1 - 1/rho)^+          (carry when rho -> inf; collection age when rho <= 1).
Prediction per run: J_relay = J_collect + sum_k W_k (T_s/2) (1 - 1/rho_k)^+ with, for UAV k (its visited sensors
from the trace): a_k = sum of lam over its sensors, W_k = their weight, r_k = their mean distance from the depot,
c_k = (W_b/n) log2(1 + n SNR_b(r_k)), n = number of UAVs with rho_k > 1 (iterated; at least 1).
Usage: python twc/relay_theory.py TRACE_DIR twc/probe7_runs.csv
"""
import csv, glob, gzip, math, os, pickle, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import delivery as dv

LAM = 5000.0


VARIANT = os.environ.get("RT_VARIANT", "fluid")


def predict(d, Wb, s1, env):
    tr, recs, w, pos, home = d["trace"], d["records"], d["w"], d["pos"], d["home"]
    Tb = d["Tb"]
    Ts = np.mean([r.t_land - r.t_launch for r in recs if r.t_launch >= Tb])
    own = defaultdict(set)
    for k, j, ta, tu, bits in tr["visit"]:
        if ta >= Tb: own[k].add(j)
    # a sensor visited by several UAVs is split evenly
    cnt = defaultdict(int)
    for k, s in own.items():
        for j in s: cnt[j] += 1
    terr = []
    for k, s in own.items():
        js = np.array(sorted(s))
        f = np.array([1.0 / cnt[j] for j in js])
        a = LAM * f.sum(); Wk = float((w[js] * f).sum())
        r = float(np.linalg.norm(pos[js] - home, axis=1).mean())
        terr.append((a, Wk, r))
    n = len(terr)
    for _ in range(20):
        rho = [a / ((Wb / n) * math.log2(1 + n * float(dv.snr_b(r, s1, env)))) for a, Wk, r in terr]
        n_new = max(1, sum(1 for x in rho if x > 1))
        if n_new == n: break
        n = n_new
    if VARIANT == "fluid":
        return sum(Wk * Ts / 2 * max(0.0, 1 - 1 / x) for (a, Wk, r), x in zip(terr, rho)), Ts
    # chunked: add the M/D/1 sojourn of one visit's backlog (mean bits per post-burn-in visit) when rho < 1
    bits = [v[4] for v in tr["visit"] if v[2] >= Tb]; bbar = float(np.mean(bits)) if bits else 0.0
    tot = 0.0
    for (a, Wk, r), x in zip(terr, rho):
        c = a / x
        if x >= 1: D = Ts / 2 * (1 - 1 / x) + bbar / c
        else: D = bbar / c + x * bbar / (2 * c * (1 - x))
        tot += Wk * min(Ts / 2, D)
    return tot, Ts


if __name__ == "__main__":
    tdir, runs = sys.argv[1], sys.argv[2]
    meas = {}
    for r in csv.DictReader(open(runs)):
        key = (r["layout"], int(r["M"]), int(float(r["Emax"])), int(r["K"]), int(r["seed"]))
        cfg = r["mode"] if r["mode"] != "relay" else (float(r["Wb"]), float(r["snr1km_db"]), r["env"])
        meas[key + (cfg,)] = float(r["J_del"])
    cfgs = sorted({k[5] for k in meas if isinstance(k[5], tuple)})
    res = defaultdict(list); curves = defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(tdir, "*_2000000.pkl.gz"))):
        lay, M, E, K, s, _ = os.path.basename(f).split("_")
        key = (lay, int(M), int(E), int(K), int(s))
        d = pickle.load(gzip.open(f))
        jc = meas[key + ("collect",)]; jk = meas[key + ("carry",)]
        for cfg in cfgs:
            dj_pred, Ts = predict(d, *cfg)
            jr = meas[key + (cfg,)]
            res[cfg].append((jr - jc, dj_pred, jk - jc))
            curves[(key[:3] + (key[4],), cfg)][key[3]] = (jr, jc + dj_pred)
    print("relay config | measured (J_relay - J_collect)/(J_carry - J_collect): median | predicted: median | "
          "median |pred - meas| / (J_carry - J_collect) | K*: sim-relay vs theory-on-sim-collect within one")
    for cfg in cfgs:
        a = np.array(res[cfg]); a = a[a[:, 2] > 1e-6 * np.abs(a).max()]
        fm = a[:, 0] / a[:, 2]; fp = a[:, 1] / a[:, 2]
        hit = []; reg = []
        for (inst, c), cu in curves.items():
            if c != cfg: continue
            ks = sorted(cu); km = min(ks, key=lambda k: cu[k][0]); kp = min(ks, key=lambda k: cu[k][1])
            hit.append(abs(km - kp) <= 1); reg.append(cu[kp][0] / cu[km][0] - 1)
        print(f"  W {cfg[0] / 1e3:.0f} kHz, {cfg[1]:.0f} dB at 1 km, {cfg[2]:6s} | {np.median(fm):.2f} | {np.median(fp):.2f} | "
              f"{np.median(np.abs(fp - fm)):.3f} (p90 {np.percentile(np.abs(fp - fm), 90):.3f}, corr {np.corrcoef(fm, fp)[0, 1]:.2f}) | {np.mean(hit) * 100:.0f}% within one, regret mean {np.mean(reg) * 100:+.1f}% "
              f"max {np.max(reg) * 100:+.1f}%")

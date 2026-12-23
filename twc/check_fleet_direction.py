"""Post hoc (23 Dec 2026): does a slower access rate favour a smaller or a larger fleet? (DELIVERY_THEORY 10as)
Model J_c = kappa0(K) / f, f = 1 - h - a - b'h, h = Lam u / K, a = t_c K Pf / U, b' = t_c K (Ph - Pf) / U = a (Ph - Pf) / Pf, u = 1/C1.
  d2 ln J_c / dK du = (h / (K u f^2)) [ a (2 + b') - 1 ]     for ANY kappa0(K):
a slower rate pushes the collection-optimal fleet DOWN iff the commute share a > 1/(2 + b') (a > 0.464 for Ph/Pf = 4/3), up otherwise.
 1. The identity, by sympy-free finite differences on random parameters.
 2. Data: nominal and effective-rate runs (deterministic hover times), tests 19-23: the least-squares slope of ln J_c(K+1, u) - ln J_c(K, u) on
    ln(u) between fleet sizes K and K+1, per seed, planner; against the model's slope over the same points and against a at K + 1/2.
  python twc/check_fleet_direction.py > twc/check_fleet_direction.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import heldout19_channels as t19, heldout22_effrate as t22
from check_fleet_robust import model_terms
LA = ("real:metr_la", 151, 3.04e6)


def part1():
    rng = np.random.default_rng(1); bad = n = 0
    while n < 20000:
        tc, U, Lam, K, u = rng.uniform(200, 1500), rng.uniform(5e5, 5e6), rng.uniform(1e5, 1e6), rng.uniform(1, 9), 10**rng.uniform(-7, -5); Pf = 300; Ph = Pf * rng.uniform(1, 2)
        f = lambda K, u: 1 - Lam * u / K - tc * K * (Pf + (Ph - Pf) * Lam * u / K) / U; F = f(K, u)
        if F < 0.05: continue
        n += 1; e, g = 1e-3 * K, 1e-3 * u; l = lambda K, u: -math.log(f(K, u)); num = (l(K + e, u + g) - l(K + e, u - g) - l(K - e, u + g) + l(K - e, u - g)) / (4 * e * g)
        h, a = Lam * u / K, tc * K * Pf / U; b = tc * K * (Ph - Pf) / U; ex = h / (K * u * F**2) * (a * (2 + b) - 1); bad += abs(num - ex) > 1e-2 * h / (K * u * F**2)
    print(f"1. identity on {n} random parameter sets: disagreements {bad}")


def main():
    t19._setup(); print(__doc__.split("\n")[0]); part1(); t19.PART["c"] = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); out = []
    from check_rate_reading import SRC
    print("2. slope of ln J_c(K+1)/J_c(K) per ln u (x100): measured | model; a at K+1/2; threshold 1/(2+b')")
    for name, part, path, seed in SRC + [("t23", "c", "heldout23_runs.csv", 262)]:
        P = dict(t19.PART[part]); P["SEEDS"] = [seed] if seed else P["SEEDS"]; C = defaultdict(dict)
        for f in [path] + ([f"mean_rate_{part}.csv"] if name == "t20" else []):
            for x in csv.DictReader(open(os.path.join(HERE, f))):
                if "mode" not in x: x.update(mode="collect", world="E:" + x["world"], C1=x["C1eff"], J_sim_age=x["J_c"])
                if x["mode"] == "collect" and (x["world"] == "N" or x["world"].startswith("E:")) and not x["world"].endswith("IU"): C[(x["planner"], int(x["K"]))][(x["world"], round(float(x["Wa"])), float(x["ga"]))] = (1 / float(x["C1"]), float(x["J_sim_age"]))
        lay, M, E = P["CELLS"][0]; s = P["SEEDS"][0]; p, F = t22.fld(lay, M, E, s)
        for pl in t19.PLANNERS:
            row = []
            for K in range(2, 6):
                A, B = C.get((pl, K)), C.get((pl, K + 1))
                if not A or not B: continue
                k = [q for q in A if q in B]; u = np.array([A[q][0] for q in k]); y = np.array([math.log(B[q][1] / A[q][1]) for q in k]); fm = lambda KK, uu: model_terms(p, F, KK, 1 / uu)[3]
                fa = np.array([(fm(K, z), fm(K + 1, z)) for z in u]); ok = fa.min(1) > 0.05
                if ok.sum() < 6: continue
                sl = lambda v: 100 * np.polyfit(np.log(u[ok]), v[ok], 1)[0]; m, mod = sl(y), sl(np.log(np.maximum(fa[:, 0], 1e-9) / np.maximum(fa[:, 1], 1e-9))); rs = y[ok] - np.polyval(np.polyfit(np.log(u[ok]), y[ok], 1), np.log(u[ok])); se = 100 * rs.std(ddof=2) / (np.log(u[ok]).std() * math.sqrt(ok.sum()))
                h1, a1 = model_terms(p, F, K, 1e9)[:2]; a = [1 - fm(KK, 1e-12) for KK in (K, K + 1)]; am = np.mean(a); th = 1 / (2 + am / 3); row.append(f"{K}/{K+1}: {m:+5.1f} ({se:.1f}) | {mod:+5.1f}; a {am:.2f}/{th:.2f}"); out.append((lay, pl, K, m, se, mod, am - th))
            print(f"   {name:7s} {lay:18s} s{s} {pl:15s} " + "   ".join(row))
    o = np.array([x[3:] for x in out]); K_ = np.array([x[2] for x in out])
    for lab, m in (("all pairs", K_ > 0), ("K <= 4 (no stranded sensors)", K_ <= 3)):
        q = o[m]; print(f"   {lab}: {len(q)}; sign of measured slope = sign of a - threshold in {100*np.mean(np.sign(q[:,0])==np.sign(q[:,3])):.0f}%, among |slope| > 2 se {100*np.mean((np.sign(q[:,0])==np.sign(q[:,3]))[abs(q[:,0])>2*q[:,1]]):.0f}% of {np.sum(abs(q[:,0])>2*q[:,1])}; correlation measured/model {np.corrcoef(q[:,0],q[:,2])[0,1]:.2f}, measured/(a - threshold) {np.corrcoef(q[:,0],q[:,3])[0,1]:.2f}")


if __name__ == "__main__": main()

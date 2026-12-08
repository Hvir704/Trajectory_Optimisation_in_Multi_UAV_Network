"""When does the backhaul move the fleet size? Checks of Proposition prop:fleet (DELIVERY_THEORY section 10m).

Symmetric fluid model at a fixed split: K equal territories (load Lam/K, weight W/K), one backhaul SNR S = gam*g_b/W_b
at a representative distance, sortie T(K) = U/(Pf K + H0) with H0 = (Ph - Pf) Lam / C1, fluid delay. Then
    R(K) = (W/2) T(K) psi(K),   psi(K) = (1 - (W_b/Lam) log2(1 + K S))^+ ,
and the claims are
  (a) R nonincreasing in K, so every minimiser of J = J_c + R is >= K_c (if K_c is the unique minimiser of J_c);
  (b) K_c minimises J iff R(K_c) = 0 iff W_b log2(1 + K_c S) >= Lam (sufficient on an integer grid; necessary in the
      continuous relaxation);
  (c) where every saturated (K, g_b) pair has K^2 S >= H0/Pf, J has increasing differences in (K, g_b), so the
      smallest minimiser K*(g_b) is nonincreasing in g_b;
  (d) where every saturated K has (1+x) ln(1+x)/x >= 1 + H0/(Pf K), x = K S, every K > K_carry has
      J(K) >= J(K_carry), so the smallest minimiser is <= K_carry.
Part A verifies (a)-(d) by brute force on random parameters (model only). Part B (post hoc, seen data: tests 14 and
15, scored) compares the simulator's optima with (a), (b), (d) and the monotonicity in (c), using two saturation
predictors at the simulated K_c: P1 the closed form of (b) with S at the median sensor distance, P2 the corrected
model's per-territory fluid load ratios (delay_rbm3 rates with the transmitter count n_k), saturated if any rho_k > 1.
Usage: python twc/check_fleet_backhaul.py A            (part A)
       python twc/check_fleet_backhaul.py B RUNS.csv   (part B, one test file)"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)


def model(Kg, gbs, P):
    """J[K, g] for the symmetric fluid model, plus saturation flags and the carry curve."""
    Lam, W, U, Pf, Ph, C1, Wb, gam, A = (P[k] for k in ("Lam", "W", "U", "Pf", "Ph", "C1", "Wb", "gam", "A"))
    H0 = (Ph - Pf) * Lam / C1
    K = Kg[:, None].astype(float); S = gam * np.asarray(gbs)[None, :] / Wb
    T = U / (Pf * K + H0)
    h = np.minimum(Lam / (K * C1), 0.95)
    f = 1 - h - P["tc"] * K * (Pf + (Ph - Pf) * h) / U
    Jc = np.where(f > 0.02, A / (K[:, 0:1] * np.maximum(f, 1e-9)), np.inf)
    cap = Wb * np.log2(1 + K * S)
    psi = np.maximum(1 - cap / Lam, 0.0)
    R = 0.5 * W * T * psi
    return Jc[:, 0], Jc + R, cap < Lam, 0.5 * W * T[:, 0], K * S, H0


def part_a(n=4000, seed=7):
    rng = np.random.default_rng(seed)
    Kg = np.arange(1, 81)
    gbs = np.logspace(2, 11, 37)
    cnt = defaultdict(int)
    for _ in range(n):
        P = dict(Lam=10 ** rng.uniform(5, 6.5), W=10 ** rng.uniform(2, 3.5), U=10 ** rng.uniform(5.5, 7),
                 Pf=rng.uniform(150, 350), C1=10 ** rng.uniform(5, 6.5), Wb=10 ** rng.uniform(4, 6),
                 gam=10 ** rng.uniform(-3, 0), A=10 ** rng.uniform(5, 7), tc=rng.uniform(100, 1500))
        P["Ph"] = P["Pf"] * rng.uniform(1.0, 1.6)
        Jc, J, sat, Rcar, x, H0 = model(Kg, gbs, P)
        if not np.isfinite(Jc).any(): continue
        kc = int(np.argmin(Jc)); Jcar = Jc + Rcar; kcar = int(np.argmin(Jcar))
        if np.sum(Jc == Jc[kc]) > 1: continue
        cnt["draws"] += 1
        ks = []
        for g in range(len(gbs)):
            col = J[:, g]; mins = np.flatnonzero(col == col.min()); ks.append(int(mins[0]))
            cnt["cases"] += 1
            if mins.min() < kc: cnt["a_viol"] += 1                     # (a) every minimiser >= K_c
            thr = not sat[kc, g]
            if thr:
                cnt["b_unsat"] += 1
                if ks[-1] != kc: cnt["b_viol"] += 1                      # (b) sufficiency
            else:
                cnt["b_sat"] += 1
                if ks[-1] > kc: cnt["b_sat_moved"] += 1
            # (d) condition at every saturated K of this column
            cond_d = np.all(~sat[:, g] | ((1 + x[:, g]) * np.log1p(x[:, g]) / np.maximum(x[:, g], 1e-300) >= 1 + H0 / (P["Pf"] * Kg)))
            if cond_d:
                cnt["d_cond"] += 1
                if ks[-1] > kcar: cnt["d_viol"] += 1
            else:
                cnt["d_nocond"] += 1
                if ks[-1] > kcar: cnt["d_nocond_above"] += 1
        # (c) monotonicity in g_b over the whole grid when the condition holds at every saturated pair
        cond_c = np.all(~sat | (Kg[:, None] ** 2 * (x / Kg[:, None]) >= H0 / P["Pf"]))
        inc = sum(ks[i + 1] > ks[i] for i in range(len(ks) - 1))
        if cond_c:
            cnt["c_cond"] += 1; cnt["c_viol"] += inc > 0
        else:
            cnt["c_nocond"] += 1; cnt["c_nocond_inc"] += inc > 0
    print("Part A: symmetric fluid model, brute force over K = 1..80 and 37 values of g_b (1e2-1e11 Hz)")
    print(f"  draws {cnt['draws']} (unique collection optimum), cases {cnt['cases']}")
    print(f"  (a) a minimiser below K_c: {cnt['a_viol']} of {cnt['cases']}")
    print(f"  (b) backhaul unsaturated at K_c (W_b log2(1+K_c S) >= Lam): {cnt['b_unsat']} cases, K* != K_c in {cnt['b_viol']}")
    print(f"      saturated at K_c: {cnt['b_sat']} cases, K* > K_c in {cnt['b_sat_moved']} ({100*cnt['b_sat_moved']/max(cnt['b_sat'],1):.1f}%; integer grid)")
    print(f"  (c) condition K^2 S >= H0/Pf at every saturated pair: {cnt['c_cond']} draws, K*(g_b) ever increases in {cnt['c_viol']}")
    print(f"      condition fails somewhere: {cnt['c_nocond']} draws, K*(g_b) ever increases in {cnt['c_nocond_inc']}")
    print(f"  (d) condition holds: {cnt['d_cond']} cases, K* > K_carry in {cnt['d_viol']}; fails: {cnt['d_nocond']} cases, K* > K_carry in {cnt['d_nocond_above']}")


def part_b(path):
    import json
    from theory_v3 import field
    import theory_v35 as v35
    import delivery as dv
    col, car, rel = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for r in csv.DictReader(open(path, newline="")):
        m = r["mode"]
        if m not in ("collect", "carry", "relay"): continue
        inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
        C1 = round(float(r["C1"]), 3); K = int(r["K"]); J = float(r["J_del"])
        if m == "collect": col[inst + (C1,)][K] = J
        elif m == "carry": car[inst + (C1,)][K] = J
        else: rel[inst + (C1, float(r["Wb"]), float(r["snr1km_db"]), r["env"] or "fs")][K] = J
    real = any(k[1].startswith("real:") for k in col)
    L = float(json.load(open(os.path.join(ROOT, "layouts", "chicago_aot.json")))["L"]) if real else 12600.0
    fc = {}; PC = {}
    argmin = lambda d: min(d, key=lambda K: (d[K], K))
    rows = []
    for k, cu in sorted(rel.items()):
        pl, lay, M, E, s, C1, Wb, snr, env = k
        c = col.get(k[:6]); ca = car.get(k[:6])
        if not c or not ca or set(cu) != set(c): continue
        if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, L, s)
        p, F = fc[(lay, M, E, s)]
        Lam = len(F.wi_base) * p.lam_bits
        kc, ks, kcar = argmin(c), argmin(cu), argmin(ca)
        d = np.linalg.norm(F.pos - p.home, axis=1)
        S_med = float(dv.snr_b(np.array([np.median(d)]), snr, env)[0])
        p1 = Wb * math.log2(1 + kc * S_med) < Lam
        # P2: per-territory fluid load ratios at K_c with the transmitter count n_k (rates as in delay_rbm3, drain rate)
        pk = (lay, M, E, s, kc)
        if pk not in PC: PC[pk] = [o for o in v35.partition(F.pos, p.home, kc, "kmeans") if len(o)]
        terr = PC[pk]
        a = np.array([p.lam_bits * len(o) for o in terr])
        def rates(nk):
            return np.array([float(np.mean((Wb / x) * np.log2(1 + x * dv.snr_b(np.linalg.norm(F.pos[o] - p.home, axis=1), snr, env))))
                             for o, x in zip(terr, nk)])
        nk = np.ones(len(terr))
        for _ in range(80):
            rho = np.minimum(1.0, a / rates(nk)); new = 1.0 + rho.sum() - rho
            if np.max(np.abs(new - nk)) < 1e-3: break
            nk = 0.5 * (new + nk)
        p2 = bool(np.any(a / rates(nk) > 1.0))
        reg = cu[kc] / cu[ks] - 1
        rows.append(dict(pl=pl, lay=lay, inst=(pl, lay, M, E, s, C1, Wb, env), snr=snr, kc=kc, ks=ks, kcar=kcar,
                         reg=reg, p1=p1, p2=p2, Kmax=max(c)))
    return rows


def report_b(rows, name):
    print(f"Part B ({name}; post hoc on scored data): {len(rows)} relay configurations "
          f"(planner, instance, access rate, backhaul share, g_b, environment)")
    for pl in sorted({r["pl"] for r in rows}):
        R = [r for r in rows if r["pl"] == pl]; n = len(R)
        ge = sum(r["ks"] >= r["kc"] for r in R); mat_below = sum(r["ks"] < r["kc"] and r["reg"] > 0.01 for r in R)
        le = sum(r["ks"] <= r["kcar"] for r in R)
        print(f"  {pl}: (a) K* >= K_c in {ge}/{n} ({100*ge/n:.1f}%); K* < K_c with K_c costing > 1%: {mat_below}")
        print(f"      (d) K* <= K_carry in {le}/{n} ({100*le/n:.1f}%)")
        for key, lab in (("p1", "P1 closed form, median distance"), ("p2", "P2 per-territory model, n_k")):
            for sat in (False, True):
                Q = [r for r in R if r[key] == sat]
                if not Q: continue
                mv = sum(r["ks"] != r["kc"] for r in Q); mm = sum(r["reg"] > 0.01 for r in Q)
                rg = np.array([r["reg"] for r in Q])
                print(f"      (b) {lab}: {'saturated' if sat else 'unsaturated'} at K_c: {len(Q)} configs; K* != K_c in {mv} "
                      f"({100*mv/len(Q):.1f}%), K_c costs > 1% in {mm} ({100*mm/len(Q):.1f}%); cost of K_c mean {100*rg.mean():.2f}%, max {100*rg.max():.1f}%")
        # (c) monotonicity of K* in g_b at fixed (instance, access rate, backhaul share, env)
        g = defaultdict(list)
        for r in R: g[r["inst"]].append((r["snr"], r["ks"], r["kc"]))
        pairs = inc = inc_big = 0
        for v in g.values():
            v.sort()
            for (s0, k0, _), (s1, k1, _) in zip(v, v[1:]):
                pairs += 1; inc += k1 > k0; inc_big += k1 > k0 + 1
        print(f"      (c) adjacent g_b steps: {pairs}; K* rises with g_b in {inc} ({100*inc/max(pairs,1):.1f}%), by more than one UAV in {inc_big}")
        weak = [r for r in R if r["p2"]];
        if weak:
            sh = np.array([r["ks"] - r["kc"] for r in weak])
            print(f"      shift K* - K_c where P2 saturated: median {np.median(sh):.0f}, mean {sh.mean():.2f}, max {sh.max()}, < 0 in {np.sum(sh<0)}")


def part_a_continuous(n=1500, seed=3):
    """Size of the reverse effect where (c)'s condition fails: continuous K (step 0.001 around the grid optimum)."""
    rng = np.random.default_rng(seed); gbs = np.logspace(2, 11, 73); worst = 0.0; nd = ninc = 0
    for _ in range(n):
        P = dict(Lam=10 ** rng.uniform(5, 6.5), W=10 ** rng.uniform(2, 3.5), U=10 ** rng.uniform(5.5, 7),
                 Pf=rng.uniform(150, 350), C1=10 ** rng.uniform(4.5, 6), Wb=10 ** rng.uniform(4, 6),
                 gam=10 ** rng.uniform(-3, 0), A=10 ** rng.uniform(5, 7), tc=rng.uniform(100, 1500))
        P["Ph"] = P["Pf"] * rng.uniform(1.0, 1.6)
        Kg = np.arange(1, 80.0, 0.01)
        Jc, J, *_ = model(Kg, gbs, P)
        if not np.isfinite(Jc).any(): continue
        nd += 1; ks = []
        for g in range(len(gbs)):
            k0 = Kg[int(np.argmin(J[:, g]))]
            Kf = np.arange(max(1.0, k0 - 0.02), k0 + 0.02, 0.0001)
            ks.append(Kf[int(np.argmin(model(Kf, gbs[g:g + 1], P)[1][:, 0]))])
        d = np.diff(ks)
        if d.max() > 1e-3: ninc += 1
        worst = max(worst, float(d.max()))
    print(f"  (c) continuous K (resolution 1e-4), condition not imposed: {nd} draws x 73 values of g_b; continuous")
    print(f"      minimiser rises with g_b by more than 1e-3 in {ninc} draws; largest rise {worst:.4f} UAV")


if __name__ == "__main__":
    if sys.argv[1] == "A":
        part_a(); part_a_continuous()
    else:
        report_b(part_b(sys.argv[2]), os.path.basename(sys.argv[2]))

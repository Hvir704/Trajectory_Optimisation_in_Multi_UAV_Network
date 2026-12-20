"""A closed form for the optimal split (post hoc, 20 Dec 2026; DELIVERY_THEORY 10al).
Fluid model (paper Prop. 2, Cor. cor:sat): R = 0 until the first territory saturates, so beta* >= beta_1, and beta* =
beta_1 whenever the saturated branch is still decreasing at beta_1. beta_1 has a closed form. Territory k (K_0 at
split 0.9, k-means) carries a_k = lambda M_k bit/s; with n UAVs transmitting at once its backhaul rate at backhaul band x
is c_k(x) = (x/n) log2(1 + n g_k/x), g_k = g_b l_k the link budget (Hz). Saturation c_k(x) = a_k / rho_bar (rho_bar = 1:
exact saturation; rho_bar < 1 keeps headroom) gives, with u = n g_k / x and kappa = (a_k/rho_bar) ln 2 / g_k < 1,
      ln(1 + u)/u = kappa   =>   1 + u = -W_{-1}(-kappa e^{-kappa}) / kappa      (W_{-1}: lower Lambert-W branch),
      x_k = n g_k / u,   beta_hat = 1 - max_k x_k / W_t   (clipped to [0.1, 0.9]; kappa >= 1, i.e. a_k >= g_k/ln 2 for
the binding territory, means no split carries it and beta_hat = 0.9, the weak-backhaul limit of Cor. cor:limits).
Closed-form ingredients: l_k = geometric mean over the territory's sensors of the path gain at the GS (exact at high
SNR, where mean log2(n g_i/x) = log2(n g_geo/x)); n = sum_j a_j / max_j a_j (all territories at the binding one's
utilisation).  Also computed: the same saturation split with the model's exact per-territory mean rates and the
transmitter-count fixed point (no closed form; separates approximation error from the idea).
Scored on test 16 (both parts, all questions with a full grid; seen data): split regret = min_K J(beta, K) / J* - 1
(fleet chosen in hindsight, to isolate the split), rounded up to the next grid split (beta* >= beta_1 in the fluid
model) and to the nearest. Compared with Algorithm 1's split (from heldout16{a,b}_choices.csv) and fixed splits.
rho_bar fitted (one constant, then as a power of the hover share at the saturation split) on seeds 236, 237, 241, 242,
evaluated on the other seeds.
  python twc/check_split_closed_form.py build   (writes check_split_closed_form_rows.csv)
  python twc/check_split_closed_form.py > twc/check_split_closed_form.txt"""
import csv, math, os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
ROWS = os.path.join(HERE, "check_split_closed_form_rows.csv")
CAL = {236, 237, 241, 242}


def x_closed(a, g, n):
    """backhaul band x with (x/n) log2(1 + n g / x) = a; None if a >= g / ln 2 (never carried)."""
    from scipy.special import lambertw
    kap = a * math.log(2) / g
    if kap >= 1: return None
    v = float(np.real(-lambertw(-kap * math.exp(-kap), -1) / kap))
    return n * g / (v - 1)


def build():
    import heldout16_baselines as h
    h._setup()
    import theory_v35 as v35, delivery as dv
    from theory_v3 import field
    out = open(ROWS, "w", newline=""); wr = csv.writer(out)
    wr.writerow(["part", "planner", "layout", "M", "E", "seed", "ga", "Wt", "gb", "env", "K0", "beta_star", "beta_alg1",
                 "x_cf", "x_num", "h_cf", "ncf", "terr", "regs"])
    for part in ("a", "b"):
        P = h.PART[part]; runs, _, cho = h.files(part)
        sim, col = h.load_runs(P, runs)
        A1 = {}
        for r in csv.DictReader(open(cho)):
            key = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]),
                   float(r["gb"]), r["env"])
            A1[key] = float(r["beta_alg1"])
        fc = {}; pc = {}; n = 0
        for key, cu in sorted(sim.items()):
            if len({b for b, _ in cu}) < len(h.BETAS) or key not in A1: continue
            pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
            if (lay, M, E, s) not in fc: fc[(lay, M, E, s)] = field(lay, M, E, h.side(lay), s)
            p, F = fc[(lay, M, E, s)]
            K0 = min(sorted(k for b, k in c if b == 0.9 and (b, k) in cu), key=lambda k: (c[(0.9, k)], k))
            if (lay, M, E, s, K0) not in pc:
                pc[(lay, M, E, s, K0)] = [o for o in v35.partition(F.pos, p.home, K0, "kmeans") if len(o)]
            terr = pc[(lay, M, E, s, K0)]
            a = np.array([p.lam_bits * len(o) for o in terr])
            ell = [dv.snr_b(np.linalg.norm(F.pos[o] - p.home, axis=1), 0.0, env) for o in terr]   # gain rel. to 1 km ref
            g = gb * np.array([math.exp(np.mean(np.log(e))) for e in ell])
            ncf = a.sum() / a.max()
            xs = [x_closed(ak, gk, ncf) for ak, gk in zip(a, g)]
            x_cf = math.inf if any(x is None for x in xs) else max(xs)
            # numeric saturation split with the model's exact mean rates and transmitter-count fixed point
            def rho_max(x):
                rates = lambda nk: np.array([float(np.mean((x / q) * np.log2(1 + q * gb * e / x))) for e, q in zip(ell, nk)])
                nk = np.ones(len(terr))
                for _ in range(80):
                    rho = np.minimum(1.0, a / rates(nk)); new = 1.0 + rho.sum() - rho
                    if np.max(np.abs(new - nk)) < 1e-3: break
                    nk = 0.5 * (new + nk)
                return float(np.max(a / rates(nk)))
            lo, hi = 1e-3 * Wt, 1e4 * Wt
            if rho_max(hi) > 1: x_num = math.inf
            elif rho_max(lo) < 1: x_num = lo
            else:
                for _ in range(60):
                    mid = math.sqrt(lo * hi)
                    lo, hi = (mid, hi) if rho_max(mid) > 1 else (lo, mid)
                x_num = hi
            bcf = 1 - x_cf / Wt
            C1 = h.c1_of(Wt, min(max(bcf, 0.1), 0.9), ga); hcf = len(F.wi_base) * p.lam_bits / (K0 * C1)
            best = min(cu.values())
            regs = ";".join(f"{b}:{min(v for (bb, k), v in cu.items() if bb == b) / best - 1:.6f}" for b in h.BETAS)
            bstar = min(cu, key=lambda q: (cu[q], q))[0]
            terr_s = ";".join(f"{ak:.6g}|{gk:.6g}" for ak, gk in zip(a, g))
            wr.writerow([part] + list(key[:1]) + [lay, M, E, s, ga, Wt, gb, env, K0, bstar, A1[key], x_cf, x_num, hcf, ncf, terr_s, regs])
            n += 1
        print(part, n, "questions", flush=True)
    out.close()


def load():
    R = []
    for r in csv.DictReader(open(ROWS)):
        r["regs"] = {float(t.split(":")[0]): float(t.split(":")[1]) for t in r["regs"].split(";")}
        for f in ("Wt", "gb", "ga", "x_cf", "x_num", "h_cf", "beta_star", "beta_alg1"): r[f] = float(r[f])
        r["seed"] = int(r["seed"]); r["ncf"] = float(r["ncf"])
        r["terr"] = [tuple(map(float, t.split("|"))) for t in r["terr"].split(";")]; R.append(r)
    return R


BET = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def snap(b, how):
    if not math.isfinite(b) or b >= 0.9: return 0.9
    if b <= 0.1: return 0.1
    if how == "up": return min(x for x in BET if x >= b - 1e-12)
    return min(BET, key=lambda x: (abs(x - b), -x))


def beta_cf(r, rho_bar=1.0):
    """closed-form split at headroom rho_bar: every territory's load scaled by 1/rho_bar."""
    xs = [x_closed(ak / rho_bar, gk, r["ncf"]) for ak, gk in r["terr"]]
    return -math.inf if any(x is None for x in xs) else 1 - max(xs) / r["Wt"]


def reg(r, b): return r["regs"][b]


def summarise(name, R, fn):
    v = np.array([reg(r, fn(r)) for r in R])
    return f"{name:34s} mean {100*v.mean():6.2f}%  median {100*np.median(v):5.2f}%  p90 {100*np.quantile(v,.9):6.2f}%  max {100*v.max():6.1f}%  exact {100*np.mean(v == 0):5.1f}%"


def main():
    R = load()
    print(__doc__.split("\n")[0]); print(f"{len(R)} design questions (test 16; seeds {sorted({r['seed'] for r in R})})")
    ev = [r for r in R if r["seed"] not in CAL]; cal = [r for r in R if r["seed"] in CAL]
    # 1. closed form vs numeric saturation split
    fin = [r for r in R if math.isfinite(r["x_cf"]) and math.isfinite(r["x_num"])]
    rat = np.array([r["x_cf"] / r["x_num"] for r in fin])
    print(f"\n1. closed-form saturation band / numeric (exact mean rates, transmitter fixed point): median {np.median(rat):.3f}, "
          f"IQR {np.quantile(rat,.25):.3f}-{np.quantile(rat,.75):.3f}, within 10% in {100*np.mean(abs(rat-1)<.1):.1f}% "
          f"({len(fin)} of {len(R)} finite in both; never carried: cf {sum(not math.isfinite(r['x_cf']) for r in R)}, "
          f"numeric {sum(not math.isfinite(r['x_num']) for r in R)})")
    print(f"   grid split (rounded up) equal for closed form and numeric in "
          f"{100*np.mean([snap(beta_cf(r), 'up') == snap(1 - r['x_num']/r['Wt'], 'up') for r in R]):.1f}% of questions")
    # 2. fit rho_bar on the calibration seeds
    grid = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0]
    fit = {}
    for how in ("up", "nearest"):
        m = {rb: np.mean([reg(r, snap(beta_cf(r, rb), how)) for r in cal]) for rb in grid}
        fit[how] = min(m, key=m.get)
        print(f"\n2. calibration seeds, rounding {how}: mean split regret by rho_bar " + ", ".join(f"{rb}: {100*v:.2f}%" for rb, v in m.items()))
    # 3. two-parameter law rho_bar = exp(c0) h^c1 (h = hover share at the closed-form split), fitted on calibration seeds
    best2 = None
    for c0 in np.linspace(-1.0, 1.0, 21):
        for c1 in np.linspace(-1.0, 1.0, 21):
            f = lambda r: snap(beta_cf(r, math.exp(c0) * max(r["h_cf"], 1e-3) ** c1), "up")
            v = np.mean([reg(r, f(r)) for r in cal])
            if best2 is None or v < best2[0]: best2 = (v, c0, c1)
    v2, c0, c1 = best2
    print(f"\n3. rho_bar = exp({c0:.1f}) h^{c1:.1f} fitted on calibration seeds (mean {100*v2:.2f}%)")
    print("\n4. evaluation seeds (not used to fit), split regret with the fleet chosen in hindsight:")
    for pl in ("cluster_patrol", "cyc"):
        for part in ("a", "b"):
            E = [r for r in ev if r["planner"] == pl and r["part"] == part]
            if not E: continue
            print(f"  -- {pl}, test 16{part}: {len(E)} questions")
            print("   " + summarise("closed form, rho 1, rounded up", E, lambda r: snap(beta_cf(r), "up")))
            print("   " + summarise("closed form, rho 1, nearest", E, lambda r: snap(beta_cf(r), "nearest")))
            print("   " + summarise(f"closed form, rho {fit['up']} (fit), up", E, lambda r: snap(beta_cf(r, fit["up"]), "up")))
            print("   " + summarise(f"closed form, rho exp(c0) h^c1, up", E,
                                    lambda r: snap(beta_cf(r, math.exp(c0) * max(r["h_cf"], 1e-3) ** c1), "up")))
            print("   " + summarise("numeric saturation split, up", E, lambda r: snap(1 - r["x_num"] / r["Wt"], "up")))
            print("   " + summarise("Algorithm 1's split", E, lambda r: r["beta_alg1"]))
            for b in (0.5, 0.7, 0.9): print("   " + summarise(f"fixed {b}", E, lambda r, b=b: b))
    print("\n5. by backhaul budget (evaluation seeds, both planners and parts): closed form rho 1 up | Algorithm 1 | fixed 0.5")
    for gb in sorted({r["gb"] for r in ev}):
        E = [r for r in ev if r["gb"] == gb]
        a = np.mean([reg(r, snap(beta_cf(r), "up")) for r in E]); b_ = np.mean([reg(r, r["beta_alg1"]) for r in E])
        f5 = np.mean([reg(r, 0.5) for r in E]); hit = np.mean([snap(beta_cf(r), "up") == r["beta_star"] for r in E])
        lo = np.mean([snap(beta_cf(r), "up") > r["beta_star"] for r in E])
        print(f"   g_b {gb:.0e}: {len(E)} q; closed form {100*a:.2f}% (beta exact {100*hit:.0f}%, above beta* {100*lo:.0f}%) | "
              f"Alg 1 {100*b_:.2f}% | fixed 0.5 {100*f5:.2f}%")


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else main()

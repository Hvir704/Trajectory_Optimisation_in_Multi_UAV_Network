"""Independent recompute of TWC held-out test 16 (HELDOUT16_BASELINES.md). Own loader and scorer: it does not import
heldout16_baselines.py. It imports the registered rule and model modules it scores (split_rule_v6.rule_v6,
split_rule_v5.rule_v5 and penalty, theory_v35.partition, theory_v3.field). The search methods are re-implemented from
the protocol text. Deterministic methods (alg1, anchored, tvt, screen-5/10, coordinate descent) are compared with the
Ryzen choices file question by question; random search and Bayesian optimisation are re-implemented with their own
random streams (seeded as the protocol says), so their means are compared, not each draw.
Usage: python twc/verify_heldout16.py a|b [planner] [--runs PATH --choices PATH --every N --procs P]"""
import csv, json, math, os, sys, zlib
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import theory_v35 as v35
_o = v35.partition; _pc = {}


def _p(pos, home, K, kind, key=None):
    k = (id(pos), K, kind, key)
    if k not in _pc: _pc[k] = _o(pos, home, K, kind, key)
    return _pc[k]


v35.partition = _p
import delay_rbm3; delay_rbm3.v35.partition = _p
import split_rule_v6, split_rule_v5
from theory_v3 import field

B = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
DES = {"a": dict(ga=[1e8, 1e9], gb=[1e4, 1e6, 1e8, 1e10], seeds=range(236, 241)),
       "b": dict(ga=[1e7, 1e8, 1e9], gb=[1e6, 1e7, 1e8, 1e10], seeds=range(241, 246))}
part = sys.argv[1]; D = DES[part]
plan = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
opt = lambda n, d=None: sys.argv[sys.argv.index(n) + 1] if n in sys.argv else d
RUNS = opt("--runs", os.path.join(HERE, f"heldout16{part}_runs.csv"))
CHO = opt("--choices", os.path.join(HERE, f"heldout16{part}_choices.csv"))
EVERY = int(opt("--every", 1))


def C1(Wt, b, ga): return b * Wt * math.log2(1 + ga / (b * Wt))


def load():
    rel = defaultdict(dict); col = defaultdict(dict); seeds = set()
    rate = {}
    for ga in D["ga"]:
        for Wt in (2e5, 1e6):
            for b in B: rate.setdefault(round(C1(Wt, b, ga), 1), []).append((ga, Wt, b))
    for r in csv.DictReader(open(RUNS, newline="")):
        if plan and r["planner"] != plan: continue
        seeds.add(int(r["seed"]))
        inst = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]))
        K = int(r["K"]); c1 = float(r["C1"])
        for ga, Wt, b in rate.get(round(c1, 1), []):
            if abs(C1(Wt, b, ga) - c1) > 1e-6 * c1: continue
            if r["mode"] == "collect":
                col[inst + (ga, Wt)][(b, K)] = float(r["J_del"])
            elif r["mode"] == "relay":
                Wb = float(r["Wb"])
                if abs(Wb - (1 - b) * Wt) >= 1: continue
                gb = 10 ** round(math.log10(Wb * 10 ** (float(r["snr1km_db"]) / 10)))
                rel[inst + (ga, Wt, float(gb), r["env"])][(b, K)] = float(r["J_del"])
    return rel, col, seeds


def L_of(lay):
    return float(json.load(open(os.path.join(ROOT, "layouts", lay[5:] + ".json")))["L"]) if lay.startswith("real:") else 12600.0


def bo(pts, val, N, rng):
    from scipy.stats import norm
    X = np.array([[b, math.log(k)] for b, k in pts]); X = (X - X.min(0)) / np.maximum(np.ptp(X, 0), 1e-9)
    S = [int(i) for i in rng.choice(len(pts), size=min(5, len(pts)), replace=False)]
    Y = {i: math.log(val[pts[i]]) for i in S}
    while len(S) < min(N, len(pts)):
        y = np.array([Y[i] for i in S]); z = (y - y.mean()) / max(y.std(), 1e-9); Xs = X[S]; fit = None
        for a in (0.1, 0.2, 0.4, 0.8):
            for c in (0.1, 0.2, 0.4, 0.8):
                Kx = np.exp(-0.5 * (((Xs[:, None] - Xs[None]) / [a, c]) ** 2).sum(-1)) + 1e-4 * np.eye(len(S))
                try: Lc = np.linalg.cholesky(Kx)
                except np.linalg.LinAlgError: continue
                w = np.linalg.solve(Lc.T, np.linalg.solve(Lc, z)); ll = -0.5 * z @ w - np.log(np.diag(Lc)).sum()
                if fit is None or ll > fit[0]: fit = (ll, a, c, Lc, w)
        _, a, c, Lc, w = fit
        R = [i for i in range(len(pts)) if i not in Y]
        Kr = np.exp(-0.5 * (((X[R][:, None] - Xs[None]) / [a, c]) ** 2).sum(-1))
        mu = Kr @ w; v = np.linalg.solve(Lc, Kr.T); sd = np.sqrt(np.maximum(1 - (v ** 2).sum(0), 1e-12))
        u = (z.min() - mu) / sd; ei = sd * (u * norm.cdf(u) + norm.pdf(u))
        j = R[int(np.argmax(ei))]; S.append(j); Y[j] = math.log(val[pts[j]])
    return pts[min(S, key=lambda i: Y[i])], len(S)


_G = {}


def _init():
    _G['rel'], _G['col'], _ = load(); _G['fields'] = {}


def one(key):
    rel, col, fields = _G['rel'], _G['col'], _G['fields']
    res = defaultdict(list); got = {}
    cu = rel[key]
    if {b for b, _ in cu} != set(B): return key, None, None
    pl, lay, M, E, s, ga, Wt, gb, env = key; c = col[key[:7]]
    if (lay, M, E, s) not in fields: fields[(lay, M, E, s)] = field(lay, M, E, L_of(lay), s)
    p, F = fields[(lay, M, E, s)]
    J = lambda q: cu[q]; best = min(cu.values()); rg = lambda q: cu[q] / best - 1
    pts = sorted(cu); n = len(pts)
    Kat = lambda b: sorted(k for bb, k in cu if bb == b); Bat = lambda k: sorted(b for b, kk in cu if kk == k)
    got = {}
    got["alg1"] = split_rule_v6.rule_v6(p, F, Wt, ga, gb, env, B, lambda b: {k: c[(b, k)] for k in Kat(b)})
    K0 = min(Kat(0.9), key=lambda k: (c[(0.9, k)], k))
    got["anchored"] = split_rule_v5.rule_v5(p, F, Wt, ga, gb, env, K0, c[(0.9, K0)], B, lambda b: {k: c[(b, k)] for k in Kat(b)})
    res["alg1"].append((rg(got["alg1"]), n)); res["tvt"].append((rg((0.9, K0)), len(Kat(0.9))))
    res["anchored"].append((rg(got["anchored"]), len(Kat(0.9)) + (len(Kat(got["anchored"][0])) if got["anchored"][0] != 0.9 else 0)))
    # screening
    U = (1 - p.rho) * p.Emax; Lam = len(F.wi_base) * p.lam_bits; sur = {}
    for K in Kat(0.9):
        terr = [o for o in v35.partition(F.pos, p.home, K, "kmeans") if len(o)]
        tc = 2 * np.mean([np.linalg.norm(F.pos[o].mean(axis=0) - p.home) for o in terr]) / p.v
        for b in B:
            if (b, K) not in cu: continue
            hb = min(Lam / (K * C1(Wt, b, ga)), 0.95); h9 = min(Lam / (K * C1(Wt, 0.9, ga)), 0.95)
            fb = max(1 - hb - tc * K * (p.Pf + (p.Ph - p.Pf) * hb) / U, 0.02)
            f9 = max(1 - h9 - tc * K * (p.Pf + (p.Ph - p.Pf) * h9) / U, 0.02)
            jc = c[(0.9, K)] * f9 / fb
            sur[(b, K)] = jc + split_rule_v5.penalty(p, F, K, C1(Wt, b, ga), jc, (1 - b) * Wt, gb, env)
    line = {(0.9, k) for k in Kat(0.9)}; order = sorted((q for q in sur if q not in line), key=lambda q: (sur[q], q))
    for m in (5, 10):
        S = line | set(order[:m]); got[f"screen{m}"] = min(S, key=lambda q: (cu[q], q))
        res[f"screen{m}"].append((rg(got[f"screen{m}"]), len(S)))
    # coordinate descent
    seen = set(); cur = (0.7, None)
    while True:
        b = cur[0]; ks = Kat(b); seen |= {(b, k) for k in ks}; k1 = min(ks, key=lambda k: (cu[(b, k)], k))
        bs = Bat(k1); seen |= {(x, k1) for x in bs}; b1 = min(bs, key=lambda x: (cu[(x, k1)], x))
        if (b1, k1) == cur: break
        cur = (b1, k1)
    got["coord"] = cur; res["coord"].append((rg(cur), len(seen)))
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    rr = [rg(min((pts[i] for i in rng.choice(n, size=min(40, n), replace=False)), key=J)) for _ in range(20)]
    res["random40"].append((float(np.mean(rr)), min(40, n)))
    for N in (20, 40):
        out = [bo(pts, cu, N, rng) for _ in range(5)]
        res[f"bo{N}"].append((float(np.mean([rg(q) for q, _ in out])), float(np.mean([u for _, u in out]))))
    return key, dict(res), got


def main():
    rel, col, seeds = load()
    keys = sorted(rel)
    if EVERY > 1:
        keys = [keys[i] for i in sorted(np.random.default_rng(16).choice(len(keys), size=max(1, len(keys) // EVERY), replace=False))]
    cho = {}
    if os.path.exists(CHO):
        for r in csv.DictReader(open(CHO, newline="")):
            k = (r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), float(r["ga"]), float(r["Wt"]), float(r["gb"]), r["env"])
            cho[k] = r
    print(f"verify test 16{part}{' ' + plan if plan else ''}: runs file {os.path.basename(RUNS)}, seeds {sorted(seeds)}, "
          f"{len(keys)} design questions")
    bad_seed = sorted(set(seeds) - set(D["seeds"]))
    if bad_seed: print("  SEEDS OUTSIDE THE PROTOCOL:", bad_seed)
    res = defaultdict(lambda: defaultdict(list)); mism = defaultdict(int); ndone = 0
    procs = int(opt("--procs", 1))
    if procs > 1:
        from multiprocessing import Pool
        pool = Pool(procs, initializer=_init); it = pool.imap_unordered(one, keys, chunksize=2)
    else:
        _init(); it = map(one, keys)
    for key, r1, got in it:
        if r1 is None: print("  incomplete", key); continue
        pl = key[0]; cu = rel[key]
        for m, v in r1.items(): res[pl][m] += v
        if key in cho:
            r = cho[key]
            for m in ("alg1", "anchored", "screen5", "screen10", "coord"):
                mism[m] += (float(r[f"beta_{m}"]), int(r[f"K_{m}"])) != (float(got[m][0]), int(got[m][1]))
            mism["opt"] += (float(r["beta_star"]), int(r["K_star"])) != min(cu, key=lambda q: (cu[q], q))
        ndone += 1
    print(f"  questions compared with the Ryzen choices file: {sum(1 for k in keys if k in cho)}; mismatched choices: {dict(mism)}")
    for pl, R in sorted(res.items()):
        A = {m: np.array(v) for m, v in R.items()}; mean = lambda m: A[m][:, 0].mean(); mx = lambda m: A[m][:, 0].max(); run = lambda m: A[m][:, 1].mean()
        print(f"== {pl}: {len(A['alg1'])} questions")
        print(f"  S1 screen-10 mean {100*mean('screen10'):.2f}% <= 0.30%: {'PASS' if mean('screen10') <= 0.003 else 'FAIL'}")
        print(f"  S2 screen-10 mean {100*mean('screen10'):.2f}% <= coord {100*mean('coord'):.2f}%: {'PASS' if mean('screen10') <= mean('coord') else 'FAIL'}")
        print(f"  S3 screen-10 max {100*mx('screen10'):.1f}% < coord max {100*mx('coord'):.1f}%: {'PASS' if mx('screen10') < mx('coord') else 'FAIL'}")
        print(f"  S4 screen-10 runs {run('screen10'):.1f} <= 0.8 x coord runs {run('coord'):.1f}: {'PASS' if run('screen10') <= 0.8 * run('coord') else 'FAIL'}")
        print(f"  S5 coord mean {100*mean('coord'):.2f}% < alg1 mean {100*mean('alg1'):.2f}%: {'PASS' if mean('coord') < mean('alg1') else 'FAIL'}")
        print(f"  S6 screen-10 mean {100*mean('screen10'):.2f}% < bo20 mean {100*mean('bo20'):.2f}% (own BO draws): "
              f"{'PASS' if mean('screen10') < mean('bo20') else 'FAIL'}")
        for m in ("alg1", "anchored", "tvt", "screen5", "screen10", "coord", "random40", "bo20", "bo40"):
            print(f"    {m:9s} mean {100*mean(m):7.3f}%  max {100*mx(m):6.2f}%  runs {run(m):6.1f}")


if __name__ == "__main__":
    main()

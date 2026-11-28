"""heldout2_link_c4.py -- second registered held-out test: the OVERFLOW-AWARE channel-aware v3.5 territorial surrogate
for C4 (twc/surrogate_c4_ovf.py). Protocol: twc/HELDOUT2_LINK_C4.md. Same design as heldout_link_c4.py except the
predictor, the seeds (105-109) and the added primary metric P4 (reserved-link regret).

  python twc/heldout2_link_c4.py predict  -> twc/heldout2_link_c4_predictions.csv (+ its SHA-256); commit and push first
  python twc/heldout2_link_c4.py run      -> twc/heldout2_link_c4_runs.csv (resumable)
  python twc/heldout2_link_c4.py extend   -> one extension by 4 of any sweep whose optimum is on its top edge
  python twc/heldout2_link_c4.py score    -> registered metrics
Run from the repo root."""
import csv, hashlib, json, math, os, subprocess, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)

CELLS = [(lay, M, E, C1) for lay in ("paper", "ring", "core")
         for (M, E, C1) in ((100, 1.5e6, 0.5e6), (100, 1.5e6, 1e6), (200, 3e6, 1e6))]
SEEDS = [105, 106, 107, 108, 109]
LINKS = ("fixed", "shared", "reserved")
PRED = os.path.join(HERE, "heldout2_link_c4_predictions.csv")
RUNS = os.path.join(HERE, "heldout2_link_c4_runs.csv")
SNR0_DB = 20.0; L = 12600.0; KCAP = 36


def predict():
    from theory_v3 import field
    from surrogate_c4_ovf import c4_curve_ovf
    snr0 = 10 ** (SNR0_DB / 10)
    with open(PRED, "w", newline="") as fh:
        wr = csv.writer(fh); wr.writerow(["layout", "M", "Emax", "C1", "seed", "link", "K_hat", "j_hat", "collected_frac", "curve"])
        for (lay, M, E, C1) in CELLS:
            for s in SEEDS:
                p, F = field(lay, M, E, L, s)
                for link in LINKS:
                    cu = c4_curve_ovf(p, F, link, C1, snr0, key=(lay, M, E, L, s))
                    K = min(cu, key=lambda q: (cu[q][0], q)) if cu else None
                    wr.writerow([lay, M, E, C1, s, link, K, cu[K][1] if cu else None, round(cu[K][2], 4) if cu else None,
                                 json.dumps({k: round(v[0], 1) for k, v in cu.items()})])
                    print(f"{lay} M{M} C1 {C1:.2g} s{s} {link:8s}: K_hat {K}", flush=True)
    h = hashlib.sha256(open(PRED, "rb").read()).hexdigest()
    print(f"\nSHA-256 {os.path.basename(PRED)}: {h}")


def preds():
    P = {}
    for r in csv.DictReader(open(PRED)):
        P[(r["layout"], int(r["M"]), float(r["C1"]), int(r["seed"]), r["link"])] = int(r["K_hat"]) if r["K_hat"] else None
    return P


def sweep(P, lay, M, C1, s):
    ks = [P[(lay, M, C1, s, l)] for l in LINKS if P[(lay, M, C1, s, l)] is not None]
    top = max(12, min(KCAP, (max(ks) if ks else 12) + 4))
    return list(range(2, top + 1))


LINK_ARGS = {"fixed": ("fixed", "c1"), "shared": ("shared_ps", "ps"), "reserved": ("reserved", "ps")}


def run(extend=None):
    P = preds()
    for (lay, M, E, C1) in CELLS:
        for link in LINKS:
            lk, pr = LINK_ARGS[link]
            for s in SEEDS:
                Ks = sweep(P, lay, M, C1, s) if extend is None else extend.get((lay, M, C1, s, link), [])
                if not Ks: continue
                cmd = [sys.executable, os.path.join(HERE, "run_link.py"), RUNS, "--planner", "cyc",
                       "--cells", f"{lay}:{M}:{E:g}", "--seeds", str(s), "--K", *map(str, Ks),
                       "--link", lk, "--C1", f"{C1:g}", "--plan-rate", pr, "--snr0-db", f"{SNR0_DB:g}"]
                subprocess.run(cmd, check=True, cwd=ROOT)


def sims():
    S = collections.defaultdict(dict); Hrows = []
    back = {"fixed": "fixed", "shared_ps": "shared", "reserved": "reserved"}
    for r in csv.DictReader(open(RUNS)):
        key = (r["layout"], int(r["M"]), float(r["C1"]), int(r["seed"]), back[r["link"]])
        S[key][int(r["K"])] = float(r["J"])
        if r["link"] == "shared_ps": Hrows.append(r)
    return S, Hrows


def edges():
    """(instance, link) whose simulated optimum is at the top of its sweep: extend once by 4 (protocol)."""
    S, _ = sims(); ext = {}
    for key, d in S.items():
        K = min(d, key=lambda k: (d[k], k))
        if K == max(d) and K < KCAP + 4: ext[key] = list(range(max(d) + 1, max(d) + 5))
    return ext


def score():
    P = preds(); S, Hrows = sims()
    opt = {k: min(d, key=lambda q: (d[q], q)) for k, d in S.items()}
    def regret(key):
        d = S[key]; Kh = P[key]
        if Kh is None: return None
        Kn = min(d, key=lambda k: (abs(k - Kh), k))
        return d[Kn] / d[opt[key]] - 1, Kn != Kh
    inst = sorted({k[:4] for k in S})
    print(f"instances with runs: {len(inst)} of {len(CELLS) * len(SEEDS)}")
    edge = [k for k in S if opt[k] == max(S[k])]
    print(f"optima on the top edge of their sweep: {len(edge)} {sorted(edge)[:6]}")
    p1 = []
    for i in inst:
        f, sh = i + ("fixed",), i + ("shared",)
        if f in opt and sh in opt and P[f] is not None and P[sh] is not None:
            p1.append(abs((P[sh] - P[f]) - (opt[sh] - opt[f])) <= 1)
    n_all = sum(1 for i in inst if i + ("fixed",) in opt and i + ("shared",) in opt)
    print(f"\nP1 shared-band shift within one UAV: {sum(p1)}/{len(p1)} = {np.mean(p1):.0%} of instances with predictions; "
          f"strict (no prediction = miss): {sum(p1)}/{n_all} = {sum(p1) / n_all:.0%}  (pass >= 70%)")
    for link in LINKS:
        R = [regret(k) for k in S if k[4] == link and regret(k) is not None]
        reg = np.array([x[0] for x in R]); approx = sum(x[1] for x in R)
        w1 = [abs(P[k] - opt[k]) <= 1 for k in S if k[4] == link and P[k] is not None]
        tag = {"shared": "P2", "fixed": "P3", "reserved": "P4"}[link]
        print(f"{tag} {link:8s}: K_hat within one UAV {sum(w1)}/{len(w1)} ({np.mean(w1):.0%}); regret mean {reg.mean():+.1%}, "
              f"median {np.median(reg):+.1%}, p90 {np.quantile(reg, .9):+.1%}, worst {reg.max():+.1%}"
              f"{' (pass: mean <= 10%)' if link in ('shared', 'reserved') else ''}; K_hat not simulated (nearest used): {approx}")
    r1 = [S[i + ("shared",)][opt[i + ("shared",)]] / S[i + ("fixed",)][opt[i + ("fixed",)]] for i in inst
          if i + ("shared",) in opt and i + ("fixed",) in opt]
    m1 = [opt[i + ("shared",)] != opt[i + ("fixed",)] for i in inst if i + ("shared",) in opt and i + ("fixed",) in opt]
    print(f"\nS1 J shared/fixed at own optima: median {np.median(r1):.2f} (range {min(r1):.2f}-{max(r1):.2f}); "
          f"optimum moved in {sum(m1)}/{len(m1)} ({np.mean(m1):.0%})  (criterion 1: median >= 1.1 and >= 30%)")
    r2 = [S[i + ("reserved",)][opt[i + ("reserved",)]] / S[i + ("shared",)][opt[i + ("shared",)]] for i in inst
          if i + ("reserved",) in opt and i + ("shared",) in opt]
    d2 = [opt[i + ("reserved",)] - opt[i + ("shared",)] for i in inst if i + ("reserved",) in opt and i + ("shared",) in opt]
    print(f"S2 J reserved/shared at own optima: median {np.median(r2):.2f} (range {min(r2):.2f}-{max(r2):.2f}); "
          f"K*_reserved - K*_shared median {np.median(d2):+.0f} (range {min(d2):+d}..{max(d2):+d}), "
          f"|dK| >= 1 in {np.mean([abs(x) >= 1 for x in d2]):.0%}  (criterion 3: median ratio >= 1.5 or >= 50% move)")
    from run_link import h_pf
    err = collections.defaultdict(list)
    for r in Hrows:
        C1 = float(r["C1"]); W = C1 / math.log2(1 + 10 ** (SNR0_DB / 10))
        Hp = h_pf(W, int(r["M"]) * 5e3 * (1 - float(r["drop_frac"])), int(r["K"]), 10 ** (SNR0_DB / 10))
        if np.isfinite(Hp) and Hp > 0: err[r["layout"]].append(float(r["H_meas"]) / Hp - 1)
    print("S4 measured H / product form (overflow-corrected) - 1: " +
          "; ".join(f"{lay} median {np.median(v):+.1%} (n {len(v)})" for lay, v in sorted(err.items())))
    print("\nper cell (shift hits / instances, mean shared regret):")
    for (lay, M, E, C1) in CELLS:
        ii = [i for i in inst if i[:3] == (lay, M, C1)]
        h = [abs((P[i + ("shared",)] - P[i + ("fixed",)]) - (opt[i + ("shared",)] - opt[i + ("fixed",)])) <= 1
             for i in ii if i + ("shared",) in opt and i + ("fixed",) in opt
             and P[i + ("shared",)] is not None and P[i + ("fixed",)] is not None]
        rg = [regret(i + ("shared",))[0] for i in ii if i + ("shared",) in S and P[i + ("shared",)] is not None]
        print(f"   {lay:5s} M{M} C1 {C1/1e6:g}: {sum(h)}/{len(h)}, {np.mean(rg):+.1%}" if h else
              f"   {lay:5s} M{M} C1 {C1/1e6:g}: no shared-link prediction (surrogate infeasible)")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "predict": predict()
    elif mode == "run": run()
    elif mode == "extend":
        ext = edges(); print(f"extending {len(ext)} (instance, link) sweeps by 4: {sorted(ext)}"); run(ext)
    elif mode == "score": score()
    else: raise SystemExit(__doc__)

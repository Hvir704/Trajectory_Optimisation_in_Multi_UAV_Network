"""The workload rule of Deng et al. (Ad Hoc Netw. 174:103844, 2025), adapted, against our designs (25 Dec 2026; POST HOC on the 96 settings of tests 26 and 27, stored designs of ours and of C, C2 not re-run).
Their rule: a given total of N identical UAVs is divided over the bases in proportion to the number of sensors. Adapted here: every station uses the whole band with one common split; every UAV gets the same energy, so the energy of a station follows its UAVs.
Their paper has no band split and takes N as given, so both are TUNED here in favour of the rule: N from G to 6G (at least one UAV per station, largest remainder), split 1-11 slices, best summed age on tour start 0. Score: tour starts 1-7, 100 ln.
Not their trajectories (deep reinforcement learning) and not their moving ground vehicles.   python twc/check_workload_rule.py"""
import collections, csv, json, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
from check_log_design import J1
from check_log_links import full
def divide(m, N):
    q = N * m / m.sum(); k = np.maximum(np.floor(q).astype(int), 1)
    while k.sum() < N: k[np.argmax(q - k)] += 1
    while k.sum() > N: i = np.where(k > 1)[0]; k[i[np.argmin((q - k)[i])]] -= 1
    return k
def job(k):
    n = nw.Net(*k[1:]); best = (np.inf, None)
    for N in range(n.G, 6 * n.G + 1):
        K = np.minimum(divide(n.m.astype(float), N), 8); u = K / K.sum()
        for a in range(1, n.S):
            d = (np.tile([1] * a + [2] * (n.S - a), (n.G, 1)), u, K); J = J1(n, d)
            if J < best[0]: best = (J, d)
    J, s = full(n, best[1]); return k, J, s, [int(x) for x in best[1][2]], int((best[1][0][0] == 1).sum())
if __name__ == "__main__":
    print(__doc__); S = collections.defaultdict(dict)
    for f in ("heldout26_runs.csv", "heldout27_runs.csv"):
        for r in csv.DictReader(open(os.path.join(HERE, f))):
            if r.get("sim", "network") == "network": S[(r["part"], r["layout"], int(r["M"]), float(r["E"]), int(r["seed"]), int(r["G"]), float(r["W"]), float(r["ga"]), float(r["gb"]))][r["method"] + r["runs"]] = (100 * np.log(float(r["J"])), int(r["served"]))
    with Pool(2) as p: Z = p.map(job, list(S), chunksize=1)
    R = np.array([100 * np.log(z[1]) for z in Z]); g = lambda m: np.array([S[z[0]][m][0] for z in Z]); W = np.array([z[0][6] for z in Z]); ref = np.minimum(g("C0"), g("C20")); m = g("mid40")
    for nm, q in (("all 96", W > 0), ("200 kHz", W == 2e5), ("1 MHz", W == 1e6)):
        print(f"{nm}: ours (40 runs) against the rule mean {(m-R)[q].mean():+.1f}, median {np.median((m-R)[q]):+.1f}, ours better in {int((m<R)[q].sum())} of {int(q.sum())}; the rule against the better of C and C2 mean {(R-ref)[q].mean():+.1f}, median {np.median((R-ref)[q]):+.1f}, better in {int((R<ref)[q].sum())}")
    print(f"settings with every sensor served: rule {sum(z[2] for z in Z)}, C {int(sum(S[z[0]]['C0'][1] for z in Z))}, ours {int(sum(S[z[0]]['mid40'][1] for z in Z))} of {len(Z)}; worst for ours {(m-R).max():+.1f}, best {(m-R).min():+.1f}; mean total fleet of the rule {np.mean([sum(z[3]) for z in Z]):.1f}")
    best3 = np.minimum(ref, R)
    for nm, q in (("all 96", W > 0), ("200 kHz", W == 2e5), ("1 MHz", W == 1e6)): print(f"{nm}: ours against the best of C, C2 and the rule: mean {(m-best3)[q].mean():+.1f}, median {np.median((m-best3)[q]):+.1f} (without the rule {(m-ref)[q].mean():+.1f}, {np.median((m-ref)[q]):+.1f}); worse by more than 1 in {int((m-best3 > 1)[q].sum())}")
    json.dump([[list(z[0]), z[1], z[2], z[3], z[4]] for z in Z], open(os.path.join(HERE, "check_workload_rule_data.json"), "w"))
    ok = np.array([bool(z[2]) for z in Z]); print(f"only where the rule serves every sensor ({int(ok.sum())}): ours mean {(m-R)[ok].mean():+.1f}, median {np.median((m-R)[ok]):+.1f}")

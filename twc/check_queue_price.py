"""Why is the queue price 19% too low, and is the derivative with coupling exact? (25 Dec 2026, seen seeds.) d J / d ln(backhaul rate) of a station run alone (3 stations on separate slices, hover interference off, as check_log_prices.py), averaged over 8 tour
starts: finite differences with all backhaul rates of the band times (1 +- e); P0: price of network.c (rates of the others unchanged); P1: price with coupling (network_q.c: a queue that empties earlier gives its share to the others for that time)."""
import ctypes, os, sys; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from multiprocessing import Pool
LAY = (("paper", 200, 3.0e6, 1), ("real:chicago_aot", 93, 3.46e6, 253), ("real:metr_la", 151, 3.04e6, 262)); LQ = ctypes.CDLL(os.path.join(HERE, "dyn", "libnetwork_q.so")); LQ.network_q.argtypes = nw.L.network.argtypes
class Q: network = LQ.network_q
def job(a):
    lay, W, K, na = a; n = nw.Net(*lay, 3, W, 1e8, 1e8); use = np.zeros((3, 12), int); R = []
    for g in range(3): use[g, 4 * g:4 * g + na] = 1; use[g, 4 * g + na:4 * g + 4] = 2
    d = (use, np.full(3, 1 / 3), [K] * 3); r = lambda mb=1.: np.mean([n.run(d, k, mb=mb, hu=1e-9)[0] for k in range(8)], 0); o = r(); keep = nw.L; nw.L = Q; q = r(); nw.L = keep; assert np.array_equal(o[:, 0], q[:, 0])
    fd = {e: -(r(np.exp(e))[:, 0] - r(np.exp(-e))[:, 0]) / (2 * e) for e in (.03, .1)}
    return [(W, K, o[g, 7], 100 * fd[.03][g] / o[g, 0], 100 * fd[.1][g] / o[g, 0], 100 * o[g, 5] / o[g, 0], 100 * q[g, 5] / o[g, 0]) for g in range(3)]
def reuse(a):
    """all stations use the same slices (na access, the rest backhaul): backhaul of one station interferes at the others, uploads and flights are untouched; all rates scaled together, summed age"""
    lay, G, W, K, na = a; n = nw.Net(*lay, G, W, 1e8, 1e8); d = (np.tile([1] * na + [2] * (12 - na), (G, 1)), np.full(G, 1 / G), [K] * G); r = lambda mb=1.: np.mean([n.run(d, k, mb=mb, hu=1e-9)[0] for k in range(8)], 0); o = r(); keep = nw.L; nw.L = Q; q = r(); nw.L = keep
    J = o[:, 0].sum(); return (W, K, 0, -100 * (r(np.exp(.03))[:, 0].sum() - r(np.exp(-.03))[:, 0].sum()) / (.06 * J), 0, 100 * o[:, 5].sum() / J, 100 * q[:, 5].sum() / J)
if __name__ == "__main__":
    print(__doc__); J = [(l, W, K, na) for l in LAY for W in (2e5, 1e6) for K in (1, 2, 4) for na in (2, 3)]
    with Pool(2) as p:
        R = np.array([x for z in p.map(job, J) for x in z])
        A = [(l, G, W, K, na) for l in LAY for G in (3, 4) for W in (2e5, 1e6) for K in (1, 3) for na in (6, 9)]; Z = np.array(p.map(reuse, A))
    x = Z; print(f"stations that reuse the whole band, aligned slices: n {len(x)}; measured mean {x[:, 3].mean():.2f}%; ratio of sums P0 {x[:, 5].sum()/x[:, 3].sum():.3f}, P1 {x[:, 6].sum()/x[:, 3].sum():.3f}; correlation P0 {np.corrcoef(x[:, 3], x[:, 5])[0, 1]:.3f}, P1 {np.corrcoef(x[:, 3], x[:, 6])[0, 1]:.3f}; mean |error| P0 {np.abs(x[:, 5]-x[:, 3]).mean():.2f}, P1 {np.abs(x[:, 6]-x[:, 3]).mean():.2f}; P0 <= P1 in {int((x[:, 5] <= x[:, 6] + 1e-9).sum())}")
    for nm, q in (("separate slices, all", R[:, 0] > 0), ("one UAV per station (no coupling)", R[:, 1] == 1), ("two", R[:, 1] == 2), ("four", R[:, 1] == 4), ("200 kHz", R[:, 0] == 2e5), ("1 MHz", R[:, 0] == 1e6)):
        x = R[q]; print(f"{nm}: n {len(x)}; measured (step 3% / 10%) mean {x[:, 3].mean():.2f} / {x[:, 4].mean():.2f}%; ratio of sums to the 3% differences: P0 {x[:, 5].sum()/x[:, 3].sum():.3f}, P1 {x[:, 6].sum()/x[:, 3].sum():.3f}; correlation P0 {np.corrcoef(x[:, 3], x[:, 5])[0, 1]:.3f}, P1 {np.corrcoef(x[:, 3], x[:, 6])[0, 1]:.3f}; mean |error| P0 {np.abs(x[:, 5]-x[:, 3]).mean():.2f}, P1 {np.abs(x[:, 6]-x[:, 3]).mean():.2f}; P0 <= P1 in {int((x[:, 5] <= x[:, 6] + 1e-9).sum())}")

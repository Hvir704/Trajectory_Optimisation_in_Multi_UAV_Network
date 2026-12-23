"""install(): replaces channel_params.relay_fade in this process by a version whose time loop runs in C (fast_relay.c); the set-up lines are the registered ones.
python twc/fast_relay.py test   compares deliveries bit for bit with the registered function, and whole jobs with the stored rows of test 23."""
import ctypes, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import channel_params as cp
ORIG = cp.relay_fade


class St(ctypes.Structure): _fields_ = [("it", ctypes.c_long), ("vi", ctypes.c_long), ("no", ctypes.c_long), ("busy", ctypes.c_double), ("phase", ctypes.c_int)]


def lib():
    so, c = "/tmp/fast_relay.so", os.path.join(HERE, "fast_relay.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c): subprocess.run(["gcc", "-O2", "-fno-fast-math", "-ffp-contract=off", "-shared", "-fPIC", "-o", so, c], check=True)
    f = ctypes.CDLL(so).relay_loop; f.restype = ctypes.c_int; P, L, I, D = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_double
    f.argtypes = [P, L, P, D, I, L] + [P] * 18; return f


_f = None


def fast(ch, trace, records, Wb, snr_1km_db, env, shd, home=(0.0, 0.0), dt=2.0, T_end=None, stats=None):
    import delivery as dv
    recs = sorted(records, key=lambda r: r.t_launch)
    K = 1 + max(r.drone for r in recs)
    T_end = T_end or max(r.t_land for r in recs)
    grid = np.arange(0.0, T_end + dt, dt); nt = len(grid)
    pos = {}; air = np.zeros((K, nt), np.uint8)
    for k in range(K):
        wp = sorted(trace["wp"].get(k, []))
        if not wp: continue
        tt = np.array([a for a, _, _ in wp]); xx = np.array([b for _, b, _ in wp]); yy = np.array([c for _, _, c in wp])
        pos[k] = np.hypot(np.interp(grid, tt, xx) - home[0], np.interp(grid, tt, yy) - home[1])
        for r in recs:
            if r.drone == k: air[k, (grid >= r.t_launch) & (grid < r.t_land)] = 1
    snr = {k: dv.snr_b(pos[k], snr_1km_db, env, cp.H_UAV) * shd[k] for k in pos}
    kdb = {k: cp.k_of_theta_db(ch, cp.theta_b(pos[k])) for k in pos}
    lands = [sorted(r.t_land for r in recs if r.drone == k) for k in range(K)]; lo = np.cumsum([0] + [len(x) for x in lands]).astype(np.int64); land = np.array([y for x in lands for y in x], float)
    vis = sorted(dv.visits(trace), key=lambda v: v[3]); nv = len(vis)
    vk, vj = np.array([v[0] for v in vis], np.int32), np.array([v[1] for v in vis], np.int32); vta, vtu = np.array([v[2] for v in vis], float), np.array([v[3] for v in vis], float); bits = np.array([max(v[4], 1.0) for v in vis], float)
    li, head, tail = (np.zeros(K, np.int64) for _ in range(3)); item = np.zeros(K * max(nv, 1), np.int64); oj = np.zeros(nv + 1, np.int32); od, og = np.zeros(nv + 1), np.zeros(nv + 1)
    s = St(); rt = (ctypes.c_void_p * (K * (K + 1)))(); hold = []; mk, mn = ctypes.c_int(), ctypes.c_int(); q = lambda a: a.ctypes.data
    while _f(ctypes.byref(s), nt, q(grid), dt, K, nv, q(vk), q(vj), q(vta), q(vtu), q(bits), q(lo), q(land), q(li), q(air), rt, q(head), q(tail), q(item), ctypes.byref(mk), ctypes.byref(mn), q(oj), q(od), q(og)):
        k, n = mk.value, mn.value; a = np.ascontiguousarray((Wb / n) * cp.erg_fast(n * snr[k], kdb[k]), float); hold.append(a); rt[k * (K + 1) + n] = q(a)
    j_ = [v[1] for v in vis]; out = list(zip(oj[:s.no].tolist(), od[:s.no].tolist(), og[:s.no].tolist()))
    for k in range(K):
        for x in range(head[k], tail[k]): c = item[k * nv + x]; out.append((j_[c], T_end, vis[c][2]))
    out += [(v[1], T_end, v[2]) for v in ()]
    if stats is not None: stats["busy_frac"] = s.busy / max(grid[-1], 1e-9)
    return out


def install():
    global _f
    _f = lib(); cp.relay_fade = fast


def test():
    import contextlib, csv, io, random, time
    import fast_uavj, heldout19_channels as t19, heldout24_upper as h
    fast_uavj.install(); install(); n = [0, 0, 0]; T = [0, 0]

    def both(*a, **k):
        s1, s2 = {}, {}; k.pop("stats", None); t0 = time.time(); x = ORIG(*a, stats=s1, **k); t1 = time.time(); y = fast(*a, stats=s2, **k); T[0] += t1 - t0; T[1] += time.time() - t1
        n[0] += 1; n[1] += len(x); n[2] += [tuple(map(float, z)) for z in x] != [tuple(map(float, z)) for z in y] or s1 != s2; both.st = s1; return x
    LA = ("real:metr_la", 151, 3.04e6); P23 = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); random.seed(9); J = [j for j in t19.jobs(P23) if j[0] != "N"]
    def wrap(*a, **k): st = k.get("stats"); x = both(*a, **k); st.update(both.st) if st is not None else None; return x
    cp.relay_fade = wrap
    for j in random.sample(J, 40):
        with contextlib.redirect_stdout(io.StringIO()): t19.work(j)
    print(f"faded backhaul runs compared: {n[0]} ({n[1]} deliveries), different: {n[2]}; {T[0]:.0f} s in Python, {T[1]:.0f} s with the C loop"); cp.relay_fade = fast
    rows = {}
    for r in csv.DictReader(open(os.path.join(HERE, "heldout23_runs.csv"))):
        if not r["world"].startswith("E:"): rows.setdefault((r["world"], r["planner"], int(r["K"]), round(float(r["Wa"]), 1), float(r["ga"])), []).append({k: v for k, v in r.items() if k != "secs"})
    S = random.sample(J, 100); bad = 0; t0 = time.time()
    for j in S:
        with contextlib.redirect_stdout(io.StringIO()): o = t19.work(j)
        bad += [{k: str(r.get(k, "")) for k in t19.FIELDS if k != "secs"} for r in o] != rows[(j[0], j[1], j[5], round(j[7], 1), float(j[8]))]
    print(f"whole jobs compared with the stored rows of test 23: {len(S)}, different: {bad}; {(time.time() - t0) / len(S):.2f} s per job")


if __name__ == "__main__": test()

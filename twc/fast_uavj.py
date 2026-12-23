"""install(): replaces cyclic_sched.Ctx.uav_J in this process by its C version (fast_uavj.c); no registered file is edited. Falls back to the Python code
where a legacy flag is set.   python twc/fast_uavj.py test   compares it with the Python code: every surrogate evaluation of several planner builds, and
whole jobs against the rows stored in tests 23 and 24, all bit for bit."""
import array, ctypes, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import cyclic_sched as cs
ORIG = cs.Ctx.uav_J


def lib():
    so, c = os.path.join("/tmp", "fast_uavj.so"), os.path.join(HERE, "fast_uavj.c")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c): subprocess.run(["gcc", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fno-builtin-pow", "-shared", "-fPIC", "-o", so, c, "-lm"], check=True)
    f = ctypes.CDLL(so).uavj; f.restype = ctypes.c_double; I, P, D = ctypes.c_int, ctypes.c_void_p, ctypes.c_double; f.argtypes = [P, I, P, I, I, I, I, P, P, P] + [D] * 10; return f


_f = None


def fast(self, seq, members, k):
    p = self.p
    if getattr(p, "legacy_depart", False) or getattr(p, "legacy_breach", False): return ORIG(self, seq, members, k)
    a = self.__dict__.get("_c")
    if a is None:
        d = array.array("d", [x for r in self.D for x in r]); a = self._c = (d, array.array("d", self.dh), array.array("d", self.w))
    s, m = array.array("i", seq), array.array("i", members); q = lambda x: x.buffer_info()[0]
    J = _f(q(s), len(s), q(m), len(m), k, self.K, self.M, q(a[0]), q(a[1]), q(a[2]), self.lam, p.R, p.B_bits, p.Ph, p.v, self.Pf_v, self.E_usable, self.burn, self.H, self.t_c)
    if J < 0: raise RuntimeError("surrogate clock did not advance")
    return J


def install():
    global _f
    _f = lib(); cs.Ctx.uav_J = fast


def test():
    import contextlib, csv, io, random, time
    import heldout22_effrate as t22, heldout19_channels as t19, heldout24_upper as h
    install(); n = [0, 0]

    def both(self, seq, members, k):
        a, b = ORIG(self, seq, members, k), fast(self, seq, members, k); n[0] += 1; n[1] += a != b; return a
    LA = ("real:metr_la", 151, 3.04e6); P23 = dict(t19.PART["b"], SEEDS=[262], CELLS=[LA], KGRID={LA: list(range(1, 10))}); random.seed(4); J = [j for j in t19.jobs(P23)]
    cs.Ctx.uav_J = both
    for j in random.sample([x for x in J if x[1] == "cyc"], 8) + random.sample([x for x in t19.jobs(h.PART["u2"]) if x[1] == "cyc"], 2):
        with contextlib.redirect_stdout(io.StringIO()): t19.work(j[:6] + ((1,) if j[4] > 4e6 else (j[6],)) + j[7:])
    print(f"surrogate evaluations compared: {n[0]}, different: {n[1]}"); cs.Ctx.uav_J = fast
    rows = {}
    for fn in ("heldout23_runs.csv", "heldout24_u1_runs.csv"):
        for r in csv.DictReader(open(os.path.join(HERE, fn))):
            if not r["world"].startswith("E:"): rows.setdefault((r["world"], r["planner"], int(r["K"]), int(r["seed"]), round(float(r["Wa"]), 1), float(r["ga"])), []).append({k: v for k, v in r.items() if k != "secs"})
    key = lambda j: (j[0], j[1], j[5], j[6], round(j[7], 1), float(j[8])); S = random.sample(J, 40) + random.sample([j for j in t19.jobs(h.PART["u1"]) if key(j) in rows], 20); bad = 0; t = [0, 0]
    old = {}
    for r in csv.DictReader(open(os.path.join(HERE, "heldout24_u1_runs.csv"))): old[(r["world"], r["planner"], int(r["K"]), int(r["seed"]), round(float(r["Wa"]), 1), float(r["ga"]))] = float(r["secs"])
    for j in S:
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()): o = t19.work(j)
        if key(j) in old: t[0] += old[key(j)]; t[1] += time.time() - t0
        bad += [{k: str(r.get(k, "")) for k in t19.FIELDS if k != "secs"} for r in o] != rows[key(j)]
    print(f"whole jobs compared with the stored rows: {len(S)}, different: {bad}; the 20 jobs of test 24: {t[0]:.0f} s before, {t[1]:.0f} s now")


if __name__ == "__main__": test()

"""Launcher for test 24's runs (erratum in HELDOUT24_ERRATUM.md): heldout24_upper.py's own resume step identifies a job without its seed, so with the
two seeds of part u1 in one file it takes complete jobs for duplicates and drops them. This launcher identifies jobs with the seed, then calls the same
registered job list and runner (heldout24_upper.PART, heldout19_channels.jobs / run_all). Scoring stays with heldout24_upper.py.
  python twc/heldout24_launch.py u1 u2 --procs 2        python twc/heldout24_launch.py check"""
import collections, csv, io, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout24_upper as h, fast_uavj, fast_relay
key = lambda r: (r["world"], r["planner"], r["layout"], int(r["M"]), float(r["Emax"]), int(r["K"]), int(r["seed"]), round(float(r["Wa"]), 1), float(r["ga"]))


def state(P, fn, write):
    if not os.path.exists(fn): return 0, 0
    raw = open(fn).read(); hdr = ",".join(t19.FIELDS); body = [x for x in raw.split("\n")[1:] if x]
    if body and not raw.endswith("\n"): body = body[:-1]
    body = [x for x in body if len(x.split(",")) == len(t19.FIELDS)]; rows = list(csv.DictReader(io.StringIO("\n".join([hdr] + body)))); c = collections.Counter(map(key, rows))
    exp = {(j[0], j[1], j[2], j[3], float(j[4]), j[5], j[6], round(j[7], 1), float(j[8])): len(j[9]) + 1 for j in t19.jobs(P)}; good = {k for k, n in c.items() if exp.get(k) == n}
    if write:
        tmp = fn + ".tmp"; open(tmp, "w").write("\n".join([hdr] + [x for x, r in zip(body, rows) if key(r) in good]) + "\n"); os.replace(tmp, fn)
    return len(good), len(c) - len(good)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        for x, P in h.PART.items(): print(x, "complete, incomplete jobs:", state(P, h.f_(x + "_runs.csv"), False), "of", len(t19.jobs(P)))
        sys.exit()
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 2
    fast_uavj.install(); fast_relay.install()                                    # C version of the C4 planner's surrogate, and of the faded-backhaul loop, bit-identical (fast_uavj.txt, fast_relay.txt)
    for x in [a for a in sys.argv[1:] if a in h.PART]:
        fn = h.f_(x + "_runs.csv"); print(x, "complete jobs kept, incomplete dropped:", state(h.PART[x], fn, True), flush=True); t0 = time.time()
        t19.run_all(t19.jobs(h.PART[x]), fn, procs); print(f"RUN COMPLETE {x} {(time.time() - t0) / 60:.0f} min", flush=True)

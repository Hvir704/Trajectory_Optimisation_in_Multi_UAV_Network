"""Run one collection simulation (as twc/delivery_runner.py does) and write
  (1) its trace in the SIM2 text format (SIM2_SPEC.md, Section 5) with the requested backhaul configurations, and
  (2) simulator 1's results for the same trace (twc/delivery.py: collect, carry, relay J and busy fraction).
Usage (one job): python twc/sim2/export_trace.py OUTDIR planner layout M Emax K seed C1 "Wb,snr_db,env;Wb,snr_db,env;..."
Files: OUTDIR/<tag>.trace, OUTDIR/<tag>.sim1 with tag = planner_layout_M_Emax_K_seed_C1."""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)


def tag_of(pl, lay, M, E, K, seed, C1):
    return f"{pl}_{lay}_{M}_{E:g}_{K}_{seed}_{C1:.1f}"


def export(outdir, pl, lay, M, E, K, seed, C1, cfgs):
    import run_grid
    import delivery as dv
    box = {}

    def hook(sim):
        sim.p.R = C1
        sim.trace = {"wp": {}, "visit": [], "land": []}
        box["sim"] = sim
    run_grid._SIM_HOOK = hook
    t0 = time.time()
    from delivery_runner_real import side
    row = run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, side(lay), 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records
    w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    tag = tag_of(pl, lay, M, E, K, seed, C1); os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, tag + ".trace"), "w") as fh:
        fh.write(f"HEADER {F.M} {K} {float(Tb)!r} {float(T)!r} {float(p.home[0])!r} {float(p.home[1])!r} 100.0 10.0\n")
        fh.write("W " + " ".join(repr(float(x)) for x in w) + "\n")
        for k in sorted(tr["wp"]):
            for t, x, y in tr["wp"][k]: fh.write(f"WP {k} {float(t)!r} {float(x)!r} {float(y)!r}\n")
        for k, j, tv, tue, bits in tr["visit"]:
            fh.write(f"VISIT {k} {j} {float(tv)!r} {'nan' if tue is None else repr(float(tue))} {float(bits)!r}\n")
        for k, t in tr["land"]: fh.write(f"LAND {k} {float(t)!r}\n")
        for wb, s1, env in cfgs: fh.write(f"CFG {wb!r} {s1!r} {env}\n")
    out = [f"MODE collect {float(dv.age_J(dv.collect(tr), F.M, w, Tb, T))!r}",
           f"MODE carry {float(dv.age_J(dv.carry(tr, recs), F.M, w, Tb, T))!r}"]
    for wb, s1, env in cfgs:
        st = {}
        deliv = dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), stats=st)
        out.append(f"RELAY {wb!r} {s1!r} {env} {float(dv.age_J(deliv, F.M, w, Tb, T))!r} {float(st['busy_frac'])!r}")
    out.append(f"J_SIM_AGE {float(row['J_age'])!r}")
    out.append(f"SECS {time.time() - t0:.1f}")
    with open(os.path.join(outdir, tag + ".sim1"), "w") as fh: fh.write("\n".join(out) + "\n")
    return tag


if __name__ == "__main__":
    a = sys.argv[1:]
    cfgs = [(float(x.split(",")[0]), float(x.split(",")[1]), x.split(",")[2]) for x in a[8].split(";") if x]
    print(export(a[0], a[1], a[2], int(a[3]), float(a[4]), int(a[5]), int(a[6]), float(a[7]), cfgs))

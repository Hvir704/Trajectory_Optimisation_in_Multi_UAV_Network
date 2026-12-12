"""Simulator 1's relay at decreasing time steps against SIM2 on the same trace (black-box: delivery.relay(dt=...)).
Usage: python twc/sim2/dt_probe.py planner layout M Emax K seed C1 "Wb,snr,env;..."  -> prints a table and writes
twc/sim2/dt_probe_<tag>.txt"""
import os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (TWC, ROOT, HERE):
    if d not in sys.path: sys.path.insert(0, d)
import run_grid
import delivery as dv
from export_trace import export, tag_of


def main():
    a = sys.argv[1:]
    pl, lay, M, E, K, seed, C1 = a[0], a[1], int(a[2]), float(a[3]), int(a[4]), int(a[5]), float(a[6])
    cfgs = [(float(x.split(",")[0]), float(x.split(",")[1]), x.split(",")[2]) for x in a[7].split(";") if x]
    box = {}

    def hook(sim):
        sim.p.R = C1; sim.trace = {"wp": {}, "visit": [], "land": []}; box["sim"] = sim
    run_grid._SIM_HOOK = hook
    run_grid.one((lay, M, E, K, seed, "exclude", "launch", 0, 0.0, "prior", 0.0, pl, 12600.0, 43200.0, 1200))
    sim = box["sim"]; p = sim.p; F = sim.field; tr, recs = sim.trace, sim.records; w, Tb, T = F.wi_base, p.T_burnin, p.T_horizon
    Jc = dv.age_J(dv.collect(tr), F.M, w, Tb, T)
    tmp = tempfile.mkdtemp(); tag = export(tmp, pl, lay, M, E, K, seed, C1, cfgs)
    out = subprocess.run([os.path.join(HERE, "sim2"), os.path.join(tmp, tag + ".trace")], capture_output=True, text=True).stdout
    s2 = {(float(l.split()[1]), round(float(l.split()[2]), 3), l.split()[3]): (float(l.split()[4]), float(l.split()[5]))
          for l in out.splitlines() if l.startswith("RELAY")}
    L = [f"{tag}: J_c = {Jc:.6g}; penalty = J - J_c; busy = backhaul busy fraction"]
    for wb, s1, env in cfgs:
        J2, b2 = s2[(wb, round(s1, 3), env)]
        L.append(f"cfg Wb={wb:g} snr1km={s1:g} dB {env}: SIM2 penalty {J2 - Jc:.6g} busy {b2:.4f}")
        for dt in (2.0, 1.0, 0.5, 0.25, 0.1, 0.05):
            st = {}; J1 = dv.age_J(dv.relay(tr, recs, wb, s1, env, home=tuple(p.home), dt=dt, stats=st), F.M, w, Tb, T)
            L.append(f"   sim1 dt={dt:<5g} penalty {J1 - Jc:.6g} (x{(J1 - Jc) / (J2 - Jc):.3f} of SIM2) busy {st['busy_frac']:.4f}  J diff {100 * (J1 / J2 - 1):+.3f}%")
    txt = "\n".join(L); print(txt)
    open(os.path.join(HERE, f"dt_probe_{tag}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()

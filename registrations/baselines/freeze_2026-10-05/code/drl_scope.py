"""drl_scope.py -- the registered DRL-UCS(AoI_th) runs (see BASELINE_FREEZE_2026-10-05.md, section 4).

For each deployment, in registered order (seed-major: s1 paper, s1 ring, s2 paper, ...):
  train 1e7 steps at every K in the frozen window, evaluate the final checkpoint once in the TRUE deployment
  (deterministic world + greedy evaluation actor => one episode is exact), append to drl_results.csv;
  then the extension rule: while DRL's argmin is the window's largest K or J(K_last) < J(K_last-1), add K_last+1
  (cap +4 beyond the frozen window). Smallest K is fixed (>= 1).
Resumable: a (deployment, K) already in drl_results.csv is skipped. Stops starting new deployments after
--cutoff (YYYY-MM-DD HH:MM, local time); an unfinished deployment is excluded from the analysis.

usage (inside the venv, from anywhere):
  python drl_scope.py --cfgdir ~/drl_scope_cfg --logdir ~/drl_logs --results ~/drl_results.csv --cutoff "2026-10-16 08:00" [--dry]
"""
import argparse, csv, datetime as dt, glob, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DRLS = os.path.expanduser("~/DRL-UCS-AoI-Threshold/DRL_UCS_AoI/adept/scripts")
# frozen windows: comparator own optima (cluster patrol, C4, SA) and the rule's ell, -2 / +2 (held-out data)
SCOPE = [  # (layout, M, Emax, seed, Kmin, Kmax)
    ("paper", 50, 1.5e6, 1, 2, 7), ("ring", 50, 1.5e6, 1, 1, 5),
    ("paper", 50, 1.5e6, 2, 1, 6), ("ring", 50, 1.5e6, 2, 1, 6),
    ("paper", 50, 1.5e6, 3, 2, 7), ("ring", 50, 1.5e6, 3, 1, 5),
]
FIELDS = ["layout", "M", "Emax", "seed", "K", "J", "J_age", "J_event", "n_never", "mean_n", "eval_world",
          "train_hours", "logdir"]
NUM = re.compile(r"^\s*([a-z_0-9]+)\s*:\s*([-0-9.eE+naninf]+)\s*$")


def done_rows(path):
    if not os.path.exists(path): return {}
    with open(path) as f:
        return {(r["layout"], int(r["M"]), float(r["Emax"]), int(r["seed"]), int(r["K"])): r for r in csv.DictReader(f)}


def make_cfg(a, lay, M, E, s, K):
    out = os.path.join(a.cfgdir, f"{lay}_M{M}_E{E:.1e}_s{s}_K{K}.json")
    cmd = [sys.executable, os.path.join(HERE, "make_drl_configs.py"), "--out", a.cfgdir, "--layout", lay, "--M", str(M),
           "--Emax", str(E), "--seeds", str(s), "--K", str(K), "--nb-step", "1e7", "--workers", str(a.workers),
           "--envs", "8", "--logdir", a.logdir, "--set", f"worker_gpu_alloc={a.worker_gpu}", "learner_gpu_alloc=0.5"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out, json.load(open(out))["tag"]


def run_one(a, lay, M, E, s, K):
    cfg, tag = make_cfg(a, lay, M, E, s, K)
    env = dict(os.environ, CC="/usr/bin/gcc", CXX="/usr/bin/g++", RAY_DEDUP_LOGS="0", PYTHONFAULTHANDLER="1")
    subprocess.run(["ray", "stop", "--force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    with open(os.path.join(a.logdir, f"{tag}.train.log"), "w") as lf:
        r = subprocess.run([sys.executable, "-u", "actorlearner.py", "--config", cfg], cwd=DRLS, env=env, stdout=lf, stderr=subprocess.STDOUT)
    hours = (time.time() - t0) / 3600
    runs = sorted(glob.glob(os.path.join(a.logdir, "EnvDyn-v0", tag + "_*")), key=os.path.getmtime)
    if r.returncode != 0 or not runs:
        raise RuntimeError(f"training failed for {tag}: see {tag}.train.log")
    rd = runs[-1]
    ck = max(int(os.path.basename(p)) for p in glob.glob(os.path.join(rd, "[0-9]*")))
    if ck < 9_900_000:
        raise RuntimeError(f"{tag}: last checkpoint {ck} < 1e7 -- training did not finish")
    ev = subprocess.run([sys.executable, "-u", "evaluate.py", "--logdir", rd, "--epoch", str(ck), "--nb-episode", "1",
                         "--gpu-id", "0", "--custom-network", "RealNetwork"], cwd=DRLS, env=env, capture_output=True, text=True)
    open(os.path.join(rd, "eval.txt"), "w").write(ev.stdout + ev.stderr)
    vals = {}
    for line in (ev.stdout + ev.stderr).splitlines():
        m = NUM.match(line.replace("\x1b", ""))
        if m: vals[m.group(1)] = float(m.group(2))
    if vals.get("z_eval_world") != 1.0:
        raise RuntimeError(f"{tag}: evaluation did not run in the true world (z_eval_world={vals.get('z_eval_world')})")
    return dict(layout=lay, M=M, Emax=E, seed=s, K=K, J=vals["e_weighted_aoi"], J_age=vals["d_aoi"],
                J_event=vals.get("j_event", float("nan")), n_never=vals.get("n_never", float("nan")),
                mean_n=vals.get("mean_n", float("nan")), eval_world=1, train_hours=round(hours, 2), logdir=rd)


def append(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgdir", default=os.path.expanduser("~/drl_scope_cfg"))
    ap.add_argument("--logdir", default=os.path.expanduser("~/drl_logs"))
    ap.add_argument("--results", default=os.path.expanduser("~/drl_results.csv"))
    ap.add_argument("--cutoff", required=True, help='no new deployment starts after this, e.g. "2026-10-16 08:00"')
    ap.add_argument("--workers", type=int, default=11); ap.add_argument("--worker-gpu", type=float, default=0.04)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.cfgdir, exist_ok=True); os.makedirs(a.logdir, exist_ok=True)
    cutoff = dt.datetime.strptime(a.cutoff, "%Y-%m-%d %H:%M")
    for lay, M, E, s, k0, k1 in SCOPE:
        have = done_rows(a.results)
        dep = (lay, M, E, s)
        if dt.datetime.now() > cutoff and not any(k[:4] == dep for k in have):
            print(f"cutoff passed: {dep} not started (excluded)"); continue
        K, kmax_cap = k0, k1 + 4
        todo = list(range(k0, k1 + 1))
        while todo:
            K = todo.pop(0)
            if (lay, M, E, s, K) in done_rows(a.results): continue
            print(f"[{dt.datetime.now():%m-%d %H:%M}] train+eval {dep} K={K}", flush=True)
            if a.dry: continue
            row = run_one(a, lay, M, E, s, K); append(a.results, row)
            print(f"   J={row['J']:.4e}  n_never={row['n_never']}  {row['train_hours']} h", flush=True)
            if not todo:   # window finished: extension rule on this deployment
                rows = sorted((r for k, r in done_rows(a.results).items() if k[:4] == dep), key=lambda r: int(r["K"]))
                Ks = [int(r["K"]) for r in rows]; Js = [float(r["J"]) for r in rows]
                last = Ks[-1]
                if (Js.index(min(Js)) == len(Js) - 1 or (len(Js) > 1 and Js[-1] < Js[-2])) and last < kmax_cap:
                    print(f"   extension: argmin/descending at K={last} -> add K={last + 1}")
                    todo.append(last + 1)

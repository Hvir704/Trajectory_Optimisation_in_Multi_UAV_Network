"""Before resuming a test-21 run after an environment restart: drop a truncated last line and the rows of any job whose
rows are incomplete (the resumable runner treats a job as done once its collection row exists), so that those jobs
are run again. Prints what it dropped. Used only on runs files of the test being run.
  python twc/repair_runs.py a 254"""
import collections, csv, io, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import heldout19_channels as t19, heldout21_seeds as h21
part, seed = sys.argv[1], int(sys.argv[2]); path = h21.runs_path(part, seed)
if not os.path.exists(path): print("no file"); sys.exit()
raw = open(path).read(); lines = raw.split("\n"); hdr = lines[0]; nf = len(hdr.split(","))
body = [l for l in lines[1:] if l]
trunc = 0
if not raw.endswith("\n") and body: body = body[:-1]; trunc = 1
body = [l for l in body if len(l.split(",")) == nf]
g = t19.access_groups(h21.P_of(part, seed)); exp = {(round(Wa, 1), ga): len(v) + 1 for (Wa, ga), v in g.items()}
rows = list(csv.DictReader(io.StringIO("\n".join([hdr] + body))))
key = lambda r: (r["world"], r["planner"], r["K"], round(float(r["Wa"]), 1), float(r["ga"]))
cnt = collections.Counter(key(r) for r in rows)
bad = {k for k, c in cnt.items() if c != exp[(k[3], k[4])]}
keep = [l for l, r in zip(body, rows) if key(r) not in bad]
open(path, "w").write("\n".join([hdr] + keep) + "\n")
print(f"{os.path.basename(path)}: truncated line dropped {trunc}; incomplete jobs dropped {len(bad)} "
      f"({sum(cnt[k] for k in bad)} rows); {len(cnt) - len(bad)} complete jobs kept")

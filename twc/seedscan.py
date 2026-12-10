"""Seed scan for a new held-out test: every CSV blob reachable from any ref (all branches, remote and local, and tags)
is read, and the values of any column named 'seed' are collected. Prints which candidate seeds appear anywhere.
Usage: python twc/seedscan.py 236-245"""
import csv, io, subprocess, sys
lo, hi = (int(x) for x in sys.argv[1].split("-")); cand = set(range(lo, hi + 1))
refs = subprocess.run(["git", "for-each-ref", "--format=%(objectname)", "refs/"], capture_output=True, text=True).stdout.split()
blobs = set()
for r in set(refs):
    for line in subprocess.run(["git", "ls-tree", "-r", r], capture_output=True, text=True).stdout.splitlines():
        meta, path = line.split("\t", 1)
        if path.lower().endswith(".csv"): blobs.add((meta.split()[2], path))
hits = {}; used = set(); nread = 0
for sha, path in sorted(blobs):
    data = subprocess.run(["git", "cat-file", "-p", sha], capture_output=True).stdout.decode("utf-8", "replace")
    rd = csv.reader(io.StringIO(data)); hdr = next(rd, None)
    if not hdr: continue
    cols = [i for i, h in enumerate(hdr) if h.strip().lower() in ("seed", "seeds")]
    if not cols: continue
    nread += 1
    for row in rd:
        for i in cols:
            if i < len(row):
                try: v = int(float(row[i]))
                except ValueError: continue
                used.add(v)
                if v in cand: hits.setdefault(v, set()).add(path)
print(f"{len(set(refs))} refs, {len(blobs)} CSV blobs, {nread} with a seed column; seeds used: {min(used)}-{max(used)}, "
      f"{len(used)} distinct; largest five {sorted(used)[-5:]}")
for s in sorted(cand): print(s, "USED in " + ", ".join(sorted(hits[s])) if s in hits else "free")

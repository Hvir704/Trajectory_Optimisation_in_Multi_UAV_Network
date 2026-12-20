"""Check round TWC, task 3: protocol integrity of registered tests 16-21, from git history and the release asset.
  python twc/checks_twc/ck_protocol.py /path/to/results_v2.zip > twc/checks_twc/ck_protocol.txt
(a) registration commit is an ancestor of every commit that adds a runs CSV, and earlier in time;
(b) every manifest hash matches the file at the registration commit, at the commit that added the score files, and at
    the checked-out HEAD;
(c) the test's seeds appear in no CSV blob (column 'seed' or 'seeds') of any commit on any ref that is not a
    descendant of the registration commit, nor in results_v2.zip;
(d) runs completeness of tests 20-21: no duplicate job, every collection job has its seven worlds and every backhaul row;
(e) wall-clock feasibility: sum of per-job seconds / 2 cores against the time between registration and the runs commit."""
import csv, hashlib, io, os, re, subprocess, sys, zipfile
from collections import defaultdict
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = {16: dict(reg="a994adb", seeds=list(range(236, 246)), manifest=("md", "twc/HELDOUT16_BASELINES.md"),
                  runs=["twc/heldout16a_runs.csv", "twc/heldout16b_runs.csv"], score=["twc/heldout16a_score.txt", "twc/heldout16b_score.txt"]),
         17: dict(reg="6158360", seeds=[246, 247], manifest=("txt", "twc/HELDOUT17_MANIFEST.txt"),
                  runs=["twc/heldout17a_runs_sim1.csv", "twc/heldout17a_runs_sim2.csv", "twc/heldout17b_runs_sim1.csv", "twc/heldout17b_runs_sim2.csv"],
                  score=["twc/heldout17a_score.txt", "twc/heldout17b_score.txt"]),
         18: dict(reg="d9b4f21", seeds=[248, 249], manifest=("txt", "twc/HELDOUT18_MANIFEST.txt"),
                  runs=["twc/heldout18a_runs.csv", "twc/heldout18b_runs.csv"], score=["twc/heldout18a_score.txt", "twc/heldout18b_score.txt"]),
         19: dict(reg="eebd558", seeds=[250, 251], manifest=("txt", "twc/HELDOUT19_MANIFEST.txt"),
                  runs=["twc/heldout19a_runs.csv", "twc/heldout19b_runs.csv"], score=["twc/heldout19a_score.txt", "twc/heldout19b_score.txt"]),
         20: dict(reg="626fe6e", seeds=[252, 253], manifest=("txt", "twc/HELDOUT20_MANIFEST.txt"),
                  runs=["twc/heldout20a_runs.csv", "twc/heldout20b_runs.csv"], score=["twc/heldout20a_score.txt", "twc/heldout20b_score.txt"]),
         21: dict(reg="b3d7cfe", seeds=list(range(254, 260)), manifest=("txt", "twc/HELDOUT21_MANIFEST.txt"),
                  runs=[f"twc/heldout21a_s{s}_runs.csv" for s in (254, 255, 256)] + [f"twc/heldout21b_s{s}_runs.csv" for s in (257, 258, 259)],
                  score=["twc/heldout21a_score.txt", "twc/heldout21b_score.txt"])}


def git(*a, binary=False):
    r = subprocess.run(["git", "-C", REPO] + list(a), capture_output=True)
    return r.stdout if binary else r.stdout.decode(errors="replace").strip()


def manifest(kind, path, rev):
    txt = git("show", f"{rev}:{path}")
    if kind == "md":
        return [(m.group(2), m.group(1)) for m in re.finditer(r"^\| (\S+) \| ([0-9a-f]{64}) \|$", txt, re.M)]
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^([0-9a-f]{64})\s+(\S+)$", txt, re.M)]


def sha(rev, path):
    b = git("show", f"{rev}:{path}", binary=True)
    return hashlib.sha256(b).hexdigest() if b else None


def first_add(path):
    out = git("log", "--all", "--diff-filter=A", "--format=%H %ct", "--", path).splitlines()
    return out[-1].split() if out else (None, None)


def main(zpath):
    git("fetch", "--all", "-q")
    print("(a)-(b) order, ancestry, manifests")
    for t, d in TESTS.items():
        reg = git("rev-parse", d["reg"]); rt = int(git("show", "-s", "--format=%ct", reg))
        lines = []
        for f in d["runs"]:
            c, ct = first_add(f)
            anc = subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", reg, c]).returncode == 0
            lines.append(f"{os.path.basename(f)} +{(int(ct) - rt) / 60:.0f} min, reg ancestor {anc}")
        sc = [first_add(f)[0] for f in d["score"]]
        man = manifest(*d["manifest"], reg)
        bad_reg = [p for h, p in man if sha(reg, p) != h]
        bad_sc = sorted({p for c in sc for h, p in man if c and sha(c, p) != h and not p.endswith(".md")})
        bad_head = [p for h, p in man if sha("HEAD", p) != h]
        print(f" test {t}: reg {d['reg']}; " + "; ".join(lines))
        print(f"   manifest {len(man)} files: mismatched at registration {bad_reg or 'none'}; code changed at the score "
              f"commit(s) {bad_sc or 'none'}; changed at HEAD {bad_head or 'none'}")
    print("\n(c) seed novelty")
    blobs = defaultdict(set)
    for line in git("rev-list", "--all", "--objects").splitlines():
        parts = line.split(" ", 1)
        if len(parts) == 2 and parts[1].endswith(".csv"): blobs[parts[0]].add(parts[1])
    seedsets = {}
    for b in blobs:
        data = git("cat-file", "-p", b, binary=True)
        try:
            df = pd.read_csv(io.BytesIO(data), low_memory=False)
        except Exception:
            continue
        cols = [c for c in df.columns if c.strip().lower() in ("seed", "seeds")]
        s = set()
        for c in cols:
            for v in df[c].dropna().astype(str):
                for x in re.findall(r"\d+", v): s.add(int(x))
        seedsets[b] = s
    commits_of = defaultdict(list)
    for line in git("log", "--all", "--format=%H", "--raw", "--no-abbrev", "--", "*.csv").splitlines():
        if re.match(r"^[0-9a-f]{40}$", line): cur = line
        elif line.startswith(":"):
            f = line.split()
            commits_of[f[3]].append(cur)
    zs = set()
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            if not n.endswith(".csv"): continue
            df = pd.read_csv(z.open(n), low_memory=False)
            for c in df.columns:
                if c.strip().lower() in ("seed", "seeds"):
                    for v in df[c].dropna().astype(str): zs.update(int(x) for x in re.findall(r"\d+", v))
    for t, d in TESTS.items():
        reg = git("rev-parse", d["reg"]); hits = []
        for b, s in seedsets.items():
            common = s & set(d["seeds"])
            if not common: continue
            for c in commits_of.get(b, []):
                if subprocess.run(["git", "-C", REPO, "merge-base", "--is-ancestor", reg, c]).returncode != 0:
                    hits.append((sorted(common), sorted(blobs[b])[0], c[:7]))
        print(f" test {t} seeds {d['seeds'][0]}-{d['seeds'][-1]}: blobs on commits not descending from registration "
              f"containing them: {len(hits)} {hits[:3]}; in results_v2.zip: {sorted(zs & set(d['seeds'])) or 'none'}")
    print("\n(d)-(e) runs completeness and wall-clock feasibility (tests 20-21)")
    for t in (20, 21):
        d = TESTS[t]; reg = git("rev-parse", d["reg"]); rt = int(git("show", "-s", "--format=%ct", reg))
        for f in d["runs"]:
            df = pd.read_csv(os.path.join(REPO, f))
            jk = ["world", "planner", "layout", "M", "Emax", "K", "seed", "Wa", "ga"]
            col = df[df["mode"] == "collect"]; dup = col.duplicated(jk).sum()
            rel = df[df["mode"] == "relay"]; dupr = rel.duplicated(jk + ["Wb", "snr1km_db", "env"]).sum()
            per = rel.groupby(jk).size(); worlds = col.groupby([c for c in jk if c != "world"]).world.nunique()
            secs = col.secs.sum(); c, ct = first_add(f)
            prev = [first_add(g)[1] for g in d["runs"] if g != f and first_add(g)[1] and int(first_add(g)[1]) < int(ct)]
            start = max([rt] + [int(x) for x in prev])
            print(f" {os.path.basename(f)}: {len(col)} collection jobs (dup {dup}), relay rows {len(rel)} (dup {dupr}), "
                  f"relay rows per job {per.min()}-{per.max()}, worlds per job {worlds.min()}-{worlds.max()}; sum secs / 2 = "
                  f"{secs/2/60:.0f} min vs {(int(ct)-start)/60:.0f} min since the previous commit of this test")


if __name__ == "__main__":
    main(sys.argv[1])

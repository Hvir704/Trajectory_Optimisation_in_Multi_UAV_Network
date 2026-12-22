"""Second measured layout for test 23: the 207 METR-LA loop detectors (Los Angeles County highways; coordinates from
graph_sensor_locations.csv of github.com/liyaguang/DCRNN, kept unchanged in twc/layouts_src/).
Merging rule, fixed before any simulation on this layout: a highway has detectors for both directions a few tens of metres apart, which
one hover serves; going down the file, a detector is kept if it is at least 150 m from every detector kept before it. Then
make_real_layout.py (unchanged from the TVT branch) projects the kept points and sets the field side and the depot, as for Chicago.
  python twc/make_la_layout.py"""
import csv, math, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); D = 150.0


def main():
    P = [(r["latitude"], r["longitude"]) for r in csv.DictReader(open(os.path.join(HERE, "layouts_src", "metr_la_graph_sensor_locations.csv")))]
    la0 = math.radians(sum(float(a) for a, _ in P) / len(P)); R = 6371008.8; keep = []
    xy = lambda q: (R * math.cos(la0) * math.radians(float(q[1])), R * math.radians(float(q[0])))
    for q in P:
        if all(math.dist(xy(q), xy(k)) >= D for k in keep): keep.append(q)
    out = os.path.join(HERE, "layouts_src", "metr_la_merged150.csv")
    with open(out, "w", newline="\n") as f: f.write("latitude,longitude\n"); f.writelines(f"{a},{b}\n" for a, b in keep)
    print(f"{len(P)} detectors, {len(keep)} kept at {D:.0f} m"); subprocess.run([sys.executable, os.path.join(ROOT, "make_real_layout.py"), "metr_la", out], check=True)


if __name__ == "__main__": main()

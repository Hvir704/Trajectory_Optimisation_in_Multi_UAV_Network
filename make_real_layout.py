"""make_real_layout.py -- turn a list of real sensor-node coordinates into a simulator layout.

usage:  python make_real_layout.py NAME INPUT.csv [--status-keep Live]
        writes layouts/NAME.csv (x_m,y_m) and layouts/NAME.json (L, M, depot, source, selection) and prints a summary.

Selection rule (fixed before any simulation): rows with a valid latitude and longitude; if the file has a status
column, only rows whose status equals --status-keep (case-insensitive); exact duplicate coordinates kept once.
Projection: local equirectangular about the centroid (x = R cos(lat0) dlon, y = R dlat, R = 6 371 008.8 m; error
below 0.1% over 50 km). The field is the smallest square that holds every node with a 5% margin on each side; the
depot sits at the square's centre, as in the synthetic layouts.
"""
import sys, csv, json, math, os, argparse

R_EARTH = 6371008.8


def col(header, *names):
    low = {h.strip().lower(): h for h in header}
    for n in names:
        if n in low: return low[n]
    return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("src")
    ap.add_argument("--status-keep", default="Live"); a = ap.parse_args()
    rows = list(csv.DictReader(open(a.src, encoding="utf-8-sig")))
    if not rows: sys.exit("empty input")
    h = list(rows[0]); cla, clo, cst = col(h, "latitude", "lat"), col(h, "longitude", "lon", "lng"), col(h, "status")
    if not cla or not clo: sys.exit(f"no latitude/longitude columns in {h}")
    pts, seen, dropped = [], set(), {"no coordinates": 0, "status": 0, "duplicate": 0}
    for r in rows:
        try: la, lo = float(r[cla]), float(r[clo])
        except (TypeError, ValueError): dropped["no coordinates"] += 1; continue
        if not (-90 <= la <= 90 and -180 <= lo <= 180) or (la == 0 and lo == 0): dropped["no coordinates"] += 1; continue
        if cst and r[cst].strip().lower() != a.status_keep.lower(): dropped["status"] += 1; continue
        k = (round(la, 7), round(lo, 7))
        if k in seen: dropped["duplicate"] += 1; continue
        seen.add(k); pts.append(k)
    if len(pts) < 10: sys.exit(f"only {len(pts)} nodes left after selection {dropped}")
    la0 = sum(p[0] for p in pts) / len(pts); lo0 = sum(p[1] for p in pts) / len(pts)
    xy = [(R_EARTH * math.cos(math.radians(la0)) * math.radians(lo - lo0), R_EARTH * math.radians(la - la0)) for la, lo in pts]
    xs, ys = [p[0] for p in xy], [p[1] for p in xy]
    w, hgt = max(xs) - min(xs), max(ys) - min(ys); side = max(w, hgt); L = round(side * 1.10, 1)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    out = [(x - cx + L / 2, y - cy + L / 2) for x, y in xy]
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layouts"); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, a.name + ".csv"), "w", newline="\n") as f:
        f.write("x_m,y_m\n"); f.writelines(f"{x:.1f},{y:.1f}\n" for x, y in out)
    r = sorted(math.hypot(x - L / 2, y - L / 2) for x, y in out)
    meta = dict(name=a.name, L=L, M=len(out), depot="centre of the square", source=os.path.basename(a.src),
                selection=f"valid lat/lon; status == {a.status_keep!r} if a status column exists; duplicates once",
                centroid_lat=round(la0, 6), centroid_lon=round(lo0, 6), dropped=dropped)
    json.dump(meta, open(os.path.join(d, a.name + ".json"), "w", newline="\n"), indent=1)
    print(f"{a.name}: M = {len(out)} nodes (dropped {dropped}); extent {w/1e3:.1f} x {hgt/1e3:.1f} km; "
          f"field side L = {L/1e3:.2f} km; distance to depot: median {r[len(r)//2]/1e3:.2f} km, "
          f"max {r[-1]/1e3:.2f} km, second largest {r[-2]/1e3:.2f} km")


if __name__ == "__main__":
    main()

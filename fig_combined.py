"""fig_combined.py -- Figs. planners and five in one row of four panels (for the 15-page version of the paper).

Panels (a, b): fig_planners.py (SA, tour patrol, CP-SAT at M=40, 1.5 MJ; median over 12 seeds of J(K) divided by
SA's minimum on the same instance, interquartile band, markers at the mean per-instance optimum, dashed line at the
mean rule prediction). Panels (c, d): fig_five.py (SA, C4 and three published methods on the two held-out
deployments of selected.json, J(K) divided by SA's minimum, markers at each planner's own optimum, dashed line at l). Overlapping markers are drawn in decreasing size.
Same inputs and the same computations as the two scripts; only the layout differs.

usage: python fig_combined.py out.pdf --m40 m40_sa.csv m40_rr.csv m40_cp_final.csv
           --sa sa_rerun.csv --eval eval_all_v2.csv --extra gzz_eval.csv asghar_eval.csv --selected selected.json
"""
import csv, json, math, argparse
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from kref import kref

ap = argparse.ArgumentParser(); ap.add_argument("out")
ap.add_argument("--m40", nargs=3, required=True); ap.add_argument("--sa", required=True)
ap.add_argument("--eval", required=True); ap.add_argument("--extra", nargs="*", default=[])
ap.add_argument("--selected", default="selected.json")
a = ap.parse_args()

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.15))

# ---- (a, b): fig_planners.py
def load(path):
    d = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[(r["layout"], int(r["seed"]))][int(r["K"])] = r
    return d
sa, rr, cp = (load(p) for p in a.m40)
PL = [("SA (ours)", sa, "#1f4e79", "o"), ("tour patrol (age-blind)", rr, "#c55a11", "s"),
      ("CP-SAT (per-decision optimal)", cp, "#548235", "^")]
for ax, lay, title in zip(axes[:2], ("paper", "ring"), ("(a) $M=40$, clustered", "(b) $M=40$, ring")):
    seeds = sorted(s for (l, s) in sa if l == lay)
    Ks = sorted(set.intersection(*[set(d[(lay, s)]) for _, d, _, _ in PL for s in seeds]))
    rule_vals = []
    for s in seeds:
        b_ = sa[(lay, s)]; r0 = b_[kref(b_)]
        kr = math.floor(float(r0["K_reach_i"])); kc = float(r0["K_commute_i"]); law = min(kr, kc)
        rule_vals.append(law if law == kr else round(law))
    out = {}
    for n_, (name, d, col, mk) in enumerate(PL):
        norm = np.array([[float(d[(lay, s)][K]["J"]) / min(float(sa[(lay, s)][k]["J"]) for k in Ks) for K in Ks] for s in seeds])
        med = np.median(norm, axis=0); q1, q3 = np.quantile(norm, [.25, .75], axis=0)
        ax.plot(Ks, med, color=col, lw=1.1, label=name)
        ax.fill_between(Ks, q1, q3, color=col, alpha=0.15, lw=0)
        am = np.mean([Ks[int(np.argmin(row))] for row in norm]); out[name] = round(float(am), 2)
        ax.plot([am], [np.interp(am, Ks, med)], marker=mk, color=col, ms=7 - 1.5 * n_, mec="white", mew=0.6, zorder=5 + n_)
    ax.axvline(np.mean(rule_vals), color="k", ls="--", lw=1.0, zorder=3, label="rule (mean prediction)")
    print(f"M=40 {lay}: mean rule {np.mean(rule_vals):.2f}; mean optima {out}")
    ax.set_yscale("log"); ax.set_xlabel("fleet size $K$"); ax.set_title(title, fontsize=7)
    ax.set_xticks(Ks)
    top = {"paper": 6.0, "ring": 4.0}[lay]
    ax.set_ylim(0.85, top)
    ticks = [t for t in (1, 1.25, 1.5, 2, 3, 4, 6) if t <= top]
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
axes[0].set_ylabel(r"$J(K)\,/\,\min_K J_{\mathrm{SA}}$")
h1, l1 = axes[1].get_legend_handles_labels()

# ---- (c, d): fig_five.py
def _ref_better(cur, k, r):
    kr = int(float(r["K_ref"])) if r.get("K_ref") not in (None, "") else None
    if cur is None: return True
    if kr is not None: return k == kr or (cur[0] != kr and k < cur[0])
    return k < cur[0]
sel = json.load(open(a.selected))
NAMES = [("sa", "SA (ours)", "#1f4e79", "o"), ("cyc", "C4 (ours)", "#7030a0", "D"),
         ("cluster_patrol", "cluster patrol (Rahimi & S.)", "#c55a11", "s"),
         ("gzz_rev", "Gao et al.", "#548235", "^"), ("asghar_rev", "Asghar et al.", "#808080", "v")]
data = defaultdict(lambda: defaultdict(dict)); rule = {}
def take(path, rename=None):
    for r in csv.DictReader(open(path)):
        if int(float(r["M"])) != 100 or float(r["Emax"]) != 1.5e6 or float(r.get("Th", 43200)) != 43200: continue
        lay, s = r["layout"], int(float(r["seed"]))
        if lay not in sel or s != sel[lay]: continue
        pl = rename or r.get("planner", "sa")
        data[lay][pl][int(float(r["K"]))] = float(r["J"])
        if pl == "sa" and "K_reach_i" in r:
            k = int(float(r["K"]))
            if _ref_better(rule.get(lay), k, r): rule[lay] = (k, r)
take(a.sa, "sa"); take(a.eval)
for f in a.extra: take(f)
for ax, lay, title in zip(axes[2:], ("paper", "ring"),
                          ("(c) held out, clustered (seed %d)" % sel["paper"], "(d) held out, ring (seed %d)" % sel["ring"])):
    sa_min = min(data[lay]["sa"].values())
    for n_, (key, lab, col, mk) in enumerate(NAMES):
        if key not in data[lay]: continue
        Ks = sorted(data[lay][key]); y = [data[lay][key][K] / sa_min for K in Ks]
        ax.plot(Ks, y, color=col, lw=1.0, label=lab)
        kb = min(data[lay][key], key=data[lay][key].get)
        ax.plot([kb], [data[lay][key][kb] / sa_min], marker=mk, color=col, ms=7.5 - n_, mec="white", mew=0.6, zorder=5 + n_)
    r0 = rule[lay][1]; kr = math.floor(float(r0["K_reach_i"])); kc = float(r0["K_commute_i"])
    law = min(kr, kc); l = int(law) if law == kr else int(round(law))
    ax.axvline(l, color="k", ls="--", lw=1.0, zorder=3, label=r"rule's $\ell$")
    ax.set_yscale("log"); ax.set_title(title, fontsize=7); ax.set_xlabel("fleet size $K$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both", lw=0.3, alpha=0.4)
    allK = [K for v in data[lay].values() for K in v]; ax.set_xlim(min(allK) - 0.5, max(allK) + 0.5)
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 50]
    lo, hi = ax.get_ylim(); ax.set_yticks([t for t in ticks if lo <= t <= hi]); ax.set_yticklabels([f"{t:g}" for t in ticks if lo <= t <= hi]); ax.minorticks_off()
    print(f"held-out {lay}: rule l = {l}; own optima:", {k: min(v, key=v.get) for k, v in data[lay].items()})
h2, l2 = axes[3].get_legend_handles_labels()

fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.26, 0.0), ncol=2, fontsize=6.2, frameon=False)
fig.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.76, 0.0), ncol=3, fontsize=6.2, frameon=False,
           columnspacing=0.8, handlelength=1.6)
fig.savefig(a.out, bbox_inches="tight"); fig.savefig(a.out.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
print("saved", a.out)

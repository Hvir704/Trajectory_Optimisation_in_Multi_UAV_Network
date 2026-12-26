"""All figures of the stations paper from committed data files: fig_design, fig_stagger, fig_runs, fig_band (PDF, into figs/). Styling helpers are optional; without them plain matplotlib is used.   python twc/paper/stations/make_figs_stations.py"""
import csv, json, os, sys, numpy as np, matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(globals().get("__file__", "/home/claude/trajectory_optimisation_in_multi_uav_network/twc/paper/stations/x"))); T = os.path.dirname(os.path.dirname(HERE)); sys.path[:0] = [os.path.join(T, "dyn"), T, os.path.dirname(T)]; F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
if "apply_figure_style" not in globals():
    def apply_figure_style(**k): plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "pdf.fonttype": 42, "savefig.bbox": "tight"})
    def check_figure(*a, **k): pass
import network as nw, heldout29_final as h
apply_figure_style(sizes=(9, 8, 7)); ST = ("#1F5A91", "#C4501B", "#5B8C3E"); MK = ("o", "^", "s"); OUR, BOC, GR = "#C4501B", "#1F5A91", "0.45"
S = h.load(os.path.join(T, "heldout29_runs.csv")); ks = sorted(S); val = lambda s, m, q: np.array([min(S[k][s, x][0] for x in {"O": h.OLD, "N": h.NEW}.get(m, (m,))) for k in q]); se = lambda x: x.std(ddof=1) / len(x) ** .5
def save(fig, name, w): p = os.path.join(F, name + ".pdf"); fig.savefig(p); check_figure(fig, p, final_width_in=w, min_pt=7); plt.close(fig)

def design():
    k = ("a", "paper", "200", "3000000.0", "304", "3", "200000.0", "100000000.0", "100000000.0"); D = {}
    for r in csv.DictReader(open(os.path.join(T, "heldout29_runs.csv"))):
        if tuple(r[c] for c in h.COL[:9]) == k and r["sim"] == "network": D[r["method"] + " " + r["runs"]] = (json.loads(r["design"]), float(r["J"]))
    n = nw.Net("paper", 200, 3e6, 304, 3, 2e5, 1e8, 1e8); al = min(h.OLD, key=lambda m: D[m][1]); print("fig_design: aligned", al, "ours 40 against it %.1f" % (100 * np.log(D["ours 40"][1] / D[al][1])))
    fig = plt.figure(figsize=(7.2, 2.3), layout="constrained"); gs = fig.add_gridspec(2, 2, width_ratios=(1, 2.1)); a = fig.add_subplot(gs[:, 0]); o = n.X.min(0)
    for g in range(3): q = n.a == g; a.scatter(*(n.X[q] - o).T / 1e3, s=9, marker=MK[g], facecolor="none", edgecolor=ST[g], lw=.7); c = (n.c[g] - o) / 1e3; a.scatter(*c, s=(110, 230, 110)[g], marker=MK[g], color=ST[g], edgecolor="k", lw=.8, zorder=3); a.text(c[0], c[1] - (.15 if g == 1 else 0), str(g + 1), color="w", ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
    a.set_aspect("equal"); a.set_xlabel("km"); a.set_ylabel("km"); a.margins(.05); a.set_xticks([0, 5, 10]); a.set_yticks([0, 5, 10]); a.set_title("Sensors and stations"); FC = {0: "white", 1: "#D9D9D9", 2: "#7A3E9D"}; R = lambda c, xy=(0, 0): plt.Rectangle(xy, 1, 1, fc=FC[c], ec="0.35", lw=.6, hatch="///" if c == 0 else None)
    for i, (m, t) in enumerate(((al, "Best aligned map"), ("ours 40", "Designed map, 40 runs"))):
        b = fig.add_subplot(gs[i, 1]); (U, u, K), J = D[m]; od = range(12) if m != "ours 40" else sorted(range(12), key=lambda s: tuple(-(U[g][s] == 2) for g in range(3)))
        for g in range(3): [b.add_patch(R(U[g][s], (x, 2 - g))) for x, s in enumerate(od)]; b.text(-.25, 2.5 - g, f"Station {g+1}", ha="right", va="center", fontsize=8); b.text(12.25, 2.5 - g, f"{u[g]*100:.0f}% energy, {K[g]} UAVs", ha="left", va="center", fontsize=8)
        b.set_xlim(-2.6, 17.2); b.set_ylim(0, 3); b.axis("off"); b.set_title(t, x=.13)
    fig.legend([R(c) for c in (1, 2, 0)], ["Uploads", "Backhaul", "Not used"], loc="outside lower right", ncols=3, handlelength=1.2); save(fig, "fig_design", 7.2)

def stagger():
    d = np.genfromtxt(os.path.join(T, "check_stag_replay_data.csv"), delimiter=",", names=True); d = d[~np.isnan(d["replay"])]; fig, ax = plt.subplots(1, 2, figsize=(3.38, 2.05), sharex=True, sharey=True, layout="constrained")
    for a, (c, t) in zip(ax, (("price", "Price (slope only)"), ("replay", "Queue replayed"))):
        a.plot([-52, 16], [-52, 16], color="0.55", lw=.8, zorder=0)
        for w, m, col, l in ((2e5, "o", OUR, "200 kHz"), (1e6, "^", BOC, "1 MHz")): q = d["W"] == w; a.scatter(d["simulated"][q], d[c][q], s=9, marker=m, facecolor="none", edgecolor=col, lw=.6, label=l)
        a.set_title(t); a.set_xlabel("Simulated change")
    ax[0].set_ylabel("Predicted change"); ax[0].set_xlim(-52, 16); ax[0].set_ylim(-52, 16); ax[0].set_xticks([-40, -20, 0]); ax[0].set_yticks([-40, -20, 0]); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, handletextpad=.2); print("fig_stagger: n", len(d)); save(fig, "fig_stagger", 3.5)

def runs():
    A, N = [k for k in ks if k[0] in "abc"], [k for k in ks if k[0] == "n"]; fig, ax = plt.subplots(1, 2, figsize=(3.38, 2.3), sharey=True, layout="constrained", gridspec_kw=dict(width_ratios=(1.5, 1)))
    for a, q, s, t, bo, bs in ((ax[0], A, "network", "Own simulator", (4, 10, 20, 40, 80, 160), (10, 20, 40, 80, 160)), (ax[1], N, "ns3_1", "Designed on ns-3", (4, 10, 20, 40), (10, 20, 40))):
        o = val(s, "O", q); z = val(s, "N", q) - o; a.axhline(z.mean(), color=GR, lw=1, ls="--", label="Tuned staggered"); print("fig_runs", s, len(q), "full reference %.1f se %.1f" % (z.mean(), se(z)))
        for nm, b, m, c, l, dx in (("ours", bo, "o", OUR, "Ours", .97), ("sg", bs, "s", BOC, "Bayesian opt.", 1.03)): x = [val(s, f"{nm} {i}", q) - o for i in b]; a.errorbar(np.array(b) * dx, [v.mean() for v in x], [se(v) for v in x], marker=m, ms=3.5, lw=1.1, color=c, label=l, capsize=1.5, elinewidth=.7); print("  ", nm, [(i, round(v.mean(), 1), round(se(v), 1)) for i, v in zip(b, x)])
        a.set_xscale("log"); a.set_xticks(b := [4, 10, 40, 160] if s == "network" else [4, 10, 40]); a.set_xticklabels(b); a.minorticks_off(); a.set_title(t); a.set_xlabel("Simulator runs"); a.set_xlim(3.2, 200 if s == "network" else 52)
    ax[0].set_ylabel("Change against aligned"); ax[0].set_ylim(-21, 1.5); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=1.4, columnspacing=.9, handletextpad=.4); save(fig, "fig_runs", 3.5)

def band():
    A = [k for k in ks if k[0] in "abc"]; W = ("100000.0", "200000.0", "500000.0", "1000000.0", "2000000.0"); fig, a = plt.subplots(figsize=(3.38, 2.2), layout="constrained"); a.axhline(0, color="0.6", lw=.8)
    for j, (m, l, mk, c) in enumerate((("N", "Tuned staggered", "D", GR), ("ours 40", "Ours, 40 runs", "o", OUR), ("ours 160", "Ours, 160 runs", "^", "#7A3E9D"))):
        for i, w in enumerate(W): q = [k for k in A if k[6] == w]; x = val("network", m, q) - val("network", "O", q); p = i + (j - 1) * .24; a.scatter(p + np.linspace(-.07, .07, len(x)), np.sort(x), s=5, marker=mk, facecolor="none", edgecolor=c, lw=.4, alpha=.6); a.plot([p - .1, p + .1], [x.mean()] * 2, color=c, lw=2.2, label=l if i == 0 else None, solid_capstyle="butt"); print("fig_band", w, m, len(q), round(x.mean(), 1), round(x.min(), 1))
    a.set_xticks(range(5)); a.set_xticklabels([f"{t}\n({sum(k[6] == w for k in A)})" for t, w in zip(("100 kHz", "200 kHz", "500 kHz", "1 MHz", "2 MHz"), W)]); a.set_xlabel("Bandwidth (number of settings)"); a.set_ylabel("Change against aligned"); a.margins(y=.05); fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3, handlelength=1, columnspacing=.9, handletextpad=.4); save(fig, "fig_band", 3.5)
design(); stagger(); runs(); band()

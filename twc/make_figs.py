"""Figures for the TWC paper, from committed CSVs only (run from the repo root: python twc/make_figs.py).
Writes twc/figs/F*.pdf (paper) and .png (review). Every plotted number comes from a file named in the docstring of
its function. Palette: categorical slots 1-3 (#257de0, #f47230, #00b894; validated all-pairs, light), neutral gray for
the TVT-style design, sequential blue ramp for heatmaps; identity is never colour alone (direct labels + legend)."""
import csv, math, os, re, sys
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
OUT = os.path.join(HERE, "figs"); os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C1, C2, C3, NEUT = "#257de0", "#f47230", "#00b894", "#666666"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
W1, W2 = 3.5, 7.16      # IEEE single / double column width (in)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight"); plt.close(fig)


def style(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)


def parse_score(path):
    """Per-config regrets from a test-7/8 score file's detail lines."""
    R = defaultdict(list)
    for line in open(path):
        m = re.search(r"^\('(\w+)'.*rule \([\d.]+, \d+\) ([+-][\d.]+)% \| fixed 0.5 ([+-][\d.]+)% \| fixed 0.7 ([+-][\d.]+)% \| "
                      r"TVT ([+-][\d.]+)% \| sep ([+-][\d.]+)%", line)
        if m: R[m.group(1)].append([float(x) for x in m.groups()[1:]])
    return {k: np.array(v) for k, v in R.items()}


def f1_surface():
    """Delivered age over (beta, K) for one test-7 instance (twc/heldout7_delivery_runs.csv): C4, paper M200, seed 181,
    g_a 1e8, W_t 200 kHz, g_b 1e8, free space. Colour = J_del / min J_del - 1."""
    import heldout7_delivery as h7
    sim, col = h7.load_runs()
    key = ("cyc", "paper", 200, 181, 1e8, 2e5, 1e8, "fs"); cu = sim[key]; c = col[key[:6]]
    B = h7.BETAS; Ks = sorted({k for _, k in cu}); best = min(cu.values())
    Z = np.array([[cu.get((b, k), np.nan) / best - 1 for b in B] for k in Ks]) * 100
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap=BLUES, vmin=0, vmax=min(np.nanmax(Z), 100))
    ax.set_xticks(range(len(B)), [str(b) for b in B]); ax.set_yticks(range(len(Ks)), [str(k) for k in Ks])
    ax.set_xlabel(r"access share of the band $\beta$"); ax.set_ylabel("fleet size $K$")
    q = min(cu, key=cu.get); kc = lambda b: min(sorted(k for bb, k in c if bb == b), key=lambda k: c[(b, k)])
    pts = {"optimum": q, "TVT-style": (0.9, kc(0.9))}
    off = {"optimum": (0, 22), "TVT-style": (-34, -24)}
    for lab, (b, k) in pts.items():
        x, y = B.index(b), Ks.index(k)
        ax.plot(x, y, marker="o" if lab == "optimum" else "s", ms=6, mfc="none", mec=INK, mew=1.2)
        ax.annotate(f"{lab} ({Z[y, x]:+.0f}%)", (x, y), xytext=off[lab], textcoords="offset points", ha="center",
                    va="center", fontsize=7, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02); cb.set_label("delivered age above optimum (%)"); cb.outline.set_visible(False)
    save(fig, "F1_surface")


def f2_beta_star():
    """Mean optimal split beta* per (g_a, g_b), test 7 (twc/heldout7_delivery_rule.csv, column beta_star), pooled over
    planners, cells, seeds and backhaul environments; one panel per total band W_t."""
    rows = list(csv.DictReader(open(os.path.join(HERE, "heldout7_delivery_rule.csv"))))
    GA, GB = [1e7, 1e8, 1e9], [1e7, 1e8, 1e9, 1e10]
    fig, axs = plt.subplots(1, 2, figsize=(W1, 1.9), sharey=True)
    for ax, Wt in zip(axs, [2e5, 1e6]):
        Z = np.array([[np.mean([float(r["beta_star"]) for r in rows if float(r["Wt"]) == Wt and float(r["ga"]) == ga
                                and float(r["gb"]) == gb]) for gb in GB] for ga in GA])
        im = ax.imshow(Z, origin="lower", cmap=BLUES, vmin=0.4, vmax=0.85, aspect="auto")
        for i in range(len(GA)):
            for j in range(len(GB)):
                ax.text(j, i, f"{Z[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if Z[i, j] > 0.62 else INK)
        ax.set_xticks(range(4), ["1e7", "1e8", "1e9", "1e10"]); ax.set_xlabel("backhaul budget $g_b$ (Hz)")
        ax.set_title(f"$W_t$ = {Wt / 1e3:.0f} kHz", fontsize=8)
    axs[0].set_yticks(range(3), ["1e7", "1e8", "1e9"]); axs[0].set_ylabel("sensor budget $g_a$ (Hz)")
    save(fig, "F2_beta_star")


def f3_regret_cdf():
    """Distribution of regret against the grid optimum (twc/heldout7_delivery_score.txt, heldout8_delivery_score.txt;
    both planners pooled): split rule v2, fixed 0.5, fixed 0.7, TVT-style beta = 0.9."""
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.62, 2.3), sharey=True)
    for ax, (name, f) in zip(axs, [("synthetic layouts (test 7)", "heldout7_delivery_score.txt"),
                                   ("Chicago layout (test 8)", "heldout8_delivery_score.txt")]):
        R = np.vstack(list(parse_score(os.path.join(HERE, f)).values()))
        for j, lab, col, ls in [(0, "split rule", C1, "-"), (1, "fixed 0.5", C2, "-"), (2, "fixed 0.7", C3, "-"), (3, "TVT-style", NEUT, "--")]:
            x = np.sort(R[:, j]); y = np.arange(1, len(x) + 1) / len(x)
            ax.step(x, y, where="post", color=col, lw=1.6, ls=ls, label=lab)
            ax.text(0.98, 0.04 + 0.075 * (3 - j), f"{lab}: mean {R[:, j].mean():.1f}%", transform=ax.transAxes,
                    ha="right", fontsize=6.5, color=INK, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
        ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 100)
        ax.set_xticks([0, 1, 3, 10, 30, 100], ["0", "1", "3", "10", "30", "100"])
        ax.set_xlabel("regret (%)"); ax.set_title(name, fontsize=8); style(ax)
    axs[0].set_ylabel("fraction of configurations")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    save(fig, "F3_regret_cdf")


def f4_delay_model():
    """RBM backhaul-delay model vs the simulated delivery penalty J_relay - J_collect, test 4 (twc/heldout4_delivery_runs.csv),
    C4, seed 115, every (W_t, g_b, beta, K) simulated; model = delay_rbm.relay_term_rbm at the simulated collection age.
    Points with a penalty below 1% of the largest are left out (as in the development check)."""
    import heldout4_delivery as h4, heldout3_delivery as h3
    from delay_rbm import relay_term_rbm
    from theory_v3 import field
    EM = {(l, M): e for l, M, e in h3.CELLS}; sim, col = h4.load_runs(); fc = {}; P = []; Q = []
    for key in [k for k in sorted(sim) if k[0] == "cyc" and k[3] == 115]:
        pl, lay, M, s, Wt, gb = key; c = col[key[:5]]
        if (lay, M, s) not in fc: fc[(lay, M, s)] = field(lay, M, EM[(lay, M)], 12600.0, s)
        p, F = fc[(lay, M, s)]
        for (b, K), Jd in sim[key].items():
            Jc = c[(b, K)]; P.append(Jd - Jc)
            Q.append(relay_term_rbm(p, F, K, h3.c1_of(Wt, b), 1.0, Jc, (1 - b) * Wt, gb, "fs"))
    P, Q = np.array(P), np.array(Q); m = P > 0.01 * P.max()
    r = np.corrcoef(np.log(Q[m]), np.log(P[m]))[0, 1]
    fig, ax = plt.subplots(figsize=(W1 * 0.8, 2.4)); style(ax)
    ax.scatter(P[m], Q[m], s=6, color=C1, alpha=0.5, edgecolor="none")
    lo, hi = min(P[m].min(), Q[m].min()) * 0.7, max(P[m].max(), Q[m].max()) * 1.3
    big = P > 0.1 * P.max(); rb = np.corrcoef(np.log(Q[big]), np.log(P[big]))[0, 1]
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.text(0.97, 0.04, f"all {m.sum()}: r = {r:.2f}, ratio {np.median(Q[m] / P[m]):.2f}\n"
            f"largest {big.sum()}: r = {rb:.2f}, ratio {np.median(Q[big] / P[big]):.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)
    ax.set_xlabel("simulated delivery penalty"); ax.set_ylabel("RBM model")
    save(fig, "F4_delay_model")


def f4_delay_model_sim2():
    """Fig. F4 with both implementations of the delivery layer: the same 748 test-4 collection runs (C4, seed 115),
    re-run with the trace on (twc/sim2/fig4_sim2.py); simulated penalty J_relay - J_collect from SIM2 (filled) and
    from simulator 1 with its 2 s step (open); model = delay_rbm.relay_term_rbm at the simulated collection age, as in
    f4_delay_model. Points with a SIM2 penalty below 1% of the largest are left out."""
    import heldout3_delivery as h3
    from delay_rbm import relay_term_rbm
    from theory_v3 import field
    path = os.path.join(HERE, "sim2", "fig4_sim2_runs.csv")
    EM = {(l, M): e for l, M, e in h3.CELLS}; rows = list(csv.DictReader(open(path, newline=""))); fc = {}
    col = {(r["sim"], r["layout"], r["M"], r["K"], r["C1"]): float(r["J_del"]) for r in rows if r["mode"] == "collect"}
    pen = {}
    for r in rows:
        if r["mode"] != "relay": continue
        k = (r["layout"], r["M"], r["K"], r["C1"], r["Wb"], r["snr1km_db"])
        pen.setdefault(k, {})[r["sim"]] = float(r["J_del"]) - col[(r["sim"], r["layout"], r["M"], r["K"], r["C1"])]
    P1, P2, Q = [], [], []
    for (lay, M, K, c1s, Wb, snr), d in sorted(pen.items()):
        if "sim1" not in d or "sim2" not in d: continue
        M, K, cap1, Wb, snr = int(M), int(K), float(c1s), float(Wb), float(snr)
        Wt = beta = None
        for w in h3.WTS:
            for b in h3.BETAS:
                if abs(h3.c1_of(w, b) - cap1) / cap1 <= 1e-6: Wt, beta = w, b
        if (lay, M) not in fc: fc[(lay, M)] = field(lay, M, EM[(lay, M)], 12600.0, 115)
        p, F = fc[(lay, M)]; gb = min(h3.GBS, key=lambda g: abs(math.log10(g) - math.log10(10 ** (snr / 10) * Wb)))
        Jc = col.get(("sim2", lay, str(M), str(K), c1s))
        if Jc is None: continue
        P1.append(d["sim1"]); P2.append(d["sim2"])
        Q.append(relay_term_rbm(p, F, K, cap1, 1.0, Jc, Wb, gb, "fs"))
    P1, P2, Q = np.array(P1), np.array(P2), np.array(Q); m = P2 > 0.01 * P2.max()
    r2 = np.corrcoef(np.log(Q[m]), np.log(P2[m]))[0, 1]; big = P2 > 0.1 * P2.max()
    rb = np.corrcoef(np.log(Q[big]), np.log(P2[big]))[0, 1]
    m1 = m & (P1 > 0); r1 = np.corrcoef(np.log(Q[m1]), np.log(P1[m1]))[0, 1]
    fig, ax = plt.subplots(figsize=(W1 * 0.8, 2.4)); style(ax)
    ax.scatter(P1[m1], Q[m1], s=7, facecolors="none", edgecolors="#8a8a8a", linewidth=0.4, alpha=0.6, label="2 s step")
    ax.scatter(P2[m], Q[m], s=6, color=C1, alpha=0.55, edgecolor="none", label="event-driven")
    lo = min(P2[m].min(), P1[m1].min(), Q[m].min()) * 0.7; hi = max(P2[m].max(), P1[m1].max(), Q[m].max()) * 1.3
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.text(0.97, 0.04, f"event-driven, all {m.sum()}: r = {r2:.2f}, ratio {np.median(Q[m] / P2[m]):.2f}\n"
            f"largest {big.sum()}: r = {rb:.2f}, ratio {np.median(Q[big] / P2[big]):.2f}\n"
            f"2 s step, all {m1.sum()}: r = {r1:.2f}, ratio {np.median(Q[m1] / P1[m1]):.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.0)
    ax.legend(loc="upper left", fontsize=6.0, frameon=False)
    ax.set_xlabel("simulated delivery penalty"); ax.set_ylabel("RBM model")
    save(fig, "F4_delay_model")
    small = m & (P2 < 0.1 * P2.max())
    out = [f"F4 (SIM2): points {m.sum()} (penalty >= 1% of max), r {r2:.3f}, median model/sim {np.median(Q[m] / P2[m]):.3f}",
           f"largest (>= 10% of max) {big.sum()}: r {rb:.3f}, median ratio {np.median(Q[big] / P2[big]):.3f}",
           f"small (1-10% of max) {small.sum()}: median ratio {np.median(Q[small] / P2[small]):.3f}, 90th pct {np.quantile(Q[small] / P2[small], .9):.2f}",
           f"simulator 1 (2 s step), same points with positive penalty {m1.sum()}: r {r1:.3f}, median ratio {np.median(Q[m1] / P1[m1]):.3f}",
           f"simulator 1 / SIM2 penalty: median {np.median(P1[m1] / P2[m1]):.3f}, max {np.max(P1[m1] / P2[m1]):.2f}",
           f"small: model/sim < 0.5 in {100 * np.mean(Q[small] / P2[small] < 0.5):.1f}%, > 2 in {100 * np.mean(Q[small] / P2[small] > 2):.1f}%, "
           f"min {np.min(Q[small] / P2[small]):.3f}, max {np.max(Q[small] / P2[small]):.2f}"]
    open(os.path.join(HERE, "paper", "F4_numbers.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))


def f5_separability():
    """Fleet size by collection age at beta* vs the delivered-age optimum K* (test 7, twc/heldout7_delivery_runs.csv,
    both planners); point area = number of configurations."""
    import heldout7_delivery as h7
    sim, col = h7.load_runs(); cnt = Counter()
    for key, cu in sim.items():
        if len({b for b, _ in cu}) < 6: continue
        c = col[key[:6]]; q = min(cu, key=cu.get)
        kc = min(sorted(k for bb, k in c if bb == q[0]), key=lambda k: c[(q[0], k)]); cnt[(kc, q[1])] += 1
    xs, ys, ns = zip(*[(a, b, n) for (a, b), n in cnt.items()])
    fig, ax = plt.subplots(figsize=(W1 * 0.8, 2.4)); style(ax)
    m = max(max(xs), max(ys)) + 1
    ax.plot([0, m], [0, m], color=INK2, lw=0.8, ls=":")
    ax.scatter(xs, ys, s=[4 + 0.25 * n for n in ns], color=C1, alpha=0.75, edgecolor="white", linewidth=0.5)
    same = sum(n for (a, b), n in cnt.items() if a == b) / sum(ns)
    ax.text(0.04, 0.95, f"equal in {same * 100:.0f}% of {sum(ns)} configs", transform=ax.transAxes, va="top", fontsize=7)
    ax.set_xlabel(r"$K$ by collection age at $\beta^*$"); ax.set_ylabel(r"delivered-age optimum $K^*$")
    save(fig, "F5_separability")


if __name__ == "__main__":
    only = sys.argv[1:]
    for f in (f1_surface, f2_beta_star, f3_regret_cdf, f4_delay_model, f4_delay_model_sim2, f5_separability):
        if only and f.__name__ not in only: continue
        f(); print("done", f.__name__, flush=True)

"""Check round TWC: independent recompute of the verdicts of tests 13 (W1-W6), 14 (U1-U6) and 15 (V1-V6) from the runs
CSVs with the own loader; rule choices (v6, v5, v4, v2) are read from the *_rule.csv files (registered rules' outputs)
and their regrets recomputed; the grid optimum and the TVT design (beta = 0.9, fleet minimising collection age) are
computed here.
  python twc/checks_twc/ck_t13_15.py > twc/checks_twc/ck_t13_15.txt"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); TWC = os.path.dirname(HERE); ROOT = os.path.dirname(TWC)
for d in (HERE, TWC, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
from ck_load import load_sim1, argmin, regret

EMAX = {100: 1.5e6, 200: 3e6}


def run(t):
    rule = pd.read_csv(os.path.join(TWC, f"heldout{t}_delivery_rule.csv"))
    gas = sorted(rule.ga.unique()); Wts = sorted(rule.Wt.unique())
    J, Jc, miss = load_sim1(os.path.join(TWC, f"heldout{t}_delivery_runs.csv"), gas, Wts)
    Jhd = load_sim1(os.path.join(TWC, f"heldout{t}_delivery_runs.csv"), gas, Wts, mode="relay_hd")[0] if t == 14 else None
    out = [f"test {t}: {len(J)} questions (unmatched relay rows {miss}); rule rows {len(rule)}"]
    rules = [c[5:] for c in rule.columns if c.startswith("beta_") and c != "beta_star"]
    for pl in ("cyc", "cluster_patrol"):
        R = {m: [] for m in rules + ["tvt", "hd"]}; gb = []; env = []; bad = 0; k0bad = 0
        for r in rule[rule.planner == pl].itertuples(index=False):
            E = getattr(r, "Emax", None) or EMAX[r.M]
            q = (r.planner, r.layout, r.M, E, r.seed, r.ga, r.Wt, r.gb, r.env); Jq = J[q]
            if argmin(Jq) != (r.beta_star, r.K_star): bad += 1
            for m in rules: R[m].append(regret(Jq, (getattr(r, f"beta_{m}"), getattr(r, f"K_{m}"))))
            K0 = min((k for b, k in Jq if b == 0.9), key=lambda k: (Jc[q][(0.9, k)], k)); k0bad += K0 != r.K0
            R["tvt"].append(regret(Jq, (0.9, K0)))
            if Jhd is not None: R["hd"].append(regret(Jhd[q], (r.beta_v6, r.K_v6)))
            gb.append(r.gb); env.append(r.env)
        R = {m: np.array(v) for m, v in R.items() if v}; gb = np.array(gb); env = np.array(env)
        m = lambda k, msk=None: 100 * (R[k] if msk is None else R[k][msk]).mean()
        if t == 13:
            V = [("W1", m("v5") <= 3, f"v5 {m('v5'):.2f}%"), ("W2", m("v2") - m("v5") >= -0.3, f"{m('v2')-m('v5'):+.2f}"),
                 ("W3", m("v2", env == "urban") - m("v5", env == "urban") >= -0.3, f"{m('v2', env=='urban')-m('v5', env=='urban'):+.2f}"),
                 ("W4", m("v4") - m("v5") >= -0.2, f"{m('v4')-m('v5'):+.2f}"), ("W5", R["v5"].max() < R["v2"].max(),
                 f"{100*R['v5'].max():.1f} < {100*R['v2'].max():.1f}"), ("W6", m("tvt") >= 10, f"{m('tvt'):.1f}%")]
        elif t == 14:
            V = [("U1", m("v6") <= 1.5, f"v6 {m('v6'):.2f}%"), ("U2", m("v5") - m("v6") >= 0.5, f"{m('v5')-m('v6'):+.2f}"),
                 ("U3", m("v5", gb <= 1e6) - m("v6", gb <= 1e6) >= -0.5, f"{m('v5', gb<=1e6)-m('v6', gb<=1e6):+.2f}"),
                 ("U4", R["v6"].max() < R["v5"].max(), f"{100*R['v6'].max():.1f} < {100*R['v5'].max():.1f}"),
                 ("U5", m("hd") <= 2.5, f"hd {m('hd'):.2f}%"), ("U6", m("tvt") >= 10, f"{m('tvt'):.1f}%")]
        else:
            V = [("V1", m("v6") <= 2, f"v6 {m('v6'):.2f}%"), ("V2", m("v5") - m("v6") >= 0.5, f"{m('v5')-m('v6'):+.2f}"),
                 ("V3", m("v5", env == "urban") - m("v6", env == "urban") >= 0.3, f"{m('v5', env=='urban')-m('v6', env=='urban'):+.2f}"),
                 ("V4", m("v5", gb <= 1e7) - m("v6", gb <= 1e7) >= 0, f"{m('v5', gb<=1e7)-m('v6', gb<=1e7):+.2f}"),
                 ("V5", R["v6"].max() < R["v5"].max(), f"{100*R['v6'].max():.1f} < {100*R['v5'].max():.1f}"),
                 ("V6", m("tvt") >= 10, f"{m('tvt'):.1f}%")]
        out.append(f"  {pl:14s} (n={len(R[rules[0]])}, optimum mismatches {bad}, K0 mismatches {k0bad}): " +
                   "; ".join(f"{a} {'PASS' if ok else 'FAIL'} ({txt})" for a, ok, txt in V) +
                   "; means " + ", ".join(f"{k} {m(k):.2f}%" for k in R))
    return out


if __name__ == "__main__":
    for t in (13, 14, 15): print("\n".join(run(t)), flush=True)

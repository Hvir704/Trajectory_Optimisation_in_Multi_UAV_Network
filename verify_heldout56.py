"""verify_heldout56.py -- independent recompute of the test 5 and test 6 verdicts from the raw CSVs (pandas only).
usage: python verify_heldout56.py [results_dir]   (prediction CSVs are read from the current folder)"""
import numpy as np, pandas as pd, math
import sys
D = (sys.argv[1] if len(sys.argv) > 1 else "results_v2") + "/"
def p90(x): x = np.sort(np.asarray(x, float)); return x[max(0, math.ceil(0.9 * len(x)) - 1)]
def cset(c1, c2):
    S = set()
    for c in (c1, c2):
        if c is not None and not (isinstance(c, float) and np.isnan(c)): S |= {int(c) + d for d in (-1, 0, 1) if int(c) + d >= 1}
    return S
def opt_tables(runs, pred, keys, rules, checks):
    out = {}
    for pl, g in runs.groupby("planner"):
        rows = []
        for k, gg in g.groupby(keys):
            J = dict(zip(gg.K.astype(int), gg.J.astype(float))); Ko = min(J, key=J.get); Jo = J[Ko]
            pr = pred.loc[k]; rec = dict(fam=k[0], Ko=Ko)
            for nm, col in rules(pl).items():
                K = int(pr[col]); rec[nm + "_rg"] = J[K] / Jo - 1 if K in J else np.nan; rec[nm + "_w1"] = abs(K - Ko) <= 1
            for nm, (a, b) in checks(pl).items():
                S = cset(int(pr[a]), None if pd.isna(pr[b]) or pr[b] == "" else int(pr[b]))
                miss = [q for q in S if q not in J]
                rec[nm] = min(J[q] for q in S if q in J) / Jo - 1; rec[nm + "_miss"] = len(miss)
            rows.append(rec)
        out[pl] = pd.DataFrame(rows)
    return out

# ---------------- test 6
r6 = pd.read_csv(D + "heldout6_v35.csv"); p6 = pd.read_csv("heldout6_predictions.csv")
keys = ["layout", "M", "Emax", "seed"]; p6 = p6.set_index(keys)
rules6 = lambda pl: {"old": "old", "v33": "v33", "v34": "v34", "v35": f"v35_{pl}"}
checks6 = lambda pl: {"chk35": (f"v35_{pl}", f"v35c2_{pl}")}
T6 = opt_tables(r6, p6, keys, rules6, checks6)
v = {}
for pl in ("cyc", "cluster_patrol"):
    t = T6[pl]; g35, g33, go, c = t.v35_rg, t.v33_rg, t.old_rg, t.chk35
    v.update({f"T1 {pl}": t.v35_w1.mean() >= .85, f"T2 {pl}": g35.mean() < g33.mean(), f"T3 {pl}": g35.mean() < go.mean(),
              f"T4 {pl}": g35.max() < go.max(), f"T5 {pl}": p90(g35) < p90(go), f"C1 {pl}": c.mean() < .005,
              f"C2 {pl}": (c < 1e-12).mean() >= .90, f"C3 {pl}": c.max() <= .25})
    print(f"T6 {pl}: n={len(t)} w1 {t.v35_w1.mean():.3f} mean {g35.mean():.2%} (v33 {g33.mean():.2%}, old {go.mean():.2%}) "
          f"p90 {p90(g35):.1%} (old {p90(go):.1%}) max {g35.max():.1%} (old {go.max():.1%}) | check mean {c.mean():.2%} "
          f"exact {(c<1e-12).mean():.3f} max {c.max():.1%} unswept {t.chk35_miss.sum()} nan {t.v35_rg.isna().sum()}")
    for fam in ("paper", "core", "ring"):
        s = t[t.fam == fam]; print(f"     {fam}: v35 w1 {s.v35_w1.mean():.2f} mean {s.v35_rg.mean():.1%} max {s.v35_rg.max():.1%} | v33 w1 {s.v33_w1.mean():.2f} mean {s.v33_rg.mean():.1%} max {s.v33_rg.max():.1%}")
for pl in ("sa", "rr_tour"):
    t = T6[pl]
    v.update({f"S1 {pl}": t.v35_w1.mean() >= .85, f"S2 {pl}": p90(t.v35_rg) <= p90(t.v34_rg), f"S3 {pl}": t.v35_rg.max() <= t.v34_rg.max()})
    print(f"T6 {pl}: w1 {t.v35_w1.mean():.3f} p90 {p90(t.v35_rg):.1%} vs {p90(t.v34_rg):.1%} max {t.v35_rg.max():.1%} vs {t.v34_rg.max():.1%}")
print("TEST 6:", sum(v.values()), "of", len(v), "hold;", [k for k, x in v.items() if not x])

# ---------------- test 5
r5 = pd.read_csv(D + "heldout5_real.csv"); p5 = pd.read_csv("heldout5_predictions.csv").set_index(keys)
p5["v33"] = p5["v33"].astype(int)
SH = {"sa", "rr_tour"}
rules5 = lambda pl: {"old": "old", "v33": "v33", "v34": "v34", "v35": f"v35_{pl}"}
checks5 = lambda pl: {"chk_reg": ("v34" if pl in SH else "v33", "sh_c2" if pl in SH else "tr_c2"), "chk35": (f"v35_{pl}", f"v35c2_{pl}")}
T5 = opt_tables(r5, p5, keys, rules5, checks5)
w = {}
TH = {"sa": (.85, 0, .15), "rr_tour": (.85, 0, .15), "cyc": (.80, 1, .25), "cluster_patrol": (.80, 1, .25)}
for pl in ("sa", "rr_tour", "cyc", "cluster_patrol"):
    t = T5[pl]; c = t.chk_reg; ex, n10, worst = TH[pl]
    w.update({f"L1 {pl}": c.mean() < .01, f"L2 {pl}": (c < 1e-12).mean() >= ex, f"L3 {pl}": (c > .10).sum() <= n10 * len(t) // 24 if False else (c > .10).sum() <= math.floor(n10 * len(t) / 24) if pl in SH else (c > .10).sum() <= math.floor(1 * len(t) / 24) , f"L4 {pl}": c.max() <= worst})
    w[f"V1 {pl}"] = t.v35_w1.mean() >= .80
    print(f"T5 {pl}: n={len(t)} check mean {c.mean():.2%} exact {(c<1e-12).mean():.3f} >10% {(c>.1).sum()} max {c.max():.1%} | "
          f"v35 w1 {t.v35_w1.mean():.3f} mean {t.v35_rg.mean():.2%} | v33 mean {t.v33_rg.mean():.2%} | ell w1 {t.old_w1.mean():.3f} | check35 mean {t.chk35.mean():.2%}")
for pl in ("sa", "rr_tour"):
    t = T5[pl]; w[f"R1 {pl}"] = t.v34_w1.mean() >= .85; w[f"R3 {pl}"] = p90(t.v34_rg) <= p90(t.old_rg)
w["R2 sa"] = T5["sa"].old_w1.mean() >= .80
w["R4 cyc"] = T5["cyc"].v33_rg.max() <= T5["cyc"].old_rg.max()
for pl in ("cyc", "cluster_patrol"):
    t = T5[pl]; w[f"V2 {pl}"] = t.v35_rg.mean() < t.v33_rg.mean(); w[f"V3 {pl}"] = t.chk35.mean() < .01
print("TEST 5:", sum(w.values()), "of", len(w), "hold;", [k for k, x in w.items() if not x])

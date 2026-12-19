"""Post hoc (19 Dec 2026): tuning the split on site while the channel drifts, with the fleet fixed at the nominal
optimum. Uses the full grids of tests 19 and 20 (every grid point simulated in each of the seven channels); the age of
an epoch of operation at split beta in channel w is the simulated J_w(beta, K_N). Not a registered test.

Controller (probe-and-move, fixed before looking at results): keep a current split index i on the split grid and a
direction d. Each epoch runs at i, except every P-th epoch, which runs at the neighbour i + d (a probe). After a probe,
move to i + d if its age is below the last age seen at i by more than a fraction tol; otherwise reverse d. P = 3,
tol = 0.5%. It needs no model and no knowledge of the channel; it relies on the age being unimodal in the split
(Propositions 5 and 12), which holds only approximately in the simulated data.
Compared with: the nominal split held fixed; the minimax split at K_N over the seven channels held fixed (needs every
channel's grid in advance); and an oracle that knows the channel and uses its best split at K_N.
Channel sequences: (S) stationary in each faded channel for 30 epochs, starting from the nominal split; (D) a slow drift
N, F3, F6, F10, F6, F3, N, R0, U6, IU, N with 12 epochs in each.
Regret of an epoch: J_w(beta, K_N) / min over the grid of J_w - 1 (the global optimum of that channel).
  python twc/check_online_split.py > twc/check_online_split.txt"""
import os, sys
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
for d in (HERE, ROOT):
    if d not in sys.path: sys.path.insert(0, d)
import heldout19_channels as t19

P_PROBE, TOL = 3, 0.005
DRIFT = ["N", "F3", "F6", "F10", "F6", "F3", "N", "R0", "U6", "IU", "N"]; EPOCHS = 12; STAT = 30


def controller(seq, J, bs, K, i0):
    i, d, last = i0, 1, {}; out = []
    for t, w in enumerate(seq):
        probe = (t % P_PROBE == P_PROBE - 1) and 0 <= i + d < len(bs)
        j = i + d if probe else i
        y = J[w][(bs[j], K)]; out.append((w, bs[j]))
        if probe:
            if i in last and y < last[i] * (1 - TOL): i = j
            else: d = -d
        else: last[i] = y
        if probe and j == i: last[i] = y
    return out


def main():
    print(__doc__.split("\n")[0])
    res = defaultdict(list); conv = defaultdict(list)
    for name, part, path, seed in (("t19a", "a", "heldout19a_runs.csv", None), ("t19b", "b", "heldout19b_runs.csv", None),
                                   ("t20a", "a", "heldout20a_runs.csv", 252), ("t20b", "b", "heldout20b_runs.csv", 253)):
        P = dict(t19.PART[part])
        if seed: P["SEEDS"] = [seed]
        sim, _ = t19.load_runs(P, os.path.join(HERE, path))
        for key in sorted(sim["N"]):
            if not all(key in sim[w] and len(sim[w][key]) == len(sim["N"][key]) for w in t19.WORLDS): continue
            J = {w: sim[w][key] for w in t19.WORLDS}; best = {w: min(J[w].values()) for w in t19.WORLDS}
            xN = min(sorted(J["N"]), key=lambda x: (J["N"][x], x)); K = xN[1]
            bs = sorted(b for b, k in J["N"] if k == K); i0 = bs.index(xN[0])
            reg = lambda w, b: J[w][(b, K)] / best[w] - 1
            bR = min(bs, key=lambda b: (max(J[w][(b, K)] / min(J[w][(bb, K)] for bb in bs) - 1 for w in t19.WORLDS), b))
            for scen, seqs in (("S", [[w] * STAT for w in t19.FADED]), ("D", [[w for w in DRIFT for _ in range(EPOCHS)]])):
                for seq in seqs:
                    run = controller(seq, J, bs, K, i0)
                    res[(scen, key[0], "online")].append(np.mean([reg(w, b) for w, b in run]))
                    res[(scen, key[0], "nominal")].append(np.mean([reg(w, xN[0]) for w in seq]))
                    res[(scen, key[0], "minimax")].append(np.mean([reg(w, bR) for w in seq]))
                    res[(scen, key[0], "oracle")].append(np.mean([reg(w, min(bs, key=lambda b: J[w][(b, K)])) for w in seq]))
                    if scen == "S":
                        w = seq[0]; tgt = min(reg(w, b) for b in bs) + 0.005
                        base = [(t, b) for t, (_, b) in enumerate(run) if t % P_PROBE != P_PROBE - 1]   # non-probe epochs
                        hit = next((t for n_, (t, b) in enumerate(base) if all(reg(w, bb) <= tgt for _, bb in base[n_:])), None)
                        conv[key[0]].append(hit if hit is not None else STAT)
                        res[("S", key[0], "probe_cost")].append(np.mean([reg(w, b) for t, (_, b) in enumerate(run) if t % P_PROBE == P_PROBE - 1]))
                        res[("S", key[0], "home_cost")].append(np.mean([reg(w, b) for t, b in base]))
                        res[("S", key[0], "ends_off")].append(reg(w, base[-1][1]) > tgt)
                        res[("S", key[0], "online_last10")].append(np.mean([reg(w, b) for w, b in run[-10:]]))
    for scen, lab in (("S", "stationary faded channel, 30 epochs"), ("D", "slow drift over 11 channel periods of 12 epochs")):
        print(f"\n-- {lab}: mean regret per epoch (mean over questions), fleet at the nominal optimum")
        for pl in ("cyc", "cluster_patrol"):
            row = {m: np.mean(res[(scen, pl, m)]) * 100 for m in ("nominal", "minimax", "online", "oracle")}
            extra = f", online over the last 10 epochs {np.mean(res[('S', pl, 'online_last10')])*100:.2f}%" if scen == "S" else ""
            print(f"   {pl:15s} nominal split {row['nominal']:.2f}%, minimax split {row['minimax']:.2f}%, "
                  f"online {row['online']:.2f}%, oracle {row['oracle']:.2f}%{extra}  ({len(res[(scen, pl, 'online')])} runs)")
    for pl in ("cyc", "cluster_patrol"):
        c = np.array(conv[pl])
        print(f"   {pl:15s} stationary, non-probe epochs: first epoch from which the split stays within 0.5 points of the best "
              f"split at K_N: median {np.median(c):.0f}, 90th percentile {np.percentile(c, 90):.0f}; not reached in 30 epochs: "
              f"{np.mean(c >= STAT)*100:.0f}%; ends more than 0.5 points off: {np.mean(res[('S', pl, 'ends_off')])*100:.0f}%; "
              f"regret at the home split {np.mean(res[('S', pl, 'home_cost')])*100:.2f}%, in probe epochs {np.mean(res[('S', pl, 'probe_cost')])*100:.2f}%")


if __name__ == "__main__":
    main()

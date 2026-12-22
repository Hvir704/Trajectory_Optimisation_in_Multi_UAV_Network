"""Post hoc on test 22's runs (seeds 260/261, after scoring). (1) Algorithm 2 (screen-10) run entirely in the effective-rate simulator,
its design scored in the channel, against Algorithm 2 run in the channel itself. (2) The nominal fleet margin as an advance test of a
blind fleet, by margin bin, on the new seeds. (3) Correlation left: sd of ln(Jc_w / Jc_E).
  python twc/posthoc_t22.py > twc/posthoc_t22.txt"""
import collections, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, ROOT]
import csv
import heldout19_channels as t19, heldout22_effrate as h22
_D = {}


def one(t):
    part, k, w = t; t19._setup()
    if part not in _D: _D[part] = h22.load(part, False)
    sim, col = _D[part]; p, F = h22.fld(*k[1:5]); ga, Wt, gb, env = k[5:]; J = sim[w][k]; best = min(J.values())
    a, na = t19.screen(p, F, sim["E:" + w][k], col["E:" + w][k[:7]], Wt, ga, gb, env, t19.CH[w]); b, nb = t19.screen(p, F, J, col[w][k[:7]], Wt, ga, gb, env, t19.CH[w])
    return part, k[0], w, J[a] / best - 1, J[b] / best - 1, na, nb


def main():
    from multiprocessing import Pool
    print(__doc__.split("\n")[0]); T = [(part, k, w) for part in "ab" for k in sorted(h22.load(part, False)[0]["N"]) for w in t19.FADED]
    with Pool(2) as pool: R = pool.map(one, T, chunksize=4)
    print("1. mean regret in the channel (max): Algorithm 2 in the effective-rate simulator | Algorithm 2 in the channel; runs")
    for part in "ab":
        for pl in t19.PLANNERS:
            a = np.array([r[3:] for r in R if r[:2] == (part, pl)]); print(f"   {part} {pl:15s} {len(a)} pairs: {100*a[:,0].mean():.2f}% ({100*a[:,0].max():.1f}) | {100*a[:,1].mean():.2f}% ({100*a[:,1].max():.1f}); {a[:,2].mean():.1f} / {a[:,3].mean():.1f}; by channel "
                  + " ".join(f"{w} {100*np.mean([r[3] for r in R if r[:3] == (part, pl, w)]):.2f}" for w in t19.FADED))
    print("2. nominal fleet margin on the new seeds: pairs, fleet moves, mean and max loss of the nominal fleet (split re-chosen)")
    for part in ("a", "b", "ab"):
        C = [r for q in part for r in csv.DictReader(open(h22.path(q, "choices.csv")))]
        for lo, hi in ((0, .05), (.05, .1), (.1, 9)):
            q = [r for r in C if lo <= float(r["fleet_margin"]) < hi]
            if q: l = np.array([float(r["blind_fleet_loss"]) for r in q]); print(f"   {part:2s} margin {100*lo:.0f}-{100*min(hi,1):.0f}%: {len(q)}; moves {100*np.mean([r['K_opt'] != r['K_nom'] for r in q]):.1f}%; {100*l.mean():.2f}% / {100*l.max():.2f}%")
    print("3. sd of ln(Jc_w/Jc_E:w) over the grid")
    for part in "ab":
        sim, col = h22.load(part, False)
        for pl in t19.PLANNERS:
            print(f"   {part} {pl:15s} " + " ".join(f"{w} {100*np.std([math.log(col[w][i][q]/col['E:'+w][i][q]) for i in col['N'] if i[0]==pl for q in col['N'][i]]):.2f}%" for w in t19.FADED))


if __name__ == "__main__": main()

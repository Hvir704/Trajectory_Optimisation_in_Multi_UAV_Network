"""Two PUBLISHED optimisers on the several-stations problem, as a user of the packages would set them up (25 Dec 2026): Optuna's tree-structured Parzen estimator (multivariate) and SMAC3's random-forest Bayesian optimisation (HPO facade).
Variables: one categorical (unused / access / backhaul) per station and slice, one integer energy weight 1-40 per station (shares = weights normalised to the 0.02 grid), one integer fleet 1-8 per station. First trial: the common start design.
Objective ln of the summed age, tour start and channel draw 0; designs without an access slice or with more UAVs than sensors get ln of the start age + 1.5 without a run and count as a trial. Defaults otherwise; nothing tuned for or against them."""
import os, sys, time, tempfile, logging, warnings; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "dyn"), HERE, os.path.dirname(HERE)]
import numpy as np, network as nw
from check_log_design import valid, grid
warnings.filterwarnings("ignore")


class Rec:
    def __init__(s, n, d0, buds): s.n, s.buds, s.k, s.best, s.res, s.t = n, buds, 0, None, {}, time.time(); s.d0 = d0; s.top = None
    def __call__(s, use, w, K):
        d = (np.array(use, np.int32).reshape(s.n.G, s.n.S), grid(np.array(w, float) / np.sum(w)), np.array(K, np.int32))
        if s.k == 0: assert np.array_equal(d[0], s.d0[0]) and np.allclose(d[1], s.d0[1]) and np.array_equal(d[2], s.d0[2])
        J = s.n.run(d, 0)[0][:, 0].sum() if valid(s.n, d) else np.inf; s.k += 1
        if s.top is None: s.top = np.log(J) + 1.5
        if np.isfinite(J) and (s.best is None or J < s.best[1]): s.best = (d, J)
        if s.k in s.buds: s.res[s.k] = (*s.best, time.time() - s.t)
        return float(min(np.log(J), s.top)) if np.isfinite(J) else float(s.top)


def names(n): return [f"s{g}_{q:02d}" for g in range(n.G) for q in range(n.S)], [f"e{g}" for g in range(n.G)], [f"k{g}" for g in range(n.G)]
def first(n, d0): a, e, k = names(n); w = np.maximum(np.round(np.asarray(d0[1]) / nw.DU).astype(int), 1); assert w.max() <= 40; return {**{x: int(v) for x, v in zip(a, np.asarray(d0[0]).ravel())}, **{x: int(v) for x, v in zip(e, w)}, **{x: int(v) for x, v in zip(k, d0[2])}}


def tpe(n, d0, buds, seed=0):
    import optuna; optuna.logging.set_verbosity(optuna.logging.ERROR); r = Rec(n, d0, buds); a, e, k = names(n); st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed, multivariate=True)); st.enqueue_trial(first(n, d0))
    st.optimize(lambda t: r([t.suggest_categorical(x, [0, 1, 2]) for x in a], [t.suggest_int(x, 1, 40) for x in e], [t.suggest_int(x, 1, nw.KX - 1) for x in k]), n_trials=max(buds)); return r.res


def smac3(n, d0, buds, seed=0):
    logging.disable(logging.WARNING); from ConfigSpace import ConfigurationSpace, Categorical, Integer; from smac import HyperparameterOptimizationFacade as F, Scenario; r = Rec(n, d0, buds); a, e, k = names(n); f0 = first(n, d0); cs = ConfigurationSpace(seed=seed)
    cs.add([Categorical(x, [0, 1, 2], default=f0[x]) for x in a] + [Integer(x, (1, 40), default=f0[x]) for x in e] + [Integer(x, (1, nw.KX - 1), default=f0[x]) for x in k])
    with tempfile.TemporaryDirectory() as td:
        sc = Scenario(cs, deterministic=True, n_trials=max(buds), seed=seed, output_directory=td); ini = F.get_initial_design(sc, n_configs=0, additional_configs=[cs.get_default_configuration()])
        o = F(sc, lambda c, seed=0: r([c[x] for x in a], [c[x] for x in e], [c[x] for x in k]), initial_design=ini, overwrite=True, logging_level=False); o.optimize()
    for b in buds: r.res.setdefault(b, (*r.best, time.time() - r.t))
    return r.res

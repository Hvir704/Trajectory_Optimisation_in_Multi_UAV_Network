"""Deep-RL design policy (baseline for test 18): a neural policy pi(beta, K | context) trained by REINFORCE with a
learned baseline and an entropy bonus on bandit feedback from simulated design questions. One episode = one design
question: the agent sees the context, picks one grid point (beta, K), and receives the reward -log(J(beta, K)/J*)
(log regret) that the simulator returns there. Training questions: tests 16a/16b (seeds 236-245, seen);
model selection on tests 17a/17b (seeds 246-247, simulator 1, seen). The trained weights are frozen in
twc/drl_design_weights.npz before test 18 is registered.
Context (14 numbers): one-hot layout (paper, ring, core, chicago), log10 M, log10 Emax, log10 g_a, log10 W_t,
log10 g_b, one-hot backhaul model (free space, urban), one-hot planner (C4, cluster patrol), bias.
Action: (beta, K) on the 10-point split grid x K in 1..32, masked to the cell's fleet grid.
Deployment: DRL-0 = most probable action (no simulation at design time); DRL-m = simulate the m most probable
actions and keep the best (m = 20, about screen-10's budget).
  python twc/drl_design.py train      -> drl_design_weights.npz, drl_design_train.txt
  python twc/drl_design.py eval RUNS.csv PART   (questions of a test-16-format runs file)"""
import math, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if HERE not in sys.path: sys.path.insert(0, HERE)
if ROOT not in sys.path: sys.path.insert(0, ROOT)

BETAS = [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
KMAX = 32
NA = len(BETAS) * KMAX
LAYS = ["paper", "ring", "core", "real:chicago_aot"]
WFILE = os.path.join(HERE, "drl_design_weights.npz")


def act_index(b, K): return BETAS.index(b) * KMAX + (K - 1)


def act_of(i): return BETAS[i // KMAX], i % KMAX + 1


def context(key):
    pl, lay, M, E, s, ga, Wt, gb, env = key
    return np.array([lay == l for l in LAYS] + [math.log10(M), math.log10(E), math.log10(ga), math.log10(Wt),
                     math.log10(gb), env == "fs", env == "urban", pl == "cyc", pl == "cluster_patrol", 1.0], float)


def questions(path, part):
    import heldout16_baselines as h16
    P = h16.PART[part]; sim, _ = h16.load_runs(P, path)
    out = []
    for key, cu in sorted(sim.items()):
        if len({b for b, _ in cu}) < len(BETAS): continue
        mask = np.zeros(NA, bool); reg = np.full(NA, np.nan); best = min(cu.values())
        for (b, K), J in cu.items():
            if K <= KMAX: mask[act_index(b, K)] = True; reg[act_index(b, K)] = J / best - 1
        out.append((key, context(key), mask, reg))
    return out


class MLP:
    def __init__(self, sizes, rng):
        self.W = [rng.normal(0, math.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X):
        hs = [X]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b
            hs.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return hs

    def backward(self, hs, g):
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, hs[i].T @ g); gb.insert(0, g.sum(0))
            if i: g = (g @ self.W[i].T) * (hs[i] > 0)
        return gW, gb

    def params(self): return self.W + self.b


class Adam:
    def __init__(self, params, lr):
        self.p = params; self.lr = lr; self.m = [np.zeros_like(x) for x in params]; self.v = [np.zeros_like(x) for x in params]; self.t = 0

    def step(self, grads):
        self.t += 1
        for x, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g; v *= 0.999; v += 0.001 * g * g
            x -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def softmax_masked(z, mask):
    z = np.where(mask, z, -1e30); z = z - z.max(1, keepdims=True); e = np.exp(z) * mask
    return e / e.sum(1, keepdims=True)


def norm_stats(X): mu = X.mean(0); sd = X.std(0); sd[sd < 1e-9] = 1.0; mu[-1] = 0.0; sd[-1] = 1.0; return mu, sd


def train(Q, seed=0, iters=12000, batch=128, lr=1e-3, ent=(0.05, 0.002), log=None, Qval=None):
    """REINFORCE with a learned baseline (value head trained by squared error) and an entropy bonus. Each iteration
    samples `batch` questions, one action each from the current policy, and the simulator's regret there."""
    rng = np.random.default_rng(seed)
    X = np.array([q[1] for q in Q]); M = np.array([q[2] for q in Q]); R = np.nan_to_num(np.array([q[3] for q in Q]), nan=1.0)
    mu, sd = norm_stats(X); Xn = (X - mu) / sd
    pol = MLP([X.shape[1], 64, 64, NA], rng); val = MLP([X.shape[1], 32, 1], rng)
    op = Adam(pol.params(), lr); ov = Adam(val.params(), lr)
    best = None; hist = []
    for it in range(iters):
        idx = rng.integers(0, len(Q), batch)
        hs = pol.forward(Xn[idx]); P = softmax_masked(hs[-1], M[idx])
        a = np.array([rng.choice(NA, p=p) for p in P])
        r = -np.log1p(R[idx, a])                                 # reward = -log(J / J*) (heavy regret tails compressed)
        hv = val.forward(Xn[idx]); v = hv[-1][:, 0]
        adv = r - v; adv = (adv - adv.mean()) / (adv.std() + 1e-8)            # standardised advantage
        et = ent[0] + (ent[1] - ent[0]) * it / iters                              # entropy weight, annealed
        g = P.copy(); g[np.arange(batch), a] -= 1.0; g *= adv[:, None]            # grad of -adv * log pi(a)
        lp = np.log(np.maximum(P, 1e-30)) * M[idx]; H = -(P * lp).sum(1, keepdims=True)
        g += et * P * (lp + H) * M[idx]                                            # grad of -ent * entropy
        g /= batch
        gW, gb = pol.backward(hs, g); op.step(gW + gb)
        gv = ((v - r) / batch)[:, None]; vW, vb = val.backward(hv, gv); ov.step(vW + vb)
        if (it + 1) % 500 == 0:
            tr = evaluate(Q, (pol, mu, sd)); line = f"iter {it + 1}: train DRL-0 mean regret {100 * tr['drl0']:.2f}%"
            if Qval is not None:
                va = evaluate(Qval, (pol, mu, sd)); line += f", validation DRL-0 {100 * va['drl0']:.2f}%, DRL-20 {100 * va['drl20']:.3f}%"
                if best is None or va["drl0"] < best[0]:
                    best = (va["drl0"], it + 1, [w.copy() for w in pol.W], [b.copy() for b in pol.b])
            hist.append(line)
            if log: log(line)
    if best is not None: pol.W, pol.b = best[2], best[3]; hist.append(f"selected iteration {best[1]} (validation DRL-0 {100 * best[0]:.2f}%)")
    return (pol, mu, sd), hist


def train_dqn(Q, seed=0, iters=12000, batch=128, lr=1e-3, eps=(1.0, 0.05), buf=200_000, log=None, Qval=None):
    """Deep Q-learning for the one-step design episode (a contextual bandit): Q(x, a) regresses the reward
    -log(J/J*) of the simulated grid point; epsilon-greedy exploration (annealed), experience replay. Each iteration
    plays `batch` new episodes and takes one gradient step on a replay minibatch."""
    rng = np.random.default_rng(seed)
    X = np.array([q[1] for q in Q]); M = np.array([q[2] for q in Q]); R = np.nan_to_num(np.array([q[3] for q in Q]), nan=1.0)
    mu, sd = norm_stats(X); Xn = (X - mu) / sd
    net = MLP([X.shape[1], 128, 128, NA], rng); op = Adam(net.params(), lr)
    bx = np.zeros(buf, int); ba = np.zeros(buf, int); br = np.zeros(buf); nb = 0; best = None; hist = []
    for it in range(iters):
        e = eps[0] + (eps[1] - eps[0]) * min(1.0, it / (0.7 * iters))
        idx = rng.integers(0, len(Q), batch)
        q = np.where(M[idx], net.forward(Xn[idx])[-1], -1e30); a = q.argmax(1)
        expl = rng.random(batch) < e
        for i in np.where(expl)[0]: a[i] = rng.choice(np.flatnonzero(M[idx[i]]))
        r = -np.log1p(R[idx, a])
        for i in range(batch):
            j = nb % buf; bx[j] = idx[i]; ba[j] = a[i]; br[j] = r[i]; nb += 1
        s = rng.integers(0, min(nb, buf), batch)
        hs = net.forward(Xn[bx[s]]); g = np.zeros((batch, NA)); g[np.arange(batch), ba[s]] = (hs[-1][np.arange(batch), ba[s]] - br[s]) / batch
        gW, gb = net.backward(hs, g); op.step(gW + gb)
        if (it + 1) % 500 == 0:
            model = ("dqn", net, mu, sd)
            tr = evaluate(Q, model); line = f"dqn iter {it + 1}: train DRL-0 mean regret {100 * tr['drl0']:.2f}%"
            if Qval is not None:
                va = evaluate(Qval, model); line += f", validation DRL-0 {100 * va['drl0']:.2f}%, DRL-20 {100 * va['drl20']:.3f}%"
                if best is None or va["drl20"] < best[0]:
                    best = (va["drl20"], it + 1, [w.copy() for w in net.W], [b.copy() for b in net.b])
            hist.append(line)
            if log: log(line)
    if best is not None: net.W, net.b = best[2], best[3]; hist.append(f"dqn selected iteration {best[1]} (validation DRL-20 {100 * best[0]:.3f}%)")
    return ("dqn", net, mu, sd), hist


def policy_probs(model, X, M):
    """Action scores, larger = preferred: softmax policy (REINFORCE) or masked Q-values (DQN)."""
    if model[0] == "dqn":
        _, net, mu, sd = model
        return np.where(M, net.forward((X - mu) / sd)[-1], -1e30)
    pol, mu, sd = model
    return softmax_masked(pol.forward((X - mu) / sd)[-1], M)


def evaluate(Q, model, m=20):
    X = np.array([q[1] for q in Q]); M = np.array([q[2] for q in Q]); R = np.array([q[3] for q in Q])
    P = policy_probs(model, X, M)
    r0 = R[np.arange(len(Q)), P.argmax(1)]
    top = np.argsort(-P, 1)[:, :m]; rm = np.array([np.nanmin(R[i, top[i][M[i, top[i]]]]) for i in range(len(Q))])
    runs = np.array([min(m, int(M[i].sum())) for i in range(len(Q))])
    return {"drl0": float(np.nanmean(r0)), "drl0_max": float(np.nanmax(r0)), "drl20": float(np.mean(rm)),
            "drl20_max": float(np.max(rm)), "runs": float(runs.mean())}


def save(model, path=WFILE):
    kind = "dqn" if model[0] == "dqn" else "pg"
    pol, mu, sd = model[1:] if kind == "dqn" else model
    np.savez(path, kind=kind, mu=mu, sd=sd, **{f"W{i}": w for i, w in enumerate(pol.W)}, **{f"b{i}": b for i, b in enumerate(pol.b)})


def load(path=WFILE):
    z = np.load(path); n = len([k for k in z.files if k.startswith("W")])
    pol = MLP([1, 1], np.random.default_rng(0)); pol.W = [z[f"W{i}"] for i in range(n)]; pol.b = [z[f"b{i}"] for i in range(n)]
    return ("dqn", pol, z["mu"], z["sd"]) if str(z["kind"]) == "dqn" else (pol, z["mu"], z["sd"])


def choose(model, key, grid_pts, m=20):
    """Deployment on one design question with the given simulable grid points: (DRL-0 point, DRL-m candidate list)."""
    mask = np.zeros(NA, bool)
    for b, K in grid_pts:
        if K <= KMAX: mask[act_index(b, K)] = True
    P = policy_probs(model, context(key)[None, :], mask[None, :])[0]
    order = [i for i in np.argsort(-P) if mask[i]]
    return act_of(order[0]), [act_of(i) for i in order[:m]]


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "train":
        lines = []
        log = lambda s: (print(s, flush=True), lines.append(s))
        Qtr = questions(os.path.join(HERE, "heldout16a_runs.csv"), "a") + questions(os.path.join(HERE, "heldout16b_runs.csv"), "b")
        Qva = (questions(os.path.join(HERE, "heldout17a_runs_sim1.csv"), "a") +
               questions(os.path.join(HERE, "heldout17b_runs_sim1.csv"), "b"))
        log(f"training questions {len(Qtr)} (tests 16a/16b), validation questions {len(Qva)} (tests 17a/17b, simulator 1)")
        t0 = time.time()
        cand = []
        for name, fn in (("REINFORCE", train), ("DQN", train_dqn)):
            model, hist = fn(Qtr, seed=0, Qval=Qva, log=log); lines.append(hist[-1]); print(hist[-1])
            ev = evaluate(Qva, model); cand.append((ev["drl20"], name, model, ev))
            log(f"{name} validation: DRL-0 mean {100 * ev['drl0']:.2f}%, DRL-20 mean {100 * ev['drl20']:.3f}%")
        _, name, model, ev = min(cand, key=lambda c: c[0]); log(f"kept {name} (lower validation DRL-20 regret)")
        log(f"validation: DRL-0 mean {100 * ev['drl0']:.2f}% max {100 * ev['drl0_max']:.1f}%; DRL-20 mean {100 * ev['drl20']:.3f}% "
            f"max {100 * ev['drl20_max']:.2f}% ({ev['runs']:.1f} runs); training time {time.time() - t0:.0f} s; "
            f"interactions {12000 * 128}")
        save(model)
        open(os.path.join(HERE, "drl_design_train.txt"), "w").write("\n".join(lines) + "\n")

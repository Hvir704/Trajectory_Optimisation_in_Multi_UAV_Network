# Held-out test 18: the design procedure under fading and interference; a deep-RL design baseline; held-out checks of prop:line and prop:gb (protocol)

Registered before any run on its seeds. Branch twc-explore. Scripts twc/heldout18_fading.py (runs, methods, verdicts
G1-G6), twc/heldout18_props.py (verdicts P9, P6).

## Questions
1. Every result in tests 3-17 uses the paper's channel: a fixed access rate per hover, deterministic backhaul path
   loss, no interference. Does the design procedure (Algorithm 2, screened search) still find near-optimal designs
   when the channel has fading, shadowing and co-channel interference, and how much is lost by designing as if the
   channel were nominal?
2. How does a deep-RL design policy, trained on earlier tests' simulations, compare with the procedure?
3. Do Propositions prop:line and prop:gb, so far checked only post hoc on tests 14-16, hold on unseen seeds?

## Channel worlds (twc/channel_fade.py; unit checks twc/channel_fade_tests.py, 21 checks, all pass)
- N nominal: the paper's model, exactly as tests 16-17 (dyn_env fixed-rate uploads; delivery.relay, 2 s step).
- F fading. Access: per-hover log-normal shadowing, sigma_a = 6 dB (independent per hover, constant within it), and
  Rician small-scale fading averaged within the hover, K = 15 dB (vertical link). Backhaul: Rician fading averaged
  within each 2 s step with K(theta) = k0 exp((2/pi) ln(k90/k0) theta), k0 = 5 dB, k90 = 15 dB (Azari et al., IEEE
  TCOM 2018), times log-normal shadowing sigma_b = 6 dB, AR(1) in distance flown with 50 m decorrelation (Gudmundson
  1991), one realisation per collection run shared by its backhaul configurations. Shadowing is zero-mean in dB.
- FI: F plus co-channel interference on the access band. Every UAV reuses the whole access band; a UAV uploading
  from sensor j sees, at every instant, the sensors uploading to the other UAVs at the same transmit power with
  free-space line-of-sight path loss H^2/(H^2 + d^2), H = 100 m (worst case: no excess loss), at mean power over
  fast fading. Uploads are processor-shared events (dyn_env link_model "reuse"): every upload is re-timed when any
  upload starts or ends.
The planners are told the model's effective access rate (below); they do not see per-hover fades.

## Effective-rate model (twc/delay_fade.py)
Access: harmonic mean over the per-hover shadowing of the in-hover ergodic rate (the mean hover time is bits x E[1/r]);
in FI with the mean interference I_k = sum_k' h_k' mean_{i in o_k, j in o_k'} H^2/(H^2 + |x_i - x_j|^2) (h_k' the
hover fraction of territory k', K-means territories, fixed point). Backhaul: arithmetic mean of the rate over Rician
fading and shadowing (both vary within a sortie). Every model formula of Algorithms 1 and 2 is used unchanged with
these rates. With fading off the code reproduces split_rule_v5.penalty exactly (checked on three configurations).

## Deep-RL design policy (twc/drl_design.py; frozen weights twc/drl_design_weights.npz)
One episode = one design question: context (layout, M, E_max, g_a, W_t, g_b, path-loss model, planner) -> one grid
point (beta, K); reward -log(J/J*) from the simulator's value there. Trained on tests 16a/16b (2400 questions,
1.54 million bandit interactions); two learners, REINFORCE (policy gradient with learned baseline and entropy) and
deep Q-learning (epsilon-greedy, replay); the one with the lower validation regret on tests 17a/17b (simulator 1),
deep Q-learning, is kept (drl_design_train.txt; validation: DRL-0 8.98%, DRL-20 0.465%; the training iteration was
selected on the same validation set, so these are optimistic). Deployment: DRL-0 = the policy's best action, no
simulation at design time; DRL-20 = simulate the policy's 20 best actions and keep the best. The policy never sees
fading data; under F and FI it is used as trained.

## Design
- part a: seed 248; cells (paper, ring, core) x M = 100 x E_max 1.5e6; planners C4 (cyc) and cluster patrol; g_a
  {1e8, 1e9}; W_t {2e5, 1e6}; split grid of 10; g_b {1e4, 1e6, 1e8, 1e10}; free space; fleet grids paper 2-8, ring 1-8,
  core {2-8, 10, 12, 14, 16, 18}. 6156 collection runs (3 worlds).
- part b: seed 249; Chicago AoT layout, M = 93, E_max 3.46e6; planners as part a; g_a {1e7, 1e8, 1e9}; W_t {2e5, 1e6};
  g_b {1e6, 1e7, 1e8, 1e10}; free space and urban; fleet 1-9. 3078 collection runs.
- No edge extension of the fleet grids.
Seeds 248 and 249 appear in no CSV of any ref and not in the release asset results_v2.zip (seedscan_t18.txt).

## Procedure
1. python twc/heldout18_fading.py run a|b --procs N; each collection run is post-processed per backhaul
   configuration in its own world (relay with delivery.relay in N, channel_fade.relay_fade in F and FI).
2. python twc/heldout18_fading.py score a|b --procs N -> heldout18{a,b}_score.txt, _choices.csv, _delaymodel.csv.
3. python twc/heldout18_props.py a|b -> heldout18{a,b}_props.txt.
4. Independent recompute: the scores are recomputed on a second machine from the committed runs files.
Methods per design question and world: exhaustive (grid optimum of that world); screen10_eff (Algorithm 2 with the
effective-rate model; simulations in that world); screen10_nom (Algorithm 2 with the nominal model; simulations in
that world); alg1_eff, alg1_nom (Algorithm 1 with each model); optN and screen10_N (the design chosen in world N,
evaluated in F or FI); coordinate descent, random-40, BO-20 (as test 16); DRL-0, DRL-20.

## Verdicts (fixed now; 52 in all)
Per part and planner (12 each, 48 in all):
- G1 F, G1 FI: screen10_eff mean regret <= 0.30%.
- G2 F, G2 FI: screen10_eff mean regret <= coordinate descent mean regret.
- G3 F, G3 FI: screen10_eff mean regret < BO-20 mean regret.
- G4 F, G4 FI: the nominal-world optimum, used in F (FI), has mean regret <= 0.50% and max regret <= 3.0%.
- G5a (world N): screen-10 mean regret <= DRL-20 mean regret.
- G5b (world N): Algorithm 1 mean regret < DRL-0 mean regret.
- P9 (world N): among configurations with q < A (stochastic q, eq. dk), the best split at the fixed fleet K0 is above
  beta_L in >= 95% and below beta_L in <= 2%.
- P6 (world N): beta*(g_b) is quasiconvex in >= 95% of series.
Per part (2 each, 4 in all):
- G6 F, G6 FI: over grid points whose simulated penalty exceeds 5% of J, |log median(predicted/simulated penalty)|
  of the effective-rate model <= that of the nominal model.
Reported without verdict: every method's mean, max and share > 2% in N, F, FI; the change of the optimal fleet size
from F to FI; the delay model's accuracy per world; P9 and P6 in F and FI.
A failed verdict is reported as such; no rerun with other seeds or settings replaces it.

## Known before registration (development probe, SEEN seed 1; dev_t18_score.txt, dev_t18_props.txt)
Core layout, M = 100, W_t = 1e6, g_a {1e8, 1e9}, 8 fleet sizes, 960 collection runs. Fading and interference change
J by a median 0.02-0.07% and by up to +27% at the smallest access bands (interference where the hover fraction is
large). The nominal-world optimum costs at most 0.3% under F or FI; screen-10 finds the optimum in every question;
the optimal fleet is the same under F and FI in all 16 questions; the effective-rate delay model is slightly closer
than the nominal one (median ratio 1.27 against 1.29). 21 of the 22 G verdicts pass on seed 1 (G2 F fails for the
cluster patrol on a tie at 0.00%); P9 and P6 pass.

## Manifest (sha256 of the files as registered; pushed before the run)
See HELDOUT18_MANIFEST.txt.

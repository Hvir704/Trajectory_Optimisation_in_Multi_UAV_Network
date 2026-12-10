# TWC held-out test 16: model-screened simulation against simulation-based search at a matched budget

Registered 2026-12-10 (IST) on branch twc-explore, before any simulation on these seeds. To be run on the Ryzen
(22 processes): part a 25840 runs, part b 22230 runs, plus the registered edge extensions; then scoring with
`--procs 22`.

## Why
Post hoc on the scored data of tests 14 and 15 (DELIVERY_THEORY.md section 10p; baselines_budget.py,
baselines_screen.py; commit b49fe21), with cost counted as the number of distinct (split, fleet size) grid points a
method simulates for one design question:
- Coordinate descent on simulated GS-side age from split 0.7 (29-33 runs) beat Algorithm 1 (rule v6, which uses the
  collection age at all 113-130 grid points) in mean regret: 0.11-0.30% against 0.27-0.58%. Bayesian optimisation with
  40 runs: 0.08-0.25%. Algorithm 1 kept a smaller worst case (4.5-10.1% against 10.2-13.1%).
- Model-screened simulation (defined below), on a random quarter of the design questions: screen-10 (21-23 runs)
  0.02-0.12% mean, maximum 1.9-7.1%, against coordinate descent 0.11-0.26% (maximum 4.8-12.1%) on the same questions;
  screen-5 (16-18 runs) 0.13-1.05%.
The screening procedure was defined after the coordinate-descent result was seen. This test checks it, and the
negative finding about Algorithm 1, on new seeds.

## Design
- Part a: test 14's synthetic design. Planners C4 (cyc), cluster patrol; layouts paper / ring / core, M = 100 / 200,
  inventories 1.5 / 3 MJ, test 14's K grids; g_a {1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4,
  0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e4, 1e6, 1e8, 1e10}; free-space backhaul; full-duplex relay only. Seeds 236-240.
  480 design questions per planner.
- Part b: test 15's Chicago design. Layout real:chicago_aot, M = 93, inventories 3.46 / 6.53 / 12.67 MJ with test 15's
  K grids; g_a {1e7, 1e8, 1e9}; W_t {200 kHz, 1 MHz}; the same beta grid; g_b {1e6, 1e7, 1e8, 1e10}; free-space and
  urban backhaul; full-duplex relay. Seeds 241-245. 720 design questions per planner.
- Seeds 236-245 occur in no CSV blob of any ref (all local and remote branches and tags after `git fetch --all
  --tags`) and in no CSV of the release asset results_v2.zip (seedscan_t16.txt; seedscan.py).
- Registered edge extension as in tests 14 and 15 (at most twice; fleet sizes beyond the grid where the delivered
  optimum sits on a grid edge). The run code's resume key includes the inventory (delivery_runner.done_keys omits it;
  checked harmless in tests 8, 13 and 15: no grid point is missing there).
- Regret of every method is against the optimum over the full simulated grid of that design question.

## Methods (heldout16_baselines.py; cost = distinct grid points simulated per design question)
- exhaustive: every grid point (the reference).
- alg1: Algorithm 1 (split_rule_v6.rule_v6) with the collection age at every grid point; cost = all points.
- anchored: rule v5 (split_rule_v5.rule_v5); cost = the K line at 0.9 plus the K line at its split.
- tvt: split 0.9, fleet by collection age; cost = the K line at 0.9.
- screen-m, m = 5, 10 (primary: screen-10): simulate the K line at split 0.9 (its runs also give GS-side age there);
  model surface at every grid point J_hat(beta, K) = J_c(0.9, K) f_K(0.9) / f_K(beta) + R_hat(beta, K), with
  f_K(beta) = max(1 - h - t_c K (P_f + (P_h - P_f) h) / U, 0.02), h = min(Lambda / (K C_1(beta)), 0.95), t_c twice the
  mean depot distance of the K k-means territory centroids divided by v, and R_hat = split_rule_v5.penalty (corrected
  delay model with n_k) evaluated with J_served = the modelled J_c; simulate the m best points by J_hat not on the 0.9
  line (ties by (J_hat, point)); return the best simulated point. Cost = K line at 0.9 + m.
- coord: coordinate descent from split 0.7: best K on the split's K line, then best split on that K's split line,
  repeated until the point does not change; ties broken towards the smaller value.
- random-40: 40 distinct grid points uniformly at random, best kept; mean regret over 20 draws.
- bo-20, bo-40: Gaussian-process Bayesian optimisation (5 random starts, expected improvement; ARD squared-exponential
  kernel on (split, log K) scaled to [0, 1]; length-scales by marginal likelihood over {0.1, 0.2, 0.4, 0.8}^2; log age
  standardised; nugget 1e-4); mean over 5 draws.
- Random draws use numpy default_rng seeded with the CRC32 of the design question's key.

## Primary verdicts (per part and planner; 6 x 2 x 2 = 24 verdicts)
- S1 screen-10 mean regret <= 0.30%.
- S2 screen-10 mean regret <= coordinate-descent mean regret.
- S3 screen-10 maximum regret < coordinate-descent maximum regret.
- S4 screen-10 mean runs <= 0.8 x coordinate-descent mean runs.
- S5 coordinate-descent mean regret < Algorithm 1 mean regret (registers the negative finding about Algorithm 1).
- S6 screen-10 mean regret < bo-20 mean regret.
Secondary (reported, not verdicts): every method's mean, maximum, share above 2% and runs; per g_b.

## Code check before registration (seen data)
The scoring code was run on seen data: a first version on every 16th / 24th design question of tests 14 / 15
(dry_run_t16a_firstcode.txt, dry_run_t16b_firstcode.txt; 60 questions each; that selection happened to pick one g_b
only), then the registered version on a random 1/96 / 1/144 (dry_run_t16a.txt, dry_run_t16b.txt). Algorithm 1's and
the anchored variant's choices equal the registered tests' choices (heldout14/15_delivery_rule.csv) in every question
checked: 60 of 60 per part with the first version, 10 of 10 per part with the registered version.

## Run (Ryzen)
python twc/heldout16_baselines.py run a --procs 22 ; python twc/heldout16_baselines.py run b --procs 22 ;
python twc/heldout16_baselines.py score a --procs 22 ; python twc/heldout16_baselines.py score b --procs 22.
Outputs heldout16{a,b}_runs.csv, heldout16{a,b}_score.txt, heldout16{a,b}_choices.csv. An independent recompute follows
in the sandbox.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout16_baselines.py | 08ae6a821efe60490d949efb961f559f7f46f34abca851c62a1409a42fb1c48f |
| twc/delivery_runner_real.py | 9c04f4132633a4dd7327e6490b12c49a2949c4fd372a47dfb64936ebbc1a5fde |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/split_rule_v6.py | 5b59ef3d73513002bbd1f4392a1b8de1790a65198e2ddd647f3ca2714af8e8cf |
| twc/split_rule_v5.py | 5dc943f72046dc9dbbffc6e46c1d221f3c5de0defc90020e755c00a08a1efcc4 |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delay_rbm3.py | 937e549b810e4fa16cb72f050e60795b25edf6eddba30af924844bd770e9f904 |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |
| layouts/chicago_aot.json | 0df2760b8264f9406dcdb04e3ec109e130451c8da2c1167e672d2fe22f2a968b |
| layouts/chicago_aot.csv | b81e121e3bea977d0331da1fb09731c2fea52c25f4b55107b6ab99a390547c75 |
Every file but the first is byte-identical to test 15's manifest.

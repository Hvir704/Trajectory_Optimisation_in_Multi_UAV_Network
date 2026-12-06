# TWC held-out tests 14 and 15: rule v6 (collection age at every split) -- test 14 protocol

Registered 2026-12-06 (IST) on branch twc-explore, together with test 15 (HELDOUT15_DELIVERY.md), before any
simulation on these seeds. To be run on the Ryzen (22 processes; 25840 runs, about 2.5 h, as test 12).

## Why
Tests 11-13 left Algorithm 1 (rule v5) 1.2-3.0% from the grid optimum. Post hoc (diag_jc_monotone.txt, test 11):
the simulated objective is unimodal within 2% in only 75% of configurations, and 194 of the 242 exceptions come from
the planner's collection age, which is not monotone in the split on the paper and ring layouts; the anchored model
J0 f(0.9)/f(beta) cannot follow it, and there the rule's regret doubles. Rule v6 (split_rule_v6.py) keeps v5's delay
model but chooses split and fleet size jointly from the collection age itself: argmin over candidate (beta, K) of
J_c(beta, K) + R_hat(beta, K). Its extra input is the collection-age procedure at every candidate split (once per
split instead of once), and it no longer relies on the 1/f scaling or on separability.
Development on seen data. First version (split step at the collection-optimal K, then v5's fleet step;
dev_v6_rule_t12/t13.txt, every 2nd case): test 12 v5 -> v6 C4 1.98 -> 0.51%, cluster patrol 1.29 -> 0.66%; test 13
3.18 -> 0.87%, 1.43 -> 0.35%. Its code dry run on seen seed 216 (dry_run_t12s216_v6split.txt) failed U2, U3, U4 for
the cluster patrol, mostly at g_b = 1e4 (0.32 -> 1.47%); on seed 221 of test 13 (dry_run_t13s221_v6split.txt) all
passed. The bars below were written for that first version and are kept unchanged. Joint version (this rule;
dev_v6j_rule_t12/t13.txt, every 4th case): test 12 C4 0.40% (max 5.2), cluster patrol 0.19% (max 3.9), at g_b = 1e4
0.50% / 0.19%; test 13 0.87% / 0.37%. The registered code was dry-run again on seeds 216 and 221 (seen;
dry_run_t12s216_v6.txt, dry_run_t13s221_v6.txt) to check it; those outputs were seen before registration.

## Design (test 12's, new seeds)
- Planners C4 (cyc), cluster patrol; layouts paper / ring / core, M = 100 / 200 as tests 4-12; K grids as test 12;
  registered edge extension (at most twice).
- g_a {1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e4, 1e6, 1e8,
  1e10}; free space; full- and half-duplex relay rows (delivery_runner_hd.py).
- Seeds 226-230: in no CSV blob of any branch (scan of all refs, 6 Dec); the main chat uses 100-155.
- 480 instance-configs per planner (the score file reports the count). Regret against the 10-point grid optimum.

## Primary verdicts (per planner)
- U1 v6 mean regret <= 1.5%.
- U2 mean(v5 - v6) >= 0.5 points.
- U3 mean(v5 - v6) at g_b <= 1e6 >= -0.5 points (no material loss where the backhaul is weak).
- U4 maximum regret of v6 below that of v5.
- U5 half duplex: v6 mean regret <= 2.5% against the half-duplex optimum.
- U6 TVT-style design mean regret >= 10%.
12 verdicts.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout14_delivery.py | a7b4152f962bccc7807820b16c1f6bbcd10c356d852dd195057e5028487440db |
| twc/delivery_runner_hd.py | ae42c80c6bbc650ebc43e580c82f67df045ffb747c69ff86445886c7de985000 |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery_hd.py | 4274c81ed380a56db53a6c413341c835ddb4e6da883032fe0da89c0512742347 |
| twc/split_rule_v6.py | 5b59ef3d73513002bbd1f4392a1b8de1790a65198e2ddd647f3ca2714af8e8cf |
| twc/split_rule_v5.py | 5dc943f72046dc9dbbffc6e46c1d221f3c5de0defc90020e755c00a08a1efcc4 |
| twc/delay_rbm3.py | 937e549b810e4fa16cb72f050e60795b25edf6eddba30af924844bd770e9f904 |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

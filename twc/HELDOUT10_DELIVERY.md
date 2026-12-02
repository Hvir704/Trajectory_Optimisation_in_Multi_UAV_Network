# TWC held-out test 10: split rule v3 (delivery-aware fleet size) against v2

Registered 2026-12-02 (IST) on branch twc-explore before any simulation on these seeds. To be run on the Ryzen (22
processes; 14960 runs, about 1-1.5 h).

## Why
Test 9 (verify_heldout9.txt) confirmed Corollary 1's weak-backhaul branch and that separability degrades there
(+4.6-5.4% at g_b = 1e4); rule v2, which sizes the fleet for collection age at its split, failed its 3% bar (+3.6% /
+4.0%), mostly through that fleet-size step. v3 (twc/split_rule_v3.py) keeps v2's split and takes the fleet size that
minimises the simulated collection age at beta_A plus the modelled RBM delivery penalty at each K. On seen data
(dev_kdel_rule.txt; the scorer below reproduces it on test-9 data): test 9 v2 +3.60% / +3.96% -> v3 +1.49% / +0.78%
(max 35 -> 18%, 28 -> 12%); test 7 (every 4th configuration) +1.44% / +1.55% -> +1.23% / +1.27%.

## Design
- Planners C4 (cyc), cluster patrol; cells and K grids as tests 4-7; registered edge extension (at most twice).
- g_a {1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.35, 0.5, 0.7, 0.9}; g_b {1e4, 1e6, 1e8, 1e10}; free space.
- Seeds 206-210: in no CSV blob of any branch (scan of 251 blobs, 2 Dec); the main chat's tests use 100-155.
- 14960 simulations (22 access rates); 6 x 5 x 2 x 2 x 4 = 480 instance-configs per planner.

## Primary verdicts (per planner)
- X1 v3 mean regret <= 2.5%.
- X2 mean(v2 - v3) over configurations with g_b <= 1e6 >= 1.0 point.
- X3 mean(v2 - v3) over configurations with g_b >= 1e8 >= -0.3 points (no material loss where separability holds).
- X4 maximum regret of v3 below that of v2.
8 verdicts. Secondary: TVT-style and separability regret, per-g_b means, heldout10_delivery_rule.csv (K_A of v2 and
K_D of v3).

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout10_delivery.py | e4916fdec94d0dcc1730c51307983a7c229e1dc38fe276b4b5b6dab3bf7f17a6 |
| twc/split_rule_v3.py | 1a1e6e94063c125d5213cbc710e04ee2ba138796f140529f3c4cb16f4747b081 |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

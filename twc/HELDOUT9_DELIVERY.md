# TWC held-out test 9: the weak-backhaul branch of Corollary 1

Registered 2026-12-02 (IST) on branch twc-explore before any simulation on these seeds. To be run on the Ryzen (22
processes; 7480 runs, about 30-50 min).

## Question
Corollary 1 (DELIVERY_THEORY 10c; paper Cor. 1) says that as the backhaul budget g_b -> 0 the delivery penalty tends
to the carry term and stops depending on the split, so the optimal split returns to the access-heavy end; tests 3-8
only covered g_b >= 1e7, where beta* rises with g_b. The carry law also predicts that where delivery is slow the
delivered-age optimum needs more UAVs, so separability should degrade at the weak end. Model prediction before any run
(split_rule_v2 on test-7 fields at g_a 1e9, the fields' simulated K0, no new simulation): mean beta_A 0.86 / 0.73 / 0.64
/ 0.53 at g_b 1e4 / 1e5 / 1e6 / 1e7 (W_t 200 kHz) and 0.80 / 0.68 / 0.55 / 0.57 (1 MHz).
Smoke test of the pipeline (seed 1, cluster patrol, paper M100, K 3-5, W_t 200 kHz): beta* 0.9 at 1e4-1e6, 0.5 at 1e7.

## Design
- Planners C4 (cyc) and cluster patrol; cells and K grids as tests 4-7; registered edge extension (at most twice).
- g_a = 1e9 Hz; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.35, 0.5, 0.7, 0.9}; g_b at 1 km {1e4, 1e5, 1e6, 1e7} Hz;
  free-space backhaul.
- Seeds 201-205: in no CSV blob of any branch (scan of 251 blobs, 2 Dec); the main chat's tests use 100-155.
- 7480 simulations (11 access rates); instance-configs per planner 6 cells x 5 seeds x 2 W_t x 4 g_b = 240.

## Primary verdicts (per planner, pooled over cells, seeds and W_t)
- W1 mean beta* at g_b = 1e4 minus mean beta* at g_b = 1e7 >= +0.10 (the access-heavy end returns).
- W2 TVT-style regret (beta = 0.9, K by collection age) at g_b = 1e4 <= half of that at g_b = 1e7.
- W3 separability regret at g_b = 1e4 > at g_b = 1e7 (strict).
- W4 split rule v2 mean regret over the whole test <= 3%.
8 verdicts. Secondary: per (g_b, W_t) means of beta*, rule, TVT-style and separability regret; heldout9_delivery_rule.csv.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout9_delivery.py | 57a1a5f38d6e88614cfe06cccd6263b7e641256e33c3f28409dabf76ec21204f |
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

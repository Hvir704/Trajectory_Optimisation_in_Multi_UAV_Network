# TWC held-out test 13: rule v5 on the measured Chicago layout, free-space and urban backhaul

Registered 2026-12-05 (IST) on branch twc-explore before any simulation on these seeds. To be run on the Ryzen
(22 processes; 22230 runs plus the edge extension; test 8, the same layout with 14040 runs, took 25 min).

## Why
Test 12 is rule v5's only held-out evidence, and it reused test 11's cells: synthetic layouts, free-space backhaul.
v5 was developed on tests 9-11 (same layout families, free space). Test 13 checks that it transfers to the measured
93-node Chicago layout (test 8's cells, inventories and K grids) and to the urban (Al-Hourani) backhaul, neither of
which v5 has seen, on a 10-point split grid and over g_b {1e6, 1e7, 1e8, 1e10} Hz.
The bars below were written before the code was dry-run on seen data (test 8, seed 186 only, test 8's 6-point grid
and g_b; output dry_run_t8_score.txt, committed with this protocol). The dry run checks the code, not the bars.

## Design
- Planners C4 (cyc), cluster patrol. Layout real:chicago_aot, M = 93, inventories 3.46 / 6.53 / 12.67 MJ with test 8's
  K grids; registered edge extension (at most twice).
- g_a {1e7, 1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e6, 1e7,
  1e8, 1e10}; backhaul free space and urban. Full-duplex relay (delivery_runner_real.py, as test 8).
- Seeds 221-225: in no CSV blob of any branch (scan of all refs, 5 Dec); the main chat's tests use 100-155.
- 1440 instance-configs per planner. Regret against the 10-point grid optimum.

## Primary verdicts (per planner)
- W1 v5 mean regret <= 3.0% (test 8's bar for v2).
- W2 mean(v2 - v5) >= -0.3 points (v5 no worse than the closed-form rule overall).
- W3 mean(v2 - v5) on urban backhaul >= -0.3 points.
- W4 mean(v4 - v5) >= -0.2 points (the transmitter-count change costs nothing here).
- W5 maximum regret of v5 below that of v2.
- W6 TVT-style design (beta = 0.9, fleet for collection age) mean regret >= 10%.
12 verdicts.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout13_delivery.py | 9891b79e429ee8c24585aa1cbfe23c679bffda73431d84a69659b1a6d812a2ec |
| twc/split_rule_v5.py | 5dc943f72046dc9dbbffc6e46c1d221f3c5de0defc90020e755c00a08a1efcc4 |
| twc/delay_rbm3.py | 937e549b810e4fa16cb72f050e60795b25edf6eddba30af924844bd770e9f904 |
| twc/split_rule_v4.py | 0ab1b085bf34809771a52622a10575fb97037973e23f7626949c567dc0ea41e9 |
| twc/delay_rbm2.py | aa98a36797806c3d7af2c62b76b0ea7d5ce328ca09668859e98d391fb887de8b |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delivery_runner_real.py | 9c04f4132633a4dd7327e6490b12c49a2949c4fd372a47dfb64936ebbc1a5fde |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |
| layouts/chicago_aot.json | 0df2760b8264f9406dcdb04e3ec109e130451c8da2c1167e672d2fe22f2a968b |
| layouts/chicago_aot.csv | b81e121e3bea977d0331da1fb09731c2fea52c25f4b55107b6ab99a390547c75 |

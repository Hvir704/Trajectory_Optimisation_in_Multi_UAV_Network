# TWC held-out test 15: rule v6 on the measured Chicago layout (registered with test 14)

Registered 2026-12-06 (IST) on branch twc-explore, together with test 14 (HELDOUT14_DELIVERY.md, which gives the
motivation and the seen-data results), before any simulation on these seeds. Ryzen; 22230 runs plus the edge
extension (test 13, the same design, took about 1 h).

## Design (test 13's, new seeds)
- Planners C4 (cyc), cluster patrol. Layout real:chicago_aot, M = 93, inventories 3.46 / 6.53 / 12.67 MJ with test 8's
  K grids; registered edge extension (at most twice).
- g_a {1e7, 1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e6, 1e7,
  1e8, 1e10}; free space and urban backhaul; full-duplex relay (delivery_runner_real.py).
- Seeds 231-235: in no CSV blob of any branch (scan of all refs, 6 Dec).
- 3 inventories x 5 seeds x 3 g_a x 2 W_t x 4 g_b x 2 backhaul models = 720 instance-configs per planner.

## Primary verdicts (per planner)
- V1 v6 mean regret <= 2.0%.
- V2 mean(v5 - v6) >= 0.5 points.
- V3 mean(v5 - v6) on urban backhaul >= 0.3 points.
- V4 mean(v5 - v6) at g_b <= 1e7 >= 0 (test 13's weak spot for C4).
- V5 maximum regret of v6 below that of v5.
- V6 TVT-style design mean regret >= 10%.
12 verdicts.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout15_delivery.py | 5d1596c38a4e982916c3f8e382899aef9a0409c2773336cdfcfd09bb8b8db1ae |
| twc/delivery_runner_real.py | 9c04f4132633a4dd7327e6490b12c49a2949c4fd372a47dfb64936ebbc1a5fde |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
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
| layouts/chicago_aot.json | 0df2760b8264f9406dcdb04e3ec109e130451c8da2c1167e672d2fe22f2a968b |
| layouts/chicago_aot.csv | b81e121e3bea977d0331da1fb09731c2fea52c25f4b55107b6ab99a390547c75 |

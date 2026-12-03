# TWC held-out test 11: rule v4 (corrected delay model), 10-point split grid, half duplex

Registered 2026-12-03 (IST) on branch twc-explore before any simulation on these seeds. To be run on the Ryzen (22
processes; 25840 runs, about 2-2.5 h).

## Why
Test 10: rule v3 (delivery-aware fleet size with the RBM delay of delay_rbm.py) failed two C4 verdicts because the
delay model overpredicted the penalty on the core layout at weak backhaul. Diagnosis on seen data (diag_rate_variants,
diag_dwell, diag_tour): averaging the backhaul rate differently does not fix it (negative); two terms the model left
out do: the upload time b/C1 (a sample is fresh at arrival but enters the backhaul queue at upload end) and the sortie
length (C4 lands when its tour is done: sorties on core are 45-61% of U/(K P_bar)). Model error, mean |log(model/sim)|:
0.595 -> 0.302; share within x1.5: 50% -> 74%. Rule v4 (twc/split_rule_v4.py) uses the corrected model
(delay_rbm2, rate "split", dwell, tour) in both steps. Seen data (dev_v4_rule.txt): test 10 (every 3rd configuration)
C4 v2 +2.50% / v3 +1.86% / v4 +1.62% (max 29 / 32 / 17%), cluster patrol +1.81 / +1.20 / +1.15% (max 23 / 24 / 11%);
test 9 (every 2nd) v4 +1.72% / +0.87% vs v2 +4.16% / +4.29%.
Also answered: (a) granularity of the split grid (tests 3-10 used 6 values), (b) half duplex (a UAV does not transmit
while receiving an upload; delivery_hd.relay_hd; on probe-7 traces at 2 Mb/s it costs 0.01-1.5%).

## Design
- Planners C4 (cyc), cluster patrol; cells and K grids as tests 4-10; registered edge extension (at most twice).
- g_a {1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e4, 1e6, 1e8,
  1e10}; free space. Every run writes a full-duplex and a half-duplex relay row (delivery_runner_hd.py; its full-duplex
  rows reproduce delivery_runner.py bit for bit, checked).
- Seeds 211-215: in no CSV blob of any branch (scan 3 Dec); the main chat's tests use 100-155.
- 25840 simulations (38 access rates); 480 instance-configs per planner.
- Both rules choose from the 10-point grid; regret against the 10-point grid optimum.

## Primary verdicts (per planner)
- Y1 v4 mean regret <= 2.5%.
- Y2 mean(v2 - v4) at g_b <= 1e6 >= 1.0 point.
- Y3 mean(v2 - v4) at g_b >= 1e8 >= -0.3 points.
- Y4 maximum regret of v4 below that of v2.
- Y5 the 6-point grid's optimum exceeds the 10-point optimum by <= 2% on average.
- Y6 half duplex (against the half-duplex optimum): TVT-style regret >= 10% and v4 (designed for full duplex) <= 3%.
12 verdicts.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout11_delivery.py | 354bd63a4ce0cabb5eeed921488a93341efa870e240095bcfd518bb74fc9d610 |
| twc/split_rule_v4.py | 0ab1b085bf34809771a52622a10575fb97037973e23f7626949c567dc0ea41e9 |
| twc/delay_rbm2.py | aa98a36797806c3d7af2c62b76b0ea7d5ce328ca09668859e98d391fb887de8b |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delivery_runner_hd.py | ae42c80c6bbc650ebc43e580c82f67df045ffb747c69ff86445886c7de985000 |
| twc/delivery_runner_real.py | 9c04f4132633a4dd7327e6490b12c49a2949c4fd372a47dfb64936ebbc1a5fde |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery_hd.py | 4274c81ed380a56db53a6c413341c835ddb4e6da883032fe0da89c0512742347 |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

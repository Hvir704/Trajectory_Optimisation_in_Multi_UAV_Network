# TWC held-out test 7: closed-form split rule v2 against fixed splits, across link budgets

Registered 2026-12-01 (IST) on branch twc-explore before any simulation on these seeds. Exploratory (TWC/TCOM work),
not part of the TVT paper. To be run on the Ryzen (22 processes, about 2.5 h).

## Why this test
Post hoc on all held-out data of tests 3-6 (baseline_splits.txt), a fixed equal split (beta = 0.5) was nearly as good
as our rules (+2.9% vs +2.7% / +2.3%), because those tests held the sensor link budget at g_a = 1e9 and the backhaul at
g_b = 1e7-1e8, which kept beta* in 0.35-0.7. Probe 9 (seen seeds 1-2; analyse_probe9.txt) widened the link budgets
(g_a 1e7-1e9, g_b 1e7-1e10): beta* moves from 0.35-0.5 to 0.7-0.9, no fixed split is best everywhere (best fixed there
0.7, +3.3%; fixed 0.5 +5.5%), and the closed-form rule gets +1.8-1.9%. Test 7 asks, on new seeds, whether the rule
beats the fixed splits across this range. The comparison against fixed 0.7 is with the best fixed split chosen in
hindsight on probe 9, the strongest fixed competitor available.

## The rule (twc/split_rule_v2.py; developed on seen data, tests 3-6 and probe 9)
As split_rule.py (test 6), with two changes: the backhaul delay is the continuous finite-horizon reflected-Brownian-
motion model (twc/delay_rbm.py; no fitted constant; reduces to the fluid law and the M/D/1 sojourn in its limits) and
the sensor link budget g_a is a parameter. Inputs from simulation: only K0 and J0, the collection-age optimum and its
value at beta = 0.9. K is then the collection-age optimum at beta_A. split_rule_v2.py reproduces the development code's
choice in 48 of 48 sampled probe-9 configurations; the scorer reproduces the per-planner probe-9 numbers (dry run).

## Design
- Planners: C4 (cyc), cluster patrol. Cells and K grids as tests 4-6. W_t {200 kHz, 1 MHz}; beta grid {0.1, 0.2,
  0.35, 0.5, 0.7, 0.9}; sensor link budget g_a {1e7, 1e8, 1e9}; backhaul g_b at 1 km {1e7, 1e8, 1e9, 1e10};
  backhaul environment free space and Al-Hourani urban (urban not used in probe 9).
- Seeds 181-185: in no CSV blob of any branch (scan of 247 blobs, 172 with a seed column, 1 Dec ~22:45 IST); the
  main chat's tests use 100-155.
- 22440 simulations (33 access rates); registered edge extension as tests 4-6 (at most twice).
- Instance-configs per planner: 6 cells x 5 seeds x 3 g_a x 2 W_t x 4 g_b x 2 environments = 1440.

## Primary verdicts (per planner, pooled over all configurations; regret against the simulated grid optimum)
- V1 split rule v2 (beta_A, K by collection age) mean regret <= 3%.
- V2 mean(fixed 0.5 - rule) >= 2.0 points (paired; both with K by collection age at their split).
- V3 mean(fixed 0.7 - rule) >= 0.5 points.
- V4 maximum regret of the rule below the maxima of both fixed splits.
- V5 TVT-style design (beta = 0.9, K by collection age) mean regret >= 10%.
- V6 separability (beta*, K by collection age) mean regret <= 2%.
12 verdicts. Bars set from probe 9 (seen): rule +2.0% / +1.6%; fixed 0.5 minus rule 3.70 / 3.77 points; fixed 0.7
minus rule 1.14 / 1.82 points (C4 / cluster patrol). Secondary: per-environment means, maxima, beta_A = beta* rate, the
per-config table heldout7_delivery_rule.csv. Incomplete configurations are listed in the score file and excluded.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout7_delivery.py | dac2c9075ec03e7d2b8fc33bfe9f62ccb5b6a9f379b29e8c30a6c4b5e8935430 |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | b6f740448fe2c8a2fb69c41fc03cc35289d06f9ff76495a5fba0ba6a0b73c648 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

Shared files (runner, delivery, simulator, planners, theory_v35/v3) are unchanged since test 6's registration (959471c).

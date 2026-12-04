# TWC held-out test 12: rule v5 (transmitter count seen while transmitting)

Registered 2026-12-04 (IST) on branch twc-explore before any simulation on these seeds. To be run on the Ryzen
(22 processes; 25840 runs, about 2-2.5 h, as test 11).

## Why
Test 11: rule v4 failed Y3 for both planners (0.55 / 0.50 points worse than v2 at g_b >= 1e8) and C4's Y1 (2.68%).
Post hoc (diag_t11_strong.txt) the loss was in the split step: both rules over-allocate access at strong backhaul.
Diagnosis on seen data (diag_anchor.txt, test 11 at the reference fleet K0): replacing either the modelled collection
age or the modelled penalty by the simulated one cuts the split error at strong backhaul from 2.92% to 1.17% / 1.25%;
the anchor's collection age is within 6% of simulation at splits >= 0.35 (median), while the penalty model
underpredicts the simulated penalty at strong backhaul (median model/sim 0.54-0.88 by split; 1.03-1.11 at weak).
Negative result: the simulator's 2 s backhaul step is not the cause; dt 2 -> 0.25 s changes the penalty by < 0.1
point (probe_dt.txt). Mechanism found: delay_rbm2 evaluates every territory's rate with the overall time-average
number of transmitters n = sum_j min(1, rho_j). A territory that transmits shares the band with the others that
transmit at that moment, n_k = 1 + sum_{j != k} min(1, rho_j). Below saturation n_k > n (the territory's own idle
time no longer dilutes the count); at saturation they coincide. delay_rbm3.relay_term_rbm3(ncond=True) uses n_k
(fixed point per territory); with ncond=False it equals delay_rbm2 exactly (checked). Model error at strong backhaul
(dev_v5_model.txt, every 2nd configuration of test 11): mean |log(model/sim)| 0.539 -> 0.344, within x1.5 47% -> 69%,
split error at K0 3.58% -> 2.22%, split bias beta - beta* +0.069 -> +0.026; unchanged at weak backhaul. A larger
chunk variance (cv2) did not help (same file). Rule v5 = rule v4 with ncond=True in both steps (split_rule_v5.py).
Seen-data rule results (dev_v5_rule_t9/t10/t11.txt; every 2nd (instance, g_a, W_t), all g_b): mean regret v4 -> v5
test 11 C4 2.35 -> 1.77%, cluster patrol 2.08 -> 1.45%; test 10 1.83 -> 1.76%, 1.03 -> 0.79%; test 9 1.30 -> 1.28%,
1.04 -> 0.85%. At g_b >= 1e8 the gain is 0.16 (test 10, C4) to 1.17 points (test 11); test 10 C4 at 1e10 lost
0.29 points and its paper layout 0.37 points.
The bars below were written before scoring test-11 data with this script (a dry run to check the code; output
dry_run_t11_score.txt, committed with this protocol).

## Design (as test 11 except the seeds and the rule)
- Planners C4 (cyc), cluster patrol; cells and K grids as tests 4-11; registered edge extension (at most twice).
- g_a {1e8, 1e9}; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}; g_b {1e4, 1e6, 1e8,
  1e10}; free space; full- and half-duplex relay rows (delivery_runner_hd.py).
- Seeds 216-220: in no CSV blob of any branch (scan of 257 blobs, 4 Dec); the main chat's tests use 100-155.
- 25840 simulations (38 access rates); 480 instance-configs per planner. Regret against the 10-point grid optimum.

## Primary verdicts (per planner)
- Z1 v5 mean regret <= 2.5%.
- Z2 mean(v4 - v5) at g_b >= 1e8 >= 0.3 points (the change helps where it was aimed).
- Z3 mean(v4 - v5) at g_b <= 1e6 >= -0.2 points (no loss where the backhaul saturates).
- Z4 mean(v2 - v5) at g_b >= 1e8 >= -0.3 points (test 11's Y3 bar, now for v5).
- Z5 maximum regret of v5 below that of v2.
- Z6 half duplex: v5 (designed for full duplex) mean regret <= 3% against the half-duplex optimum.
12 verdicts.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout12_delivery.py | f6f2846dd43382a65c36246365e9ecca8195c26f0d3cef73c135699e0fa6323c |
| twc/split_rule_v5.py | 5dc943f72046dc9dbbffc6e46c1d221f3c5de0defc90020e755c00a08a1efcc4 |
| twc/delay_rbm3.py | 937e549b810e4fa16cb72f050e60795b25edf6eddba30af924844bd770e9f904 |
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

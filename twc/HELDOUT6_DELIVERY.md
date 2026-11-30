# TWC held-out test 6: analytical split rule, suburban and dense-urban backhaul

Registered 2026-11-30 (IST) on branch twc-explore before any simulation on these seeds. Exploratory (TWC/TCOM
feasibility), not part of the TVT paper. Runs in the sandbox (2 processes, about 8 h); the Ryzen is busy with the
SA part of test 5.

## Question
Tests 3-5 showed that the access/backhaul split matters (TVT-style beta = 0.9 costs 18-20% destination age) and
that a surrogate-based split (D2) recovers it to within 2-4%. D2 needs the full collection-age surrogate at every
beta. Test 6 asks whether a closed-form rule that needs only the TVT procedure at beta = 0.9 does as well.

## The rule (frozen in twc/split_rule.py; developed on seen data, tests 3-5, twc/dev_anchor_rule.py JC_MODEL=energy)
Given K0, J0 = simulated collection-age optimum and its value at beta = 0.9 (the TVT procedure):
- h(beta) = min(Lambda / (K0 C1(beta)), 0.95), Lambda = M lambda (total offered bits per second).
- f(beta) = max(1 - h - t_c K0 (Pf + (Ph - Pf) h) / U, 0.02): productive fraction (TVT Cor. cor:pbar) with hover
  fraction h; t_c = 2 x mean depot distance of the k-means territory centroids at K0, divided by v.
- J_c(beta) = J0 f(0.9) / f(beta).
- R(beta) = surrogate_delivery.relay_term(p, F, K0, C1(beta), 1, J_c(beta), (1 - beta) W_t, gb, env): fluid relay
  delay with the n_eff fixed point and the M/D/1 chunk term.
- beta_A = argmin over {0.1, 0.2, 0.35, 0.5, 0.7, 0.9} of J_c(beta) + R(beta); K = simulated collection-age optimum
  at beta_A.
On seen data: mean regret +2.5% to +3.4% per planner and test (D2: +1.7% to +3.5%); beta_A equals beta* in 38-48%.
split_rule.py reproduces dev_anchor_rule.py's choice in all 480 test-4/5 configurations (checked before
registration); heldout6_delivery.py score reproduces the test-5 C4 and cluster-patrol numbers on the test-5 data.

## Changes from test 5 (twc/HELDOUT5_DELIVERY.md)
- Backhaul environments: Al-Hourani suburban and dense urban (delivery.snr_b env "suburban", "dense"), both in
  every run (relay post-processing is about 0.1 s per backhaul). Neither was used in tests 3-5 or in development.
- Planners: C4 (cyc) and cluster patrol. No SA.
- Seeds 126, 127, 128, 129, 150: in no CSV blob of any branch (scan of 206 blobs, 140 with a seed column), and
  outside the main chat's ranges (130-137, 140-147).
- Same cells, K grids, W_t {200 kHz, 1 MHz}, gb {1e7, 1e8}, beta grid, edge extension (per planner and instance, at
  most twice), runner (twc/delivery_runner.py) and surrogate (D2/D3 predictions in heldout6_delivery_predictions.csv).
- Configurations per planner: 6 cells x 5 seeds x 2 W_t x 2 gb x 2 environments = 240.

## Primary verdicts (per planner, pooled over both environments)
- A  analytical rule (beta_A, K by simulated collection age): mean regret <= 4%.
- Q1 TVT-style design (beta = 0.9, K0) mean regret >= 10%.
- Q2 beta* strictly inside (0.1, 0.9) in >= 75%.
- Q3 D2 (surrogate beta_hat, K by simulated collection age) mean regret <= 4%.
- Q4 D3 (surrogate beta_hat, K_hat) mean regret <= 8%.
- Q5 separability (beta*, K by simulated collection age at beta*) mean regret <= 2%.
12 verdicts. Secondary: maxima, per-environment means, beta_A = beta* rate, mean(A - D2), the per-config
beta_A/K_A table (heldout6_delivery_analytic.csv). Configurations with an incomplete beta grid or an unsimulated
(beta_hat, K_hat) are listed in the score file and excluded, as in test 5.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout6_delivery_predictions.csv | 6ed95ec31cf20854c8d5145c81ece0e7ddc353b190c1bc9a3b5579799a332bae |
| twc/heldout6_delivery_surface.csv | 8eaf677fcfd4949533852af0507dc22c07d2b05cc3abc9d6a0a40ccd9cd1cbd5 |
| twc/heldout6_delivery.py | 403478f2096678223ac4176b9d2edffb5a990a8ead5894fe9a5b97975df9b698 |
| twc/split_rule.py | 4238cb7c62573e4a3db9654999a245887b4fd19ce38a33d49c7e550372299477 |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/surrogate_delivery.py | 652a9a6e5b2ae3e831461e91a3e0a65a034a4e86e4a1e8fa6b1650f507959572 |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/surrogate_c4_ovf.py | d82dabe9402f96abb1bddfc366aa8007c0ed805027f97c9ed8246014ef13f18c |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | b6f740448fe2c8a2fb69c41fc03cc35289d06f9ff76495a5fba0ba6a0b73c648 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

Shared files (runner, surrogates, delivery, simulator, planners) are byte-identical to test 5's manifest.

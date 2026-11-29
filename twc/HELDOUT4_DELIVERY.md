# TWC held-out test 4: band split and fleet size under age at the ground station -- two planners, K-robust rule

Registered 2026-11-29 (IST) on branch twc-explore, before any simulation on these seeds. Exploratory (TWC/TCOM
feasibility), not part of the TVT paper.

## Changes from test 3 (twc/HELDOUT3_DELIVERY.md; all five verdicts passed for C4)
- Second planner: the cluster patrol (rr_planner.build_cluster_planner; fixed k-means territories, cyclic), alongside C4.
- New seeds 115-119 (scanned: in no CSV blob of any branch nor in the working tree).
- K-robust design D2 registered as a verdict: beta_hat from the surrogate, K by the simulated collection-age optimum at
  beta_hat (what TVT-style sizing -- the rule plus a local check -- would deliver once the split is set). In test 3
  this was post hoc: +2.5% mean.
- core M100 grid widened to 2-18 (test 3 extended to 18 at its edge). All other settings as test 3: cells, Wt in
  {200 kHz, 1 MHz}, gb in {1e7, 1e8}, beta in {0.1, 0.2, 0.35, 0.5, 0.7, 0.9}, link budget, backhaul model, objective.
- Simulations grouped by access rate C1 (the two configs sharing C1 = 1.3288 Mb/s are simulated once, with both
  backhaul sets computed post hoc).
- Surrogate: identical code (surrogate_delivery.py, surrogate_c4_ovf.py with planner = cluster_patrol or cyc).
- Edge extension as test 3 (per planner and instance; at most twice).

## Primary verdicts, per planner (pooled over its 120 instance-configs; 10 verdicts)
- Q1 effect: TVT-style design (beta = 0.9, K = simulated collection-age optimum at 0.9) mean regret >= 10%.
- Q2 interior split: beta* strictly inside (0.1, 0.9) in >= 75%.
- Q3 K-robust rule D2: mean regret <= 4%.
- Q4 surrogate design D3 (beta_hat, K_hat): mean regret <= 8%.
- Q5 separability (beta*, K by simulated collection age at beta*): mean regret <= 2%.
Secondary: maxima, per-cell means.

## Manifest (sha256)
| file | sha256 |
|---|---|
| twc/heldout4_delivery_predictions.csv | 4c6087a7863c4960a91f961ffdcd5b7b7858b0cf1e2c6ca7b730943d9aaa8702 |
| twc/heldout4_delivery_surface.csv | e0b2dbec6c2c54346932ea0db8c846d9ada60d12c88fc7af292d4042ffc77569 |
| twc/heldout4_delivery.py | a6e199c9c0412f23dc83936845dd55a058763d9f1ef6bf4fee47dd687b2c1ca2 |
| twc/heldout3_delivery.py | ff70ff0a3be4bb773e33533cfaa8f892f41dcb99f4085ee3e207898810935c7e |
| twc/surrogate_delivery.py | dc435f6cd090f9109efa2d5c10e6b49c1648291c63b389f213cec526df964ec9 |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/probe7_sim.py (adds --planner; default unchanged) | 0466aae5331e4a49a44f4ef4e299c1b2cd64ec71db27e283fcaf6c86c8bc30b8 |
| twc/surrogate_c4_ovf.py | d82dabe9402f96abb1bddfc366aa8007c0ed805027f97c9ed8246014ef13f18c |
| twc/theory_v35.py (TWC copy) | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| dyn_env.py | b6f740448fe2c8a2fb69c41fc03cc35289d06f9ff76495a5fba0ba6a0b73c648 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |

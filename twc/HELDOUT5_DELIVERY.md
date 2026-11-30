# TWC held-out test 5: urban backhaul, three planners, transfer of the split rule to SA

Registered 2026-11-30 (IST) on branch twc-explore before any simulation on these seeds. Exploratory (TWC/TCOM
feasibility), not part of the TVT paper. Runs on the user's Ryzen 9 9900X (Windows); spawn-safe runner.

## Changes from test 4 (twc/HELDOUT4_DELIVERY.md; ten of ten verdicts passed)
- Backhaul channel: Al-Hourani urban expected excess loss on the UAV-to-ground-station link (delivery.snr_b env
  "urban": elevation from a 10 m mast to the UAV at 100 m, excess relative to the 1 km LoS reference). Tests 3-4 used
  free space. Everything else in the link budget unchanged (gb in {1e7, 1e8} Hz at 1 km).
- Third planner: SA (the TVT paper's annealer, iters 1200), a shared-field planner. SA has no collection-age
  surrogate here: its split is C4's beta_hat for the same instance and band (transfer test); its K is the simulated
  collection-age optimum at that beta (the TVT procedure). Core M200 is excluded for SA (K up to 32 at ~4-5 min per
  run); C4 and the cluster patrol keep all six cells.
- New seeds 120, 121, 122, 124, 125 (123 is in kstar_out/eval_table_split.csv from an old experiment, so skipped;
  the others appear in no CSV blob of any branch).
- New runner twc/delivery_runner.py: each job carries planner, cell, K, seed, C1 and its backhaul set explicitly
  (Windows spawn); one pool over all jobs; resumable. Reproduces probe7b rows exactly (smoke test, seed 1).
- surrogate_delivery.relay_term gained an env argument (default "fs", unchanged for tests 3-4).
- Edge extension as before (per planner and instance; at most twice).

## Primary verdicts (per planner, pooled over its instance-configs: C4 and cluster patrol 120 each, SA 100)
- Q1 effect: TVT-style design (beta = 0.9, K = simulated collection-age optimum at 0.9) mean regret >= 10%.
- Q2 interior split: beta* strictly inside (0.1, 0.9) in >= 75%.
- Q3 K-robust rule D2: beta_hat (SA: C4's), K = simulated collection-age optimum at beta_hat; mean regret <= 4%.
- Q4 surrogate design D3 (C4 and cluster patrol only): mean regret <= 8%.
- Q5 separability (beta*, K = simulated collection-age optimum at beta*): mean regret <= 2%.
14 verdicts in total. Secondary: maxima, per-cell means.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout5_delivery_predictions.csv | b28804db1db7eaddbed1f33ae04460c0b006151d09aae3a7706cc84bce52d409 |
| twc/heldout5_delivery_surface.csv | d6d288a41835bf92426524f909e3f447c7cb4a67afec5b20daf6ee72341dd87c |
| twc/heldout5_delivery.py | 6e95750ba950c7a3b31ab368d3be0db2e882b38b81762d58b21b48f74da57eed |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/surrogate_delivery.py | 652a9a6e5b2ae3e831461e91a3e0a65a034a4e86e4a1e8fa6b1650f507959572 |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/surrogate_c4_ovf.py | d82dabe9402f96abb1bddfc366aa8007c0ed805027f97c9ed8246014ef13f18c |
| twc/theory_v35.py (TWC copy) | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| dyn_env.py | b6f740448fe2c8a2fb69c41fc03cc35289d06f9ff76495a5fba0ba6a0b73c648 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |
| sa_sortie.py (SA planner) | 1cae9249c1566b63851d2b2fadf65591e87af788237772a33d23ad09f153bde2 |

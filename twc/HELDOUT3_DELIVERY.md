# TWC held-out test 3: fleet size and access/backhaul band split under age at the ground station

Registered 2026-11-29 (IST) on branch twc-explore, before any simulation on these seeds. Exploratory study for the
TWC/TCOM feasibility question; not part of the TVT paper.

## Question
With data delivered to a ground station at the depot over a backhaul band shared by all UAVs, and one total band Wt
split between access (sensor -> UAV, share beta) and backhaul (UAV -> ground station, share 1 - beta):
(i) does a design that ignores the backhaul (TVT-style: access gets beta = 0.9, K by collection age) lose materially;
(ii) is the optimal split interior; (iii) does the ex-ante surrogate (twc/surrogate_delivery.py, n_eff variant)
pick a good (beta, K); (iv) do the two decisions separate (K by collection age at the right beta)?

## Design
- Planner C4 ("cyc"), coordination exclude, launch planning, 12 h, burn-in as dyn_env defaults; access link fixed at
  C1(beta) = beta Wt log2(1 + 1e9 / (beta Wt)) (30 dB over 1 MHz at the 100 m hover); planner rate C1.
- Backhaul (twc/delivery.py relay): W_b = (1 - beta) Wt, FDMA equal share among UAVs with queued data, full power
  in the share; SNR at 1 km = gb / W_b with gb in {1e7, 1e8} Hz (free space, UAV 100 m, mast 10 m); FIFO; whatever
  is queued at landing is delivered at landing. Objective: priority-weighted time-average age at the ground station.
- Seeds 110-114 (scanned: in no CSV blob of any branch; main chat's tests use 100-107 and 130-137).
- Cells: paper / ring / core x {M = 100, 1.5 MJ; M = 200, 3 MJ}; L = 12.6 km.
- Wt in {200 kHz, 1 MHz}; beta in {0.1, 0.2, 0.35, 0.5, 0.7, 0.9}; gb in {1e7, 1e8}: 30 instances x 4 = 120
  instance-configs.
- K grids (heldout3_delivery.KGRID): paper M100 2-8; ring M100 1-8; core M100 2-14; paper M200 4-14; ring M200 3-12;
  core M200 {4, 6, 8-14, 16, 18, 20, 24, 28, 32}. Edge extension (registered): after the main run, for any
  (instance, Wt, gb) whose simulated optimum over (beta, K) is at the largest K of its sweep, K + 2 and K + 4 are run
  for every beta of that Wt; at the smallest K (> 1), K - 1. At most twice.
- Predictions: heldout3_delivery.py predict (surface over the grid; argmin per instance-config). The grid was widened
  once before registration because predictions sat on its edges (core M100 at 10, ring M100 at 2); no simulation on
  seeds 110-114 existed then.

## Primary verdicts (pooled over the 120 instance-configs; regret = J / min over simulated (beta, K) - 1)
- P1 (effect): mean regret of the TVT-style design (beta = 0.9, K = argmin of simulated collection age at 0.9) >= 10%.
- P2 (interior split): the simulated optimal beta lies strictly inside (0.1, 0.9) in >= 75%.
- P3 (prediction): mean regret of the surrogate's (beta_hat, K_hat) <= 8%.
- P4 (prediction vs TVT-style): P3's mean <= 0.5 x P1's mean.
- P5 (separability): mean regret of (beta*, K = argmin of simulated collection age at beta*) <= 2%.
Secondary (no verdict): medians, p90, maxima; beta_hat = beta*; K_hat within one of K*; per (Wt, gb) means.
Seen-data values (seeds 1-2, probe 7b/7c, for reference): P1 pooled about 19.8%; P2 94%; P3 about 4.7%; P5 0.5%.

## Manifest (sha256)
| file | sha256 |
|---|---|
| twc/heldout3_delivery_predictions.csv | b717b7c6c681b15cda00b295915eb6f2b047b8eb78a6b0c21810b85936cc7aa9 |
| twc/heldout3_delivery_surface.csv | 46aa057684f97d98388a557a2e447a705890bd7bd4afba3e258ea1871824911f |
| twc/heldout3_delivery.py | ff70ff0a3be4bb773e33533cfaa8f892f41dcb99f4085ee3e207898810935c7e |
| twc/surrogate_delivery.py | dc435f6cd090f9109efa2d5c10e6b49c1648291c63b389f213cec526df964ec9 |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/probe7_sim.py | c34cc0cfa0c0c1c3d9d526bc3e70054087999db982ad52a6c2be0914ac2530ee |
| twc/surrogate_c4_ovf.py | d82dabe9402f96abb1bddfc366aa8007c0ed805027f97c9ed8246014ef13f18c |
| twc/theory_v35.py (TWC copy, pre-fix version) | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| dyn_env.py | b6f740448fe2c8a2fb69c41fc03cc35289d06f9ff76495a5fba0ba6a0b73c648 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |

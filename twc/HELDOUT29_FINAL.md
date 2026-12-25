# TWC held-out test 29: the method in its final form, references that include the staggered split, BoTorch, ns-3 (registered 26 Dec 2026, before any run at seeds 304-314)

## Why
After test 28 a reference was found that all earlier tests missed: the staggered common split (backhaul slices of the stations side by side, everybody uploads on all others). Tuned, it takes most of the gain (theory 10bi). It is now (i) in the reference and (ii) the first stage of our method. This test asks
(1) how much the staggered split gains over aligned designs on new fields; (2) what our method adds to a TUNED staggered split, and with how many runs; (3) whether the gains hold in simulators in which nothing was chosen, among them one on ns-3; (4) how the method compares with per-station Bayesian optimisation,
our own and the BoTorch package, when these start from the same staggered runs.

## Methods (choices on tour start and channel draw 0)
- ours b (method29.run): 3-4 staggered maps without tuning; log-priced plans to run 40, every station from its nearest log; per-station Gaussian processes after run 40.  sg b: the same staggered runs, then per-station Bayesian optimisation (bo_warm, own Gaussian processes).  bt b: the same with BoTorch 0.19.0 (SingleTaskGP per station,
  composite objective, qLogExpectedImprovement, package defaults; candidate moves ours).
- OLD: best of C, C2 and the workload rule (aligned maps).  NEW: best of these and the staggered split in the forms T and X, each with b, energy rule and fleets tuned (about 620 runs for the staggered forms alone). OLD and NEW are the best setting by setting IN THE SIMULATOR AND ON THE DRAWS OF THE SCORE, which favours the reference.
- Simulators: network = dyn/network_f.c with fading, draws 1-7; cluster_patrol, cyc = event_stations_f.py with cluster patrol and C4 (the authors' own); ns3_1 = ns3sim/stations_ns3.cc, ns-3 3.44, distance exponent 2.2, Nakagami fading, polled backhaul, draws 1-3. Designs are taken over as found, except in part n.

## Design: 36 settings
  a: paper 304, 305, ring 306, core 307; G = 3, 4; 200 kHz, 1 MHz; gains (1e8, 1e8): 16      b: paper 308, Chicago 309; G = 4; 100, 200, 500 kHz, 2 MHz: 8 (network only)
  c: Los Angeles 310, G = 3, 4, gains (1e7, 1e9); paper 311, G = 5: 6      n: paper 312, Chicago 313, Los Angeles 314, G = 3, 200 kHz and 1 MHz: 6; the methods run DIRECTLY on ns-3 (up to 40 runs), the references are tuned in network_f.c.      Seeds: seedscan_t29.txt.

## Verdicts (23; 100 ln, means over the settings)
Network, parts a-c: V1 NEW - OLD <= -4.  V2 ours 4 - NEW <= +5.  V3 ours 10 - NEW <= -1.  V4 ours 40 - NEW <= -2.  V5 ours 160 - NEW <= -3.  V6 ours 10 - sg 10 <= -2.  V7 ours 40 - sg 40 <= -1.  V8 ours 160 - sg 160 <= +0.5.  Part a: V9 ours 40 - bt 40 <= -2.  V10 ours 80 - bt 80 <= -2.
Transfer, parts a, c: ns-3: V11 NEW - OLD <= -3.  V12 ours 40 - OLD <= -5.  V13 ours 40 - NEW <= 0.  Cluster patrol: V14 ours 40 - NEW <= -2.  C4: V15 NEW - OLD <= -2.  V16 ours 40 - OLD <= -3.  V17 ours 40 - NEW <= 0.
Directly on ns-3, part n: V18 ours 40 - OLD <= -8.  V19 ours 40 - NEW <= +1.  V20 ours 10 - sg 10 <= 0.
V21 ours 40 worse than NEW by more than 1 in at most 20%.  V22 the staggered split fails to improve OLD in at most 20%.  V23 no setting in which ours 40 leaves a sensor unserved (network).

## Development record (dev_t29.txt: 6 seen settings; check_method29.txt: 18; check_staggered.txt: 59); bars were set after seeing these
6 settings: 22 of 23 (V19 failed: +1.25 on ONE setting; the bar was not moved). Transfer of the gain over NEW was weak there: ns-3 -1.6, C4 -0.6; 160 runs do not transfer better than 40 (C4 +4.1). A final selection of the design on fresh draws brings nothing (check_pick.txt).
EXPECTED: V1, V11, V15 pass clearly; V13, V17, V19 uncertain.

## Reporting
All verdicts are reported; raw runs are committed before scoring; verify_heldout29.py simulates all network designs again, every 8th ns-3 row and every 6th event-simulator row.

# TWC held-out test 27: Bayesian optimisation, ablation and transfer for the log-priced design of several stations (registered 25 Dec 2026, before any run at seeds 286-293)

## Questions
Test 26 compared the method with evolutionary search and tuned conventional designs, in one simulator that shares its physics. (1) Does it need fewer runs than Bayesian optimisation that uses the age of every station separately?
(2) Do its three ingredients (time-share prices, queue price, interference recomputed on the log) each contribute? (3) Do its designs keep their advantage in the main event simulator?

## Methods
- mid 40, light 10: the method of test 26, unchanged (dyn/planner.c, dyn/network.c frozen there).
- noT, noQ, noI, noP: the same with, in turn, no time-share prices (energy, access, fleet), no queue price, no interference in the recomputed rates, none of the three; 40 runs (dyn/planner_ablate.c, equal to planner.c with all switches on).
- grey b: Bayesian optimisation, one Gaussian process per station on ln J_g over its slice counts and its overlaps with every other station, energy share and fleet; expected improvement of the sum (bo_stations.py); 40, 80, 160 runs, one seed,
  same start design, moves and simulator. Our own implementation; settings (candidates, refits) were not tuned against ours or for it.
- C, C2: tuned common splits as in test 26. Reference: the better of the two, setting by setting, in the simulator in which the score is taken.
- Event simulator (event_stations.py): every station flies its own dyn_env.DynSim with cluster patrol or C4 (cyc, the authors' own), sensor data rates 0.5-1.5 times the mean and unknown to the planner, interference and deliveries from
  separately written code on 1 s steps; one upload rate per station found by iteration. The designs are taken as found in dyn/network.c; nothing is tuned there, neither ours nor the reference.

## Design: 32 settings (200 kHz and 1 MHz in each part)
  a: paper layout, seeds 286-288, G = 3, 4, g_a = g_b = 1e8: 12      b: ring (289), core (290), G = 3, 4: 8      c: paper layout, G = 5, seed 291, (1e8, 1e8) and (1e7, 1e9): 4
  d: Chicago (292), Los Angeles (293), G = 3 at (1e8, 1e8) and G = 4 at (1e7, 1e9): 8; old sensor positions, new priorities.      Seeds unused so far: seedscan_t27.txt.

## Verdicts (13, over all 32 settings; 100 ln of the summed age)
V1 mid 40 - grey 40 <= -3.   V2 mid 40 - grey 80 <= 0.   V3 light 10 - grey 40 <= 0.   V4-V7 noT, noQ, noI, noP minus mid 40, each >= 3.
V8 / V11 cluster patrol / C4 in the event simulator: mid 40 minus reference <= -5.   V9 / V12 worse than the reference by more than 1 in at most 25%.   V10 / V13 no setting with an unserved sensor.
Reported without verdict: grey 160, parts, medians, times. EXPECTED: grey 160 about equal to mid 40; the method is not claimed to reach better designs than Bayesian optimisation with many runs.

## Development record (28 seen settings: check_log_ablation.txt, check_log_transfer_dev.txt, check_log_ours3.txt)
Values there: V1 -6.1, V2 -2.2, V3 -2.7, V4-V7 +6.8 / +9.1 / +6.9 / +11.2, V8 -12.3, V9 4 of 28, V11 -13.0, V12 3 of 28, V10 and V13 0. grey 160 -14.0 against -14.3. Bars were set after seeing these.
Negative: averaging the two nearest logs instead of taking the nearest brings nothing (-14.3 against -14.4). ours3, which learns the error of the log-priced prediction, is no better than Bayesian optimisation started from our first ten runs
(80 runs: -15.8 against -16.4) and is dropped. The script was tried on one seen setting (Chicago 253, G = 3, 1 MHz) before registration; all methods were level there.

## Reporting
All verdicts are reported; raw runs are committed before scoring; verify_heldout27.py simulates all network designs again and every 8th event-simulator row.

# TWC held-out test 28: several stations with fading, bandwidth sweep, stronger reference, published optimisers (registered 25 Dec 2026, before any run at seeds 294-303)

## Questions
Tests 26 and 27 had no fading, two bandwidths, no published optimiser and no workload rule in the reference. (1) Do the gains hold with fading and with the workload rule in the reference? (2) How do they change with the bandwidth?
(3) Is the simpler form of the method, which recomputes every candidate on the NEAREST earlier run alone, as good as the form with two logs? (4) How does it compare with published optimisers and with the per-station Bayesian optimisation?

## Methods (every method runs on the fading simulator dyn/network_f.c; choices on tour start and channel draw 0, scores on 1-7)
- one 40: the method of test 26 with the nearest log only (PRIMARY, the form the paper would describe). mid 40, light 10: as in tests 26 and 27. noP 40: no time-share prices, no queue price, no interference recomputation.
- grey b: per-station Bayesian optimisation of test 27 (own implementation). tpe b: Optuna 5.1.0, TPE. smac b: SMAC3 2.4.1, random-forest facade. b = 40, 80, 160, one seed each, package defaults, same start design as ours. The two packages see only the summed
  age and a categorical band map; they are not told that ages are additive over stations.
- Reference: best of C (common split, energy by load), C2 (common split, our start rule for the energy) and the workload rule (UAVs divided over the stations so that the largest workload is smallest, Deng 2025; common split and fleet size tuned), in the simulator
  in which the score is taken. The event simulator takes the designs as found.
- Event simulator with fading: event_stations_f.py, dyn/evtnet_f.c, cluster patrol and C4 (the authors' own).

## Design: 41 settings
  a: paper layout 294-296, ring 297, core 298; G = 3, 4; 200 kHz, 1 MHz; gains (1e8, 1e8): 20      b: paper 299, 300, Chicago 301; G = 4; 100, 200, 500 kHz, 1, 2 MHz: 15 (event simulator at 200 kHz and 1 MHz only)
  c: Los Angeles 302, G = 3, 4, gains (1e7, 1e9); paper 303, G = 5: 6.      Seeds: seedscan_t28.txt.

## Verdicts (15; 100 ln of the summed age, means over the settings)
V1 one 40 - reference <= -5.   V2 worse than the reference by more than 1 in at most 15%.   V3 at 200 kHz <= -9.   V4 light 10 - reference <= -3.
V5 one 40 - mid 40 <= +1.   V6 one 40 - noP 40 <= -4.   V7 one 40 - grey 40 <= -2.   V8 one 40 - grey 160 <= +1.5.   V9 one 40 - tpe 160 <= -5.   V10 one 40 - smac 160 <= -4.
V11 / V13 event simulator, cluster patrol / C4: one 40 - reference <= -5 / <= -3.5.   V12 / V14 worse by more than 1 in at most 25%.   V15 no setting in which one 40 leaves a sensor unserved, in any simulator.
Reported without verdict: gains by bandwidth, medians, times, all other pairs.

## Development record (18 seen settings, dev_t28.txt); bars were set after seeing these
one 40: mean -8.3, median -4.6, 200 kHz -16.5, 1 MHz -3.2; mid 40 -7.5; light 10 -6.7; noP -0.7; grey 40 / 80 / 160: -2.5 / -7.6 / -8.6; tpe 160 +4.7; smac 160 +3.4; event simulator -9.8 (cluster patrol), -7.5 (C4).
EXPECTED: smaller gains than in tests 26 and 27; a per-station Bayesian optimisation with 160 runs is about equal, with 80 runs close. The claim is fewer runs, not better final designs.
Weak point known beforehand: TPE hardly leaves the start design (tpe 40 = tpe 80 in the mean); it is a weak competitor on a band map of this size, and beating it says little.

## Reporting
All verdicts are reported; raw runs are committed before scoring; verify_heldout28.py simulates all network designs again and every 8th event-simulator row.

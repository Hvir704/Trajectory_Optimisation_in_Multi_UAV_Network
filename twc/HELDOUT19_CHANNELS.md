# Held-out test 19: the design procedure across channel parameters (protocol)

Registered before any run on its seeds. Branch twc-explore. Script twc/heldout19_channels.py (runs, methods, verdicts).

## Question
Test 18 used one channel parameter set. Does the screened search (Algorithm 2) stay near-optimal across shadowing
levels, harsh fading, the shadowing normalisation and urban interference, and does even mild shadowing move the
optimum of the nominal channel?

## Channel worlds (twc/channel_params.py; checks twc/channel_params_tests.py, 21 checks, all pass; the default
## Channel() reproduces channel_fade.py of test 18: rates, penalty and relay identical)
- N nominal (as tests 16-18).
- F3, F6, F10: as test 18's F with shadowing 3, 6, 10 dB on both links (F6 = test 18's F).
- R0: harsh fading: Rician K 0 dB on the access link, K(theta) from 0 to 10 dB on the backhaul; 6 dB shadowing.
- U6: F6 with shadowing normalised to unit mean power instead of zero median.
- IU: F6 plus full-reuse co-channel interference on the access band where each interference link also loses the
  Al-Hourani urban mean excess loss at its elevation, relative to the vertical signal link.
The planners are told the model's effective access rate of their world. Every age is simulated in its world.

## Methods per design question and world
exhaustive (grid optimum of that world); screen10 (Algorithm 2 with the effective-rate model of that world);
alg1 (Algorithm 1, effective rates); optN (the grid optimum of world N, evaluated in the world); coordinate descent
(from split 0.7); BO-20 (as test 16, 5 repetitions).

## Design
- part a: seed 250; paper layout, M = 100, E_max 1.5e6; planners C4 (cyc) and cluster patrol; g_a {1e8, 1e9}; W_t
  {2e5, 1e6}; split grid of 10; g_b {1e4, 1e6, 1e8, 1e10}; free space; K 2-8. 3724 collection runs.
- part b: seed 251; Chicago AoT, M = 93, E_max 3.46e6; g_a {1e7, 1e8, 1e9}; W_t {2e5, 1e6}; g_b {1e6, 1e7, 1e8, 1e10};
  free space and urban backhaul; K 1-9. 7182 collection runs.
Seeds 250 and 251 appear in no CSV of any ref nor in results_v2.zip (seedscan_t19.txt).

## Verdicts (fixed now; 80 in all; per part and planner, 20 each)
For each fading world W in {F3, F6, F10, R0, U6, IU}:
- H1 W: screen10 mean regret <= 0.30%.
- H2 W: screen10 mean regret <= coordinate descent mean regret.
- H3 W: screen10 mean regret <= BO-20 mean regret.
And:
- H4: even 3 dB shadowing moves the optimum: the nominal-world optimum, used under F3, has mean regret >= 0.50%.
- H5: the optimal fleet size under IU equals that under F6 in >= 90% of the design questions.
Reported without verdict: all methods in all worlds; the nominal optimum's regret under F3, F6, F10, R0, U6 (its
dependence on the shadowing level); runs of each method.
A failed verdict is reported as such; no rerun replaces it.

## Development probe (SEEN seed 1; dev_t19_runs.csv, dev_t19_score.txt) and what it changed
Paper layout, W_t 1e6, g_a 1e9, 4 backhaul budgets, 980 runs. As first written, H3 was strict (screen10 < BO-20, as in
tests 16 and 18) and H4 predicted that the nominal optimum's cost grows with the shadowing level (F3 <= F6 <= F10).
On seed 1, H3 failed 7 times on exact ties (both methods at the optimum, 0.00%), and H4 FAILED for both planners:
C4 4.16% / 1.36% / 4.64%, cluster patrol 1.08% / 0.83% / 0.71% for F3 / F6 / F10. So the cost of designing for the
nominal channel does not grow with the shadowing level on that instance: mild shadowing already moves the optimum.
H3 was changed to <= and H4 to the prediction above; with them all 40 dev verdicts pass. This change was made after
seeing the dev data and is part of the record (DELIVERY_THEORY 10z, addendum 2).

## Procedure
python twc/heldout19_channels.py run a|b --procs N, then score a|b; independent recompute afterwards.

## Manifest
HELDOUT19_MANIFEST.txt (sha256 of the registered files; pushed before the run).

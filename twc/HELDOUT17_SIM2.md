# Held-out test 17: two implementations of the delivery layer (protocol)

Registered before any run on its seeds. Branch twc-explore. Script twc/heldout17_sim2.py.

## Question
Every GS-side age in tests 3-16 comes from one implementation of the delivery layer (twc/delivery.py, "simulator 1",
a 2 s backhaul step). SIM2 (twc/sim2/sim2.cpp; spec twc/sim2/SIM2_SPEC.md) is a second implementation written from
the paper's model text, event-driven with exact quadrature, which passes unit checks against closed forms
(twc/sim2/unit_tests.py). Do the paper's results change when every age is computed by SIM2 instead?

Known before registration (development probe on seen seed 1, twc/sim2/dt_probe_*.txt): simulator 1's step inflates
the delivery penalty where transmissions are short (up to 3.7 times at K = 32, strong backhaul) and converges to SIM2
as the step shrinks (1.06 times at 0.05 s); the effect on J was at most +0.29% in that probe.

## Design
Same as test 16 (heldout16_baselines.PART), reduced to fit the sandbox, with new seeds:
- part a: test-16a design, cells with M = 100 (paper, ring, core; Emax 1.5e6), seed 246, planners C4 (cyc) and
  cluster patrol; g_a {1e8, 1e9}; W_t {2e5, 1e6}; split grid of 10; g_b {1e4, 1e6, 1e8, 1e10}; free space;
  fleet grids as test 16a. 2432 collection runs.
- part b: test-16b design, Chicago AoT layout with Emax 3.46e6, seed 247; g_a {1e7, 1e8, 1e9}; g_b {1e6, 1e7, 1e8,
  1e10}; free space and urban. 1026 collection runs.
- No edge extension of the fleet grids (test 16 had one; none is run here).
Seeds 246 and 247 appear in no CSV of any ref and not in the release asset results_v2.zip (seedscan_t17.txt).

## Procedure
1. Each collection run (dyn_env, trace on) is post-processed by simulator 1 (collect, carry, relay per backhaul
   configuration, exactly as delivery_runner_real.work) and, on the same trace, by SIM2.
2. Two runs files: heldout17{a,b}_runs_sim1.csv, heldout17{a,b}_runs_sim2.csv (same columns).
3. heldout16_baselines.score (unchanged; registered in test 16) is applied to each runs file: methods exhaustive,
   Algorithm 1, anchored, TVT, screen-5, screen-10, coordinate descent, random-40, BO-20/40; verdicts S1-S6.
4. heldout17_sim2.py score writes heldout17{a,b}_score.txt with the verdicts below.
SIM2 is built with g++ -O2 -std=c++17 -o twc/sim2/sim2 twc/sim2/sim2.cpp.

## Verdicts (fixed now; 16 in all)
Per part:
- A1 collect and carry ages agree to a relative 1e-9 in every run, and every row is matched.
- A2 relay ages: max |J1/J2 - 1| <= 1% and median |J1/J2 - 1| <= 0.1%.
Per part and planner:
- V1 the test-16 verdict pattern S1-S6 is the same under both simulators.
- V2 S1, S2, S5 and S6 pass under SIM2 (screen-10 mean regret <= 0.30%; screen-10 <= coordinate descent; coordinate
  descent < Algorithm 1; screen-10 < BO-20).
- V3 under SIM2, the grid point that is optimal under simulator 1 has mean regret <= 0.10%, and simulator 1's
  screen-10 choice has mean regret <= 0.30%.
A failed verdict is reported as such; no rerun with other seeds or settings replaces it.

## Manifest (sha256 of the files as registered; pushed before the run)
See HELDOUT17_MANIFEST.txt.

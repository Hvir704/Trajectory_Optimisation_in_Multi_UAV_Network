# TWC held-out test 21: test 20 on more seeds (registered 19 Dec 2026)

## Why
Tests 18-20 use one seed (one sensor field per layout) per part. A reviewer will ask whether the two-stage results
hold across fields, and for intervals. Test 21 reruns test 20's design unchanged on three new seeds per layout.

## Design
- Simulation: twc/heldout19_channels.py (work, jobs, run_all, load_runs), imported unchanged. Per-question scoring:
  twc/heldout20_twostage.py (question, collection_stability), imported unchanged. Bars: test 20's, unchanged
  (T1 <= 1.5%, T2 >= 1.0%, T3 >= 85%, T4 fleet fixed < split fixed, T5 >= 60%). No development on new data.
- Seeds: part a (paper layout, M = 100) 254, 255, 256; part b (measured Chicago layout) 257, 258, 259. All absent from
  every CSV blob on every ref after git fetch and from results_v2.zip (seed scan 19 Dec, 254-261 free).
- One runs file per seed (heldout21{a,b}_s{seed}_runs.csv); 3724 simulations per part-a seed, 7182 per part-b seed
  (32718 in all). Sandbox (2 cores), resumable; parts run in the order a 254, 255, 256, b 257, 258, 259.

## Verdicts (32): per part
- T1-T4 per planner, pooled over the part's three seeds (16).
- T5 per faded world, pooled over the three seeds (12).
- S1 per planner: T1's bar holds in each of the three seeds separately (4).
Secondary (not verdicts): per-seed T1-T4 values for the four seeds of each layout (test 20's seed from
heldout20{a,b}_choices.csv), with mean and two-sided 95% t-interval.
Expectation from tests 18-20 (stated before the runs): T1-T4 pass; T5 may fail for F10 or U6 on the measured layout
(57% and 60% in test 20); S1 for C4 on the measured layout is the most likely T1-type failure (max per-question 8.9% in
test 20).

## Procedure
1. Push this protocol, heldout21_seeds.py and HELDOUT21_MANIFEST.txt before any run on seeds 254-259.
2. python twc/heldout21_seeds.py run all --procs 2; score each part when its three seeds are complete.
3. Independent recompute: twc/verify_heldout20.py run on each seed file (its own loader and regret code), compared
   value by value with heldout21{a,b}_choices.csv.
4. Report every verdict.

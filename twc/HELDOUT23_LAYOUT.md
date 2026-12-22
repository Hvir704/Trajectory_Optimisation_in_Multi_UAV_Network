# TWC held-out test 23: a second measured layout (registered 23 Dec 2026, before any run at seed 262)

## Question
Every fading, two-stage and effective-rate result so far rests on one synthetic and one measured layout. Do they hold, with the same bars, on a measured
layout of another kind? Chicago's 93 nodes are spread over the city; this one follows highways.

## Layout
207 loop detectors of the METR-LA data set, Los Angeles County (coordinates from github.com/liyaguang/DCRNN, file kept unchanged in
twc/layouts_src/). Detectors for the two directions of a road lie tens of metres apart, so going down the file a detector is kept only if it is at
least 150 m from all kept before it: 151 nodes, 32.6 x 19.9 km, field side 35.8 km, depot at the centre (make_la_layout.py; make_real_layout.py
unchanged). Rule and distance were fixed before any simulation on the layout. The nodes are traffic detectors, not a UAV data-collection deployment.

## Design
Test 19b's with the layout, inventory and seed replaced; nothing else changed: planners cyc (C4, the authors' own method) and cluster_patrol; ten splits;
fleet sizes 1-9; W_t 0.2, 1 MHz; g_a 1e7, 1e8, 1e9; g_b 1e6, 1e7, 1e8, 1e10; free-space and urban backhaul; channels N, F3, F6, F10, R0, U6, IU and
the six effective-rate worlds of test 22. Inventory 3.04 MJ by the rule that gave Chicago's 3.46 MJ (floor K_reach = 4). Seed 262: absent from
every CSV on every branch and from results_v2.zip (seedscan_t23.txt). 13338 simulations, 96 design questions (48 per planner).

## Verdicts (72)
- H1-H5 per planner (40): test 19's scorer and bars, unchanged. H1 screened search <= 0.30% mean in each faded channel; H2 <= coordinate descent; H3 <=
  Bayesian optimisation with 20 runs; H4 nominal design costs >= 0.5% under 3 dB; H5 fleet unchanged by urban interference in >= 90%.
- T1-T5 (14): test 20's, unchanged. T1 nominal fleet with split re-chosen <= 1.5%; T2 price of not knowing the channel >= 1.0% (median); T3 robust
  fleet = nominal fleet in >= 85%; T4 fixing the fleet loses less than fixing the split; T5 collection-optimal fleet unchanged in >= 60%, per channel.
- E1-E5 per planner (10): test 22's, unchanged. E1 effective-rate design <= 2.0%; E2 at most half of the nominal design's loss; E3 better in >= 5 of 6
  channels; E4 correlation >= 0.6 in >= 5 of 6 and above the fixed-kappa0 model in all; E5 blind fleet <= 0.5% where the nominal margin is >= 10%.
- N1-N4 per planner (8), new; they register the post hoc findings of DELIVERY_THEORY 10aq:
  N1 the nominal design with its collection curves replaced by increasing convex fits in 1/C1 (no channel knowledge) has a lower mean regret in the
     faded channels than the nominal design.
  N2 correlation of the fine structure (deviation from the fit) with the channel's: >= 0.4 for the effective-rate run, pooled, and higher for it than
     for the nominal run in >= 5 of 6 channels.
  N3 the best point of the model surface that Algorithm 2 ranks by, taken without simulating it, costs >= 0.75% on average, and more than Algorithm 2.
  N4 at fixed fleet size the nominal collection age is one increasing convex curve of 1/C1 up to a median sd of its logarithm of 5%.
Reported without verdict: share of optima at the ends of the fleet grid (no extension will be run; a large share weakens every result here).

## Development record
N1-N4 were found on tests 19-22, so those data are not evidence. Replay (dev_t23.txt): N1 passes in 23 of 24 planner-seed sets and fails in one (cluster
patrol, seed 255, 1.18% against 0.78%), so one failure here would not be surprising; N2 seen 0.50-0.77; N3 seen 1.01-4.78%; N4 seen 1.36-4.39%. The
bars were set before the replay from the pooled values of 10aq and were not changed after it.
Known weak points of the reused verdicts: H1/H2 failed once each under 3 dB and H2 once under 6 dB on Chicago (test 19), H4 once, T5 under 10 dB once
(test 20), E2 once (test 22).
Fleet range: theory only (theory_v35 at five bands) gave 3-4 at wide and 7-8 at the narrowest band, inside 1-9.
Crash check: 12 simulations on this layout at the already used seed 1, narrowest band. The script prints only row counts and finiteness, but the C4 planner's own log line
also showed the ages of its six runs (K = 1 and 9). Nothing was changed after it.

## Procedure
1. Push this file, the code, the layout, the seed scan and HELDOUT23_MANIFEST.txt before any run at seed 262. 2. heldout23_layout.py run. 3. Commit the raw runs, then
score. 4. verify_heldout23.py. 5. Report every verdict. Sandbox, 2 cores, resumable; incomplete jobs are dropped and re-run.
Dry run: scorers and recompute ran end to end on seen Chicago runs of test 22b relabelled in a temporary copy (one budget pair, 4 questions); 72 of 72 verdicts agreed.

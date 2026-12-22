# TWC held-out test 22: designing for a fading channel without simulating fading (registered 22 Dec 2026)

## Claim under test (DELIVERY_THEORY 10an, post hoc on seeds 252-253)
The optimum moves under fading mostly through the channel's mean access rate, not through the randomness of the hovers. So a
deterministic simulation with every hover at the channel's effective rate C1_eff gives (nearly) the collection age of the
channel at every split and fleet size, and a design for the channel needs its effective rate but no fading simulation.
Second claim (prop:margin): the nominal fleet can be kept when its nominal margin over the neighbouring fleet sizes is large.

## Design
- Channels N, F3, F6, F10, R0, U6, IU; planners cyc (C4, the authors' own method) and cluster_patrol; splits, fleet sizes, budgets
  and layouts of tests 19-21. Every grid point is simulated in every channel by heldout19_channels.work, unchanged.
- For each faded channel w, "E:w": the nominal simulator at rate C1_eff(w, W_a, K) with the nominal backhaul.
- Seeds 260 (part a, paper layout, M = 100) and 261 (part b, measured Chicago layout, 93 nodes); free in every CSV blob on every ref
  (all six branches fetched explicitly) and in results_v2.zip (seedscan_t22.txt). 6916 + 13338 = 20254 simulations, 128 design
  questions. Claude sandbox, 2 cores; resumable, incomplete jobs dropped and re-run.
- Effective-rate design (primary): argmin over the grid of Jc_E:w + (J_N - Jc_N).
- Nominal design: argmin of J_N. Regret: against the grid optimum of J_w.

## Verdicts (per planner and part; 5 x 4 = 20)
- E1 effective-rate design, mean regret over (question, channel) <= 2.0%.
- E2 that mean <= half of the nominal design's.
- E3 mean regret below the nominal design's in at least 5 of the 6 channels.
- E4 over the (split, fleet) grid, correlation of ln(Jc_E:w/Jc_N) with ln(Jc_w/Jc_N) >= 0.6 in at least 5 of 6 channels, and in all 6
  above that of the model f_N/f_w with a fixed kappa0.
- E5 among pairs whose nominal fleet margin (smallest ln ratio of min_b J_N to the two neighbouring fleet sizes) is >= 10%: mean loss of
  the nominal fleet with the split re-chosen <= 0.5%.
Secondary, no verdict: argmin of J_E:w (one grid instead of two); medians, maxima; per-channel values.

## Development record (seen data only)
The scorer was replayed on seeds 252-253 (dev_t22_replay{a,b}_score.txt): 20/20 pass. The claim itself was found on those two seeds, so
they are not evidence. Bars were set once, after the post hoc analysis and before this replay, and not changed: E1 0.45-1.49% seen; E2
0.15-0.31 seen; E3 5-6 seen; E4 5-6 channels seen (lowest 0.44, a / cluster_patrol / F3, where the effect is smallest); E5 0.00-0.04% seen.
E3 and E4 have no slack for one planner and part each. The secondary design (argmin J_E) has no development data.
What would falsify the claim: E1 or E2 (the design is not good, or not much better than ignoring the channel); E4 (the mean rate does not
carry the effect, so randomness does).

## Procedure
1. Push this protocol, the scorer, the recompute script, the seed scan and HELDOUT22_MANIFEST.txt before any run on seeds 260-261.
2. python twc/heldout22_effrate.py run a, then run b. 3. score a, score b. 4. python twc/verify_heldout22.py a, b.
5. Report every verdict, passed or failed.

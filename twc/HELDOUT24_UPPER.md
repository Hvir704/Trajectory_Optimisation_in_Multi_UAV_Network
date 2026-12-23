# TWC held-out test 24: the nominal fleet as an upper limit (registered 23 Dec 2026, before any run at seeds 263-265)

## Question
Test 23 refuted the two-stage rule "buy the nominal fleet, fly all of it, choose the split on site" on the Los Angeles layout. Post hoc repair: the inventory belongs
to the fleet, so UAVs can stay on the ground; the nominal fleet is an upper limit, and the number flown is chosen on site with the split. Does the repaired
rule work on new sensor fields, and with another energy budget?

## Rule under test
Before deployment: Algorithm 2 (screen-10) in the nominal channel gives K_A. On site: Algorithm 2 in the actual channel, restricted to K <= K_A (the line b = 0.9 for K <= K_A
and the ten best other points of the model surface with K <= K_A). The energy inventory is unchanged when fewer UAVs fly (the model's inventory is the fleet's; this
needs batteries that fit every UAV). Buying cost is not modelled.

## Design
Test 23's layout (151 detectors), test 19's channels N, F3, F6, F10, R0, U6, IU, bands, budgets, ten splits and planners (cyc = C4, the authors' own; cluster_patrol).
  u1: 3.04 MJ (K_reach 4), seeds 263 and 264, fleet sizes 1-9: 14364 simulations, 192 design questions.
  u2: 4.39 MJ (K_reach 6 by the same inventory rule), seed 265, fleet sizes 2-10: 7182 simulations, 96 design questions.
Seeds absent from every CSV of every branch and from results_v2.zip (seedscan_t24.txt).

## Verdicts (16: four per part and planner), over the six faded channels
- U1: mean loss of the rule against the channel's grid optimum <= 0.75%.
- U2: at most half the loss of the fixed fleet K_A with its best split (test 20's T1 quantity), or <= 0.5% if that is more.
- U3: with one spare UAV (K <= K_A + 1): <= 0.30%, the bar of the screened search in test 19.
- U4: the channel's best fleet exceeds K_A in <= 10% of the (question, channel) pairs.
Reported without verdict: the fixed fleet's loss (test 23's T1 failure repeated or not), nominal margins one UAV fewer / more, runs, share of optima at the grid's ends (no
extension will be run).

## Development record
Replay on seen runs of tests 20, 22, 23 (dev_t24.txt, printed with the first-draft bars U1 1.0% and U2 "below the fixed fleet"). Seen values: U1 0.00-0.36%, U3 0.00-0.05%, U4 0-9.4%.
After the replay two bars were changed, before registration: U1 tightened to 0.75%; U2 rewritten, because where the fixed fleet loses nothing "below" cannot be met. With the
registered bars every replayed set passes all four. U4 is the one most likely to fail (seen up to 9.4%).
Fleet range of u2 from theory_v35 only: 4 at wide bands, 8 and 11 at the narrowest band.
Crash check: 8 simulations at the used seed 1 and 4.39 MJ, printing only row counts and finiteness.
Dry run: scorer and recompute on seen runs relabelled in a temporary copy (test 23 as u1, test 22b as u2, one budget pair); all 16 verdicts and values agreed.

## Procedure
1. Push protocol, code, seed scan, manifest. 2. Run u1, u2 (sandbox, 2 cores, resumable). 3. Commit raw runs, then score. 4. verify_heldout24.py. 5. Report every verdict.

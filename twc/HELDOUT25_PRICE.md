# TWC held-out test 25: one additional UAV on the other two layouts, and what a purchased UAV is worth (registered 24 Dec 2026, before any run at seeds 266-271)

## Question
Test 24 supported, on the Los Angeles layout only, the rule "buy one UAV more than the nominal design, and choose on site how many fly". (1) Does it hold on the
paper layout and on Chicago, with the inventory used so far and with a larger one (the case in which the rule without the additional UAV failed on Los Angeles)?
(2) Is the additional UAV worth its purchase? Draft 33 recommends it without a cost model. Post hoc on tests 19-24 (check_spare_value.txt) it lowers the age by 0.13%
on average, the last UAV of the nominal fleet by 12%.

## Cost model
Price rho: the relative age increase (100 ln) that the owner accepts to save one UAV. Purchase cost of a fleet Kb: rho Kb + the mean over the six faded channels of the
loss on site when any K <= Kb may fly. The energy inventory is fixed: an additional UAV brings no energy. Priced nominal age: J(K) exp(rho K / 100).

## Rules under test (purchase from nominal runs only)
- K_A: Algorithm 2 (screen-10) in the nominal channel.   - K_A + 1: one additional UAV.
- Gate: K_A + 1 where the nominal margin of K_A + 1 over K_A (best of the ten splits at each) is below 5, else K_A.
- K_rho: Algorithm 2 on the priced nominal age; for rho <= 1 one more where its priced margin is below 5.
On site: Algorithm 2 in the actual channel over the fleets up to the purchased one and the split.

## Design
Channels N, F3, F6, F10, R0, U6, IU, bands, budgets, splits and planners (cyc = C4, the authors' own; cluster_patrol) of test 19.
  a1: paper layout, 1.5 MJ (floor K_reach 4), seeds 266, 267, K 2-8: 7448 simulations, 64 design questions
  a2: paper layout, 2.17 MJ (floor K_reach 6), seeds 268, 269, K 2-10: 9576, 64
  b1: Chicago, 3.46 MJ (4), seed 270, K 1-9: 7182, 96        b2: Chicago, 5.00 MJ (6), seed 271, K 2-10: 7182, 96
  Total 31388 simulations, 320 design questions. Inventories a2 and b2: the smaller one times 1.444, the factor of test 24's u2; K_reach checked at used seeds only.
Seeds absent from every CSV of every branch and from results_v2.zip (seedscan_t25.txt).

## Verdicts (56: seven per part and planner), over the six faded channels, ages in 100 ln
- P1: K_A + 1: mean loss on site <= 0.30 (test 24's U3 bar).
- P2: gate: mean loss <= 0.30.
- P3: the additional UAV is worth <= 1.0 on average (difference of the grid losses with limits K_A and K_A + 1).
- P4: where its nominal margin is at least 20 it is worth <= 0.05 on average.
- P5: the last UAV of K_A is worth >= 5.0 on average.
- P6: K_rho: mean excess cost over the best purchase in hindsight (which knows the six channels' ages), averaged over rho = 0.5, 2, 5, 10: <= 1.0.
- P7: the same average is at most K_A's + 0.10 and below K_A + 1's.
P3 is a negative statement about our own recommendation of draft 33: if it passes, the paper must say that the additional UAV is worth buying only at a low price.

## Development record
The gate (5), the price up to which K_rho gets one more (1) and all bars were set on seen runs: check_spare_value.txt (tests 19-24, grid) and dev_t25.txt (tests 20a, 22a, 20b, 22b
and 24 u2 with the rules above; the planned replay of tests 21 and 24 u1 was dropped to save time). First-draft P6 was "at most 1.0 at every rho"; it failed on 24 u2 for both
planners (2.00 at rho = 10; 1.15 at rho = 5), so before registration it was replaced by the average and P7 was added. With the registered bars every replayed set passes; the values
of P6 on 24 u2 are 0.76 and 0.76, against 1.01 and 2.88 for K_A. dev_t25.txt prints the first-draft P6. Closest to failing on seen runs: P1 and P2, cluster patrol on 24 u2 (0.29, 0.25),
P3 there (0.79). The scorer was changed once during the replay for speed (the model surface only for fleets that can be bought); the picks of tests 20a and 22a did not change.
Timing: 96 simulations at the used seed 1, printing seconds only (two at 2.2 MJ and 5.0 MJ cells printed ages of the nominal channel on the screen; no rule was changed after it).
Dry run: scorer and recompute on seen runs relabelled in a temporary copy.

## Procedure
1. Push protocol, code, seed scan, manifest. 2. Run a1, a2, b1, b2 (sandbox, 2 cores, resumable, jobs identified with the seed; two C loops, bit-identical: fast_uavj.txt, fast_relay.txt).
3. Commit raw runs, then score. 4. verify_heldout25.py. 5. Report every verdict.

Dry run result: 56/56 verdicts and values of the recompute agree with the scorer (8 or 2 questions per cell, seen runs; its verdicts mean nothing).

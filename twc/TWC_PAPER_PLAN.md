# TWC/TCOM paper plan (revised 2 Dec 2026)

Decision (user, 1 Dec): TWC/TCOM is a go, independent of the 15 Dec TVT date. Earliest realistic submission:
January-February 2027, after the TVT submission, citing it. TWC and TCOM: 13 pages for new submissions.

## Working title
Age of information at the ground station in energy-limited multi-UAV data collection: splitting the band between
access and backhaul.

## Positioning against the TVT paper (must hold in the text)
TVT: fleet size K under a shared energy inventory, age measured at collection, fixed-rate access link, no backhaul.
TWC: age measured at the ground station; one band shared between sensor access and a UAV-to-ground backhaul with a
single receiver; the wireless decision (band split) and its interaction with K. The TVT fleet-sizing law is cited and
used as a black box (the "TVT procedure" at a given access rate); none of its derivations or text is repeated.
The new elements: (1) the destination-age decomposition and the carry / backhaul delay laws; (2) the split problem
(structure, limits, closed-form rule); (3) separability (K by the energy law at the chosen split); (4) baselines from
the relay / IAB literature fail for age.

## Claims and evidence (as of 2 Dec)
1. Identity: destination age = collection age + mean delivery delay (checked to 0.6%, 291 runs; carry_check.txt).
2. Carry law: E[D] = T_s/2 (0.48-0.52 on every layout); J_carry(K) = J_collect(K) + (W/2) U/(K P_bar).
3. Backhaul delay: finite-horizon RBM per territory (delay_rbm.py; no fitted constant; fluid and M/D/1 limits;
   continuous in the load ratio) with the n_eff fixed point; penalty log-correlation 0.85 with simulation.
4. Ignoring the backhaul costs 15-20% delivered age (held-out tests 3-7: C4 +16.3-20.4%, cluster patrol
   +15.4-18.4%, SA +14.4%); the optimal split is interior in 92-99%.
5. Split structure (DELIVERY_THEORY 10c): strictly convex under the fluid backhaul with fixed sortie length and
   sharing count; unique optimum; the access-heavy split is optimal only when the backhaul is useless or abundant;
   the optimum has the backhaul at least just saturated, so throughput-balancing rules err low.
6. Separability: K by the collection-age law at the chosen split costs +0.2-0.7% (tests 3-7); proved bound
   regret <= L^2/(2 kappa) (DELIVERY_THEORY 9).
7. Closed-form split rule (split_rule_v2.py): +1.6-1.7% (test 7, 2880 configurations across link budgets), beating
   the best fixed split (0.7, chosen in hindsight) by 1.4-1.5 points with a 40% smaller worst case; relay-literature
   rules +38% to +128%. Chicago (test 8): rule +1.1-1.8%; best fixed split there is 0.5, beaten by only 1.2-1.4
   points (registered bar 2.0: FAIL, to be reported); the best fixed split changes with the layout.
8. Channel randomness (Rician fading, log-normal shadowing on access and backhaul) changes the level, not the fleet
   size (probes 5, 8). Concurrent equal-share FDMA is not beaten by age-weighted or sum-rate share allocation.
Test 8 (Chicago measured layout): 10 of 12 verdicts pass; V2 fails (margin over fixed 0.5 below 2 points); ignoring
the backhaul costs +21-22% there (11ddfb4).

## Outline (13 pages)
1. Introduction (1.25 p): destination age; why the backhaul binds in energy-limited fleets; contributions 1-4.
2. Related work (0.75 p): UAV data collection and AoI; fleet sizing (cite TVT); IAB / relay band splitting
   (throughput); destination vs collection age.
3. System model (1.5 p): fleet, inventory, territories; access link; shared backhaul, one receiver; band split;
   destination age.
4. Delivery delay (2 p): identity; carry law; RBM backhaul delay with limits; n_eff.
5. The split problem (2 p): Proposition 2 and corollaries; separability bound; the closed-form rule.
6. Validation protocol (0.75 p): registered held-out tests, seeds, independent recomputation.
7. Results (3.5 p): cost of ignoring the backhaul; split vs link budgets (probe 9 / test 7 figure); rule vs fixed
   and literature baselines; separability; planners (C4, cluster patrol, SA); measured layout (test 8); robustness
   (shadowing, fading, scheduler).
8. Discussion and limits (0.75 p); Conclusion (0.5 p).

## Figures (planned)
F1 J(beta, K) surface for one instance with the TVT-style point and the optimum. F2 beta* across (g_a, g_b)
(probe 9 / test 7). F3 regret distributions: rule, fixed 0.5 / 0.7, TVT-style, literature rules. F4 RBM delay vs
simulated penalty. F5 separability: K by collection age vs delivered-age K*. F6 Chicago results.

## Remaining work
2. Model justification paragraphs: equal-share FDMA, average path loss, fixed access rate, no MAC overhead,
   backhaul-unaware planners (state as assumptions with the probes that bound their effect).
3. Figures F1-F6 from committed CSVs (scripts in twc/, every number traceable).
4. Literature pass for the related-work section (IAB band splitting, UAV relaying, destination AoI).
5. Draft in Overleaf (separate project from the TVT paper); highlighted-PDF workflow as for TVT.
6. Open theory items: convexity with the stochastic delay (landing cap), comparative statics in g_b.

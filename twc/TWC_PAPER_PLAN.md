# TWC/TCOM paper plan (draft, 30 Nov 2026) -- input to the 15 Dec go/no-go memo

## Working title
Fleet sizing and access/backhaul band split for age-of-information at the ground station in multi-UAV data collection
under a shared energy inventory.

## What the paper would claim (and the evidence for each, as of 30 Nov)
1. Age at the ground station decomposes as age at collection plus mean delivery delay (identity; checked to 0.6% on
   291 runs, carry_check.txt).
2. Carry law: with data ferried to the depot, the mean delay is half the sortie, so
   J_carry(K) = J_collect(K) + (W/2) U/(K P_bar), which pushes the optimal fleet up (E[D]/T_s = 0.48-0.52 on every
   layout; K* up in 39% of 18 instances, analyse_probe7.txt).
3. Backhaul law: a fluid queue per UAV gives E[D] = (T_s/2)(1 - 1/rho)^+ plus a chunk term, with the backhaul shared
   by n_eff UAVs (fixed point). Fit to the simulated relay penalty: correlation 0.82-0.99 (relay_theory_chunk.txt).
4. The access/backhaul split matters and has an interior optimum: ignoring the backhaul (TVT-style design) costs
   +20.1% (test 3, C4), +20.4% / +18.4% (test 4, C4 / cluster patrol) on held-out seeds; optimum interior in 97-99%.
5. Separability: at the right split, sizing the fleet by the TVT collection-age law costs +0.2-0.6% (tests 3-4).
6. A K-robust design rule (split from the model, K by the TVT procedure) costs +1.7-2.6% (test 4, registered);
   the fully ex-ante surrogate design +3.6-6.6% (tests 3-4).
Pending: test 5 (urban backhaul; SA via C4's split; seeds 120-122, 124-125).

## Known weaknesses (to state, or to fix before submission)
- Fleet SIZE barely depends on the channel at the optimal split (claim 5). The channel decides the split, not K.
  A reviewer may read the fleet-sizing part as inherited from the TVT paper. The TWC contribution is the delivery
  model, the split and the separability result; the TVT paper must be cited and not repeated.
- Split misses of the surrogate come from its collection-age model at low access rates (gray band; drift with beta);
  two fixes tried, neither works (dev_beta_diag.py, dev_ovf2_delivery.py).
- Planners: C4 and cluster patrol (both territorial) pass; SA (shared field) only through the transfer test in test 5.
- Channel model: free-space and Al-Hourani average path loss; no fading on the backhaul (probe 5a suggests a level
  effect), equal-share FDMA scheduler (no age-aware scheduling), backhaul-unaware planners.
- One simulator, synthetic layouts. The Chicago layout of the TVT paper could be added cheaply.
- Prior art: in-band access/backhaul splitting is well studied for UAV base stations (throughput objectives).

## Work needed before a submission (rough order)
1. Test 5 results; independent recompute; commit.
2. One age-aware or proportional-fair backhaul scheduler, to show the split result is not an artefact of equal share.
3. Derivation section: identity, carry law, fluid law with n_eff, and a clear statement that separability is
   empirical where the backhaul saturates.
4. Figures: J(beta, K) surface for one instance; loss of the TVT-style design by band and channel; theory vs
   simulation for the relay penalty; separability scatter (K by collection age vs delivered-age K*).
5. Literature section placing the split and destination-age work against UAV IAB / backhaul papers.
6. Decide venue: TWC (channel-prominent via the backhaul path loss and the band split) vs TCOM vs IoT-J.

## Not a 15 Dec submission
Realistic earliest submission: January-February 2027, after the TVT submission, citing it.

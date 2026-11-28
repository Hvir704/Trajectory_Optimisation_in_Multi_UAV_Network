# Held-out test: fleet size under a shared uplink band, planner C4 (registered 28 Nov 2026)

Exploratory TWC feasibility work on branch twc-explore; not part of the TVT paper. Registered before any run: this
file, twc/heldout_link_c4.py and twc/heldout_link_c4_predictions.csv are committed and pushed, with the SHA-256 of
the predictions file in the commit message, before `python twc/heldout_link_c4.py run` is started.

## Question
Does the channel-aware v3.5 territorial surrogate (twc/surrogate_c4_link.py, built on theory_v35.territorial_curve)
predict C4's optimal fleet size, and the shift that a shared uplink band causes, on fields it has not seen?

## Design (fixed now)
- Planner: C4 (run_grid planner "cyc"), coord exclude, replan launch, horizon 12 h after 3 h burn-in, L = 12.6 km;
  everything else as run_grid.one (via twc/run_link.py).
- Cells (9): layouts paper, ring, core x {(M 100, E 1.5 MJ, C1 0.5 Mb/s), (M 100, E 1.5 MJ, C1 1 Mb/s),
  (M 200, E 3 MJ, C1 1 Mb/s)}; SNR0 20 dB; lambda 5 kb/s per sensor, B 50 Mb.
- Seeds: 100, 101, 102, 103, 104 (in no earlier file; checked 28 Nov). 45 instances.
- Links: fixed (every upload at C1, planner rate C1); shared (dyn_env link_model shared_ps, planner rate
  Lambda / H(K) from the finite-source processor-sharing model); reserved (W split among all K airborne UAVs,
  planner rate r(K)).
- K sweep per instance and link: K = 2 .. min(36, max(K_hat over the three links) + 4), and at least 2 .. 12.
  If the simulated optimum is at the top of its sweep, the sweep is extended once by 4 and this is reported.
- Simulated optimum K* = argmin over the swept K of the simulated J (ties: smaller K).

## Predictions
twc/heldout_link_c4_predictions.csv: one row per (instance, link) with K_hat, the stranded count and the full
surrogate curve. Reserved-link predictions are included but are SECONDARY: on the validation cells (seeds 1-2) they
were poor (mean regret 44%).

## Primary metrics and pass thresholds (criterion 2 of the feasibility study)
- P1 shared-band shift within one UAV: |(K_hat_shared - K_hat_fixed) - (K*_shared - K*_fixed)| <= 1.
  Pass: >= 70% of the 45 instances.
- P2 regret of K_hat under the shared link: J_sim(K_hat) / J_sim(K*) - 1. Pass: mean <= 10%.
- P3 K_hat within one UAV of K*, per link (fixed, shared): reported, no threshold.
## Secondary (criteria 1 and 3; descriptive, thresholds stated for the memo)
- S1 J_sim(K*_shared) / J_sim(K*_fixed) and the share of instances with K*_shared != K*_fixed
  (criterion 1 met if the median ratio >= 1.1 and >= 30% move).
- S2 J_sim(K*_reserved) / J_sim(K*_shared) and K*_reserved - K*_shared (criterion 3 met if the median ratio >= 1.5
  or >= 50% of instances move by at least one UAV).
- S3 regret of the reserved-link K_hat (expected poor).
- Measured hover load H vs the product form (overflow-corrected), shared link.

## Note added after registration (28 Nov)
The predictions file has no K_hat for 10 of 135 rows: ring M100 C1 0.5 Mb/s, shared and reserved links, all five
seeds (the surrogate finds no feasible K: a territory's hover share reaches 1). P1 is therefore reported two ways:
over the instances with predictions, and strictly over all 45 with a missing prediction counted as a miss. The pass
threshold applies to the strict count. Nothing else changed; the predictions file is untouched.
Correction: this note was written about one minute after the runs had started (before any result was read) and
was committed only with the results (830ef0b), not before the runs. The strict count is the harsher reading.

## Seen data behind the design
The surrogate and both pass thresholds were chosen after the validation runs on seeds 1-2 (twc/validate_c4.csv,
twc/analyse_c4_v35.py): fixed 8/10 within one UAV, mean regret 9.8%; shared 8/10, mean regret 7.7%; shared shift
8/10. Those numbers are seen-data results; only this test is held out.

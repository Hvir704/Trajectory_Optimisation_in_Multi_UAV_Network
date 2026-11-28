# Held-out test 2: overflow-aware surrogate, C4, shared uplink band (registered 28 Nov 2026)

Exploratory TWC feasibility work on branch twc-explore; not part of the TVT paper. Registered before any run: this
file, twc/heldout2_link_c4.py, twc/surrogate_c4_ovf.py and twc/heldout2_link_c4_predictions.csv are committed and
pushed, with the SHA-256 of the predictions file in the commit message, before `python twc/heldout2_link_c4.py run`.

## Why a second test
Held-out test 1 (HELDOUT_LINK_C4.md, seeds 100-104) passed P2 (mean shared-link regret +5.4%) and failed P1 by one
instance (strict 31/45 = 69% vs 70%), the five misses being instances the surrogate called infeasible because it
had no buffer overflow. The overflow-aware surrogate (twc/surrogate_c4_ovf.py: hover share sum min(lam, B f_i)/R,
cycle-time fixed point, collected-load fixed point for the shared band) was designed on seeds 1-2 and checked post
hoc on seeds 100-104 (now seen): shared shift 36/45, shared regret +6.3%, reserved regret +4.2% (vs +29.1%). This
test checks it on fields it has not seen.

## Design (identical to test 1 except where stated)
- Planner C4 ("cyc"), coord exclude, replan launch, 12 h after 3 h burn-in, L = 12.6 km, via twc/run_link.py.
- Cells (9): paper, ring, core x {(M 100, 1.5 MJ, C1 0.5 Mb/s), (M 100, 1.5 MJ, 1 Mb/s), (M 200, 3 MJ, 1 Mb/s)};
  SNR0 20 dB; lambda 5 kb/s; B 50 Mb.
- Seeds: 105, 106, 107, 108, 109 (in no earlier file; checked 28 Nov). 45 instances. [changed: seeds]
- Links: fixed (planner rate C1), shared (shared_ps, planner rate Lambda / H(K) at the nominal load), reserved
  (planner rate r(K)).
- K sweep: K = 2 .. min(36, max(K_hat over the three links) + 4), at least 2 .. 12; one extension by 4 if an
  optimum is on the top edge. K* = argmin of simulated J (ties: smaller K).
- Predictor: twc/surrogate_c4_ovf.py (c4_curve_ovf). [changed: predictor]

## Primary metrics and pass thresholds
- P1 shared-band shift within one UAV, strict over all 45 (a missing prediction is a miss). Pass >= 70%.
- P2 mean regret of K_hat under the shared link. Pass <= 10%.
- P4 mean regret of K_hat under the reserved link. Pass <= 10%. [new]
- P3 fixed link: within one UAV and regret, reported.
## Secondary
- S1 J shared/fixed at own optima and share moved; S2 J reserved/shared and K*_reserved - K*_shared;
  S4 measured H vs the product form; collected fraction (model, at K_hat) vs 1 - drop_frac (simulation).

## Seen data behind the design
Seeds 1-2 (validate_c4.csv) and 100-104 (heldout_link_c4_runs.csv). Known weakness carried in: core (test 1 mean
shared regret 6.5-13.9% per core cell; unchanged by the overflow model).

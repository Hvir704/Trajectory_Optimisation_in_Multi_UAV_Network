# Age at the ground station: carry law, backhaul law, band split (TWC direction, 29 Nov 2026)

Working notes for a possible TWC/TCOM paper. Every number cites a file on branch twc-explore. Exploratory except
where a registered test is named.

## 1. Setting
TVT model (shared energy inventory U, K airborne UAVs, sortie duration T_s = U/(K P_bar), drop-head buffers, age at
collection A_i(t) = t - t_last,i, objective J = sum_i w_i <A_i>). New: the data must reach a ground station (GS) at the
depot. A visit at time t_v drains sensor i's backlog; the sample is fresh as of t_v and counts at the GS only once
delivered. Destination age: A_i^d(t) = t - max{ t_v : visit delivered by t }.
Delivery modes: carry (at landing); relay in flight over a backhaul band W_b shared by all UAVs (one receiver: no
spatial reuse), FDMA equal share among UAVs with queued data, r_k = (W_b/n) log2(1 + n SNR_b(d_k)), FIFO per UAV,
remaining data delivered at landing. One total band W_t = W_a + W_b; beta = W_a / W_t; access rate
C1 = beta W_t log2(1 + g_a / (beta W_t)), backhaul SNR at distance d = g_b(d) / ((1 - beta) W_t).

## 2. Delay decomposition (identity used throughout)
For one sensor, let visits n = 1, 2, ... occur at t_n with gaps X_n = t_{n+1} - t_n and delivery delays D_n. If
deliveries arrive in visit order, the area under A_i^d over a long window, divided by the window, is
  <A_i^d> = E[X^2]/(2 E[X]) + E[X D]/E[X],
and if X and D are uncorrelated, <A_i^d> = <A_i> + E[D]. Hence J_del = J_collect + sum_i w_i E[D_i].
Check (carry, 291 runs; carry_check.txt): (J_carry - J_collect)/W equals the visit-weighted mean delay to within 0.6%
(median ratio 1.006).

## 3. Carry law
With carry-only delivery, D = (landing time) - t_v. If the visits of a sortie are spread over its working phase and
the out and return commutes are equal, E[D] = T_s/2. Measured (carry_check.txt): E[D]/T_s = 0.48-0.52 on every layout
wherever no sensor is stranded. So
  J_carry(K) = J_collect(K) + (W/2) U / (K P_bar(K)).
The added term decreases in K, so carrying data favours more UAVs; near the collection optimum K_c with curvature
J''(K_c), the shift is about W U / (2 K_c^2 P_bar J''(K_c)). Observed (analyse_probe7.txt, 18 instances at 2 Mb/s):
J* x1.61 (1.41-2.07), K* moves up in 39% (+2 to +18; the large moves on core M200, whose J(K) is flat).

## 4. Backhaul law (relay in flight)
Fluid model for one UAV: data enters its backhaul queue at rate a during the sortie, leaves at rate c, rest flushed at
landing. FIFO: the bit collected at time s is delivered at min(s a/c, T), so D(s) = min(s (rho - 1), T - s),
rho = a/c, and averaging s uniformly over [0, T]:
  E[D] = (T/2) (1 - 1/rho)^+.
(Derivation: crossing at s* = T/rho; (1/T)[(rho - 1) s*^2/2 + (T - s*)^2/2] = (T/2)(1 - 1/rho).)
Limits: rho <= 1 gives collection age; rho -> infinity gives carry. For rho < 1 the delay is the transmission and
queueing of one visit's backlog b (a chunk): M/D/1 sojourn b/c + rho b/(2 c (1 - rho)), capped at T/2.
Per UAV k: a_k = territory load, W_k = territory weight, c_k = harmonic mean over the territory's sensors of
(W_b/n) log2(1 + n SNR_b(d)), and n = n_eff, the expected number of UAVs transmitting at once, solved as the fixed
point n_eff = sum_k min(1, rho_k(n_eff)). (Using n = number of saturated UAVs instead collapses to n = 1 when no UAV
saturates and underpredicts the delay 2-10x: our own error, found on seen data, probe 7c.)
  J_del(K, beta) ~= J_collect(K; C1(beta)) + sum_k W_k min(T_s/2, D_k(K, beta)).
Fit on seen data (relay_theory_chunk.txt): correlation with the simulated penalty 0.82-0.99.

## 5. Band split and separability
J_collect falls as beta grows (faster uploads, less hover); the relay term rises (slower backhaul). Results:
- Seen (probe 7b, 48 instance-configs): interior optimum in 45/48; TVT-style design (beta 0.9, K by collection age)
  +14 to +27% mean.
- Held-out test 3 (C4, seeds 110-114, 120 instance-configs; heldout3_delivery_score.txt; independent recompute
  verify_heldout3.py): TVT-style +20.1% mean (median +14.5%, max +65.3%); interior optimum 99%; surrogate design
  +6.6% mean; given beta*, K by collection age +0.2% mean (separability).
- Why the decisions separate (rho_at_opt.txt, test-3 data): at the optimal split the median territory runs its
  backhaul at rho = 0.24 (p10 0.04, p90 2.17), rho <= 1 in 76%; the delivery penalty at the optimum is a median 5.1%,
  against 40.3% at the TVT-style design. Where rho <= 1 the delay is only the chunk term, small and nearly
  K-independent, so K is set by collection age. Where the backhaul saturates even at the best split (about a quarter
  of cases), the relay term behaves like a scaled carry term and does pull K up, but J(K) is flat near its optimum
  and the loss is still small (P5). The second part is empirical, not derived.
- Design rule: size the fleet by the TVT law (and its local check) at the chosen split; choose the split by the
  backhaul law. Test 3 post hoc: beta from the surrogate + K by simulated collection age +2.5% mean (max +16.8%);
  registered as Q3 in test 4.

## 6. Held-out test 4 (registered 0323c29, 29 Nov 21:04:20 IST)
Two planners (C4, cluster patrol), seeds 115-119, K-robust rule as a verdict. 7480 runs; no edge extension; all ten
verdicts pass; independent recompute (verify_heldout4.py) agrees (heldout4_delivery_score.txt):
| planner | Q1 TVT-style | Q2 interior | Q3 K-robust rule D2 | Q4 surrogate D3 | Q5 separability |
|---|---|---|---|---|---|
| C4 | +20.4% (max +63.2%) | 97% | +2.6% (max +26.0%) | +5.6% (max +27.7%) | +0.6% (max +18.2%) |
| cluster patrol | +18.4% (max +66.2%) | 97% | +1.7% (max +10.0%) | +3.6% (max +23.3%) | +0.6% (max +19.2%) |
Worst cases: split misses (C4 paper M200 at 200 kHz: beta_hat 0.35 vs 0.7, +18-26%); separability fails on a few
ring instances (delivered K* above collection K*, e.g. 4 vs 2, +14-19%), consistent with section 5: where the
backhaul saturates the relay term acts as a scaled carry term and pulls K up.

## 7. Limits
C4 / cluster patrol only (both territorial); one simulator; synthetic layouts; free-space backhaul with a 10 m mast;
equal-share FDMA scheduler (no age-aware scheduling); backhaul-unaware planners; no buffer limit at the UAV; the
access link at a fixed rate (no fading). In-band access/backhaul splitting is well studied for UAV base stations
(throughput objectives); the new elements are the shared energy inventory, fleet sizing, destination age and the
separability result.

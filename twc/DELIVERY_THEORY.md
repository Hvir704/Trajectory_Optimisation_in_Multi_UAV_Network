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

## 7. Held-out test 5 (urban backhaul; C4 and cluster patrol part run in the sandbox)
Seeds 120-122, 124, 125; Al-Hourani urban excess loss on the backhaul; ten of ten verdicts pass for C4 and cluster
patrol (heldout5_delivery_score.txt; independent recompute agrees):
| planner | Q1 TVT-style | Q2 interior | Q3 D2 | Q4 D3 | Q5 separability |
|---|---|---|---|---|---|
| C4 | +20.2% (max +59.4%) | 95% | +3.5% (max +23.3%) | +5.2% (max +37.8%) | +0.7% (max +16.0%) |
| cluster patrol | +18.0% (max +67.9%) | 95% | +1.9% (max +19.6%) | +2.8% (max +28.0%) | +0.5% (max +19.6%) |
SA part (Ryzen; 9ccd054; independent recompute verify_heldout5_sa.py agrees), split = C4's beta_hat: TVT-style
+14.4% (max +44.9%), interior 92%, D2 +2.2% (max +15.3%), separability +0.6% (max +5.4%). 14 of 14 pass.

## 8. Backhaul scheduling (post hoc, probe-7 traces; analyse_sched.txt)
Equal-share FDMA with full power per share beats giving the whole band to one UAV, whether the oldest head-of-line
sample (max-age) or the best channel (best-rate): J* is 4-17% lower (medians over four backhaul settings). Reason:
splitting the band among n UAVs multiplies each one's SNR by n (power pooling), so sum rate rises with n.

## 9. Separability: a sufficient condition (derived)
Fix beta. Write J_del(K) = J_c(K) + R(K) (R = delivery penalty), K_c = argmin J_c, K* = argmin J_del. Then
  J_del(K_c) - J_del(K*) = [R(K_c) - R(K*)] - [J_c(K*) - J_c(K_c)] <= R(K_c) - R(K*).
If R is L-Lipschitz in K on an interval containing K_c and K*, and J_c(K) - J_c(K_c) >= (kappa/2)(K - K_c)^2 there,
then with d = |K* - K_c|,
  J_del(K_c) - J_del(K*) <= L d - kappa d^2 / 2 <= L^2 / (2 kappa).
So sizing by collection age is near-optimal whenever the delivery penalty varies slowly in K compared with the
curvature of collection age. By section 4, when every territory has rho_k <= 1 the penalty is the chunk term, whose
K-dependence comes only through the chunk size b = lambda 2 J_served/W and n_eff: L is small. When territories
saturate, R behaves like (W/2) U / (K P_bar) (carry), with L ~ W U / (2 K^2 P_bar): this pulls K up when J_c is flat.
Check on tests 4-5 (C4 and cluster patrol, at beta*; window K_c, K* +- 3; discrete L and kappa): the bound holds in
every case (it is a proof); L^2/(2 kappa) < 1% in 53-56% of configurations, and there the regret is 0.00%; it is >= 5%
in 34-35%, where the mean regret is 1.8% (the bound is loose there). Mean regret 0.63-0.64%, max 19.6%. 7 and 24
configurations skipped (fewer than two K values with relay rows at beta*). Computed inline 30 Nov; to be scripted.

## 10. Analytical split rule (frozen in split_rule.py; held-out test 6 registered 959471c)
D2 needs the collection-age surrogate at every beta. The analytical rule needs only the TVT procedure at beta = 0.9:
K0 and J0 = J_c(0.9, K0). At fixed K0, a lower access rate C1 lengthens each visit: the hover fraction of an
airborne UAV is h(beta) = Lambda / (K0 C1(beta)) (fleet offered load over fleet upload rate), capped at 0.95. By the
TVT productive-fraction corollary (cor:pbar), the fraction of the energy budget spent moving between sensors is
f(beta) = 1 - h - t_c K0 (Pf + (Ph - Pf) h)/U, t_c the round-trip commute time to the territory centroids. Collection
age scales inversely with f, anchored at 0.9: J_c(beta) = J0 f(0.9)/f(beta). The rule minimises
J_c(beta) + R(beta) over the beta grid with R from section 4 at K0, then sets K by collection age at the chosen beta
(the separability result). The 1/f scaling is a modelling assumption, not derived; anchoring removes its constant.
Seen data (tests 3-5; dev_anchor_rule_energy.txt): mean regret +2.5% to +3.4% per planner and test, against D2
+1.7% to +3.5%; beta_A = beta* in 38-48%. Test-5 C4 and cluster-patrol data (240 configurations): 80% of misses are one grid step;
one step too low costs +6.7% mean (53 cases), one step too high +1.7% (64), two or more too low +9.6% (14): the rule's
errors toward a smaller access share are the expensive ones. Without the
commute term (hover only) the rule is worse (dev_anchor_rule_hover.txt). Test 6: suburban and dense-urban backhaul
(not used in development), seeds 126-129 and 150, pass if mean regret <= 4% per planner.
Result (8c76f29; independent recompute verify_heldout6.py agrees): C4 +2.8% (max +21.1%), cluster patrol +2.2% (max
+19.2%), against D2 +2.6% / +1.7%; Q1-Q5 replicate (TVT-style +20.2% / +18.3%, separability +0.6% / +0.6%). The same
miss asymmetry: one grid step too low +5.6% mean, one too high +2.0%. Post hoc on test-5 SA data (not a verdict):
+2.4% (D2 +2.2%).

## 10b. Continuous backhaul delay (RBM), baselines, and the split rule across link budgets
Defect in section 4's delay: the M/D/1 term (below rho = 1, capped at T_s/2) and the fluid law (above) do not meet at
rho = 1, so the modelled J(beta) jumps (up to 16% of its value; unimodal in 8 of 24 test-4 configurations, against
23 of 24 simulated curves). Replacement (delay_rbm.py): the backlog of territory k is a reflected Brownian motion
from 0 with drift a - c and variance rate a b (Poisson chunks of b bits), and
  D = (1/T) int_0^T min((E[Q(s)] + b)/c, T - s) ds,
  P(Q(s) > z) = 1 - Phi((z - mu s)/(sigma sqrt s)) + exp(2 mu z/sigma^2) Phi((-z - mu s)/(sigma sqrt s)).
No fitted constant; sigma -> 0 with a > c gives the fluid law, T -> infinity with a < c gives the M/D/1 sojourn
b/c + a b/(2 c (c - a)); continuous in rho. Seen data: penalty log-correlation 0.847 (old 0.837), median
predicted/simulated 1.11 (old 1.20), model curve unimodal 22/24.
Baselines (baseline_splits.txt, tests 3-6): the relay-literature rules (two-hop rate balance, fleet throughput
balance, load balance) cost +62% to +128%; they size the backhaul for throughput, not for age. A fixed equal split
costs +2.9%, close to our rules, because tests 3-6 kept beta* in 0.35-0.7.
Probe 9 (seen seeds; analyse_probe9.txt) and held-out test 7 (HELDOUT7_DELIVERY.md, seeds 181-185, 2880
instance-configs, beee3e6): with the sensor link budget g_a 1e7-1e9 and the backhaul g_b 1e7-1e10, beta* moves from
0.35-0.5 to 0.7-0.9 and no fixed split is good everywhere. Test 7: rule v2 (RBM delay) +1.7% / +1.6% (C4 / cluster
patrol), fixed 0.5 +5.1% / +5.7%, fixed 0.7 (best fixed in hindsight on probe 9) +3.1% / +3.1%, TVT-style +16.3% /
+15.4%; worst case rule 25% / 23% against 41% / 37% for fixed 0.7. All 12 verdicts pass; independent recompute
agrees. The rule's gain over the best fixed split is modest on average (about 1.5 points) and comes mostly from
avoiding large losses.

## 11. Limits
C4 / cluster patrol only (both territorial); one simulator; synthetic layouts; free-space or Al-Hourani average excess loss on the backhaul (no fading) with a 10 m mast;
equal-share FDMA scheduler (age-weighted concurrent shares under test, post hoc); backhaul-unaware planners; no buffer limit at the UAV; the
access link at a fixed rate (no fading). In-band access/backhaul splitting is well studied for UAV base stations
(throughput objectives); the new elements are the shared energy inventory, fleet sizing, destination age and the
separability result.

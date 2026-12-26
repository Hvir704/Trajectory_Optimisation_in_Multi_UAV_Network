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
Test 8 (Chicago measured layout, 93 nodes, 41.1 km; seeds 186-190; 1440 instance-configs; 11ddfb4): 10 of 12
verdicts pass. Rule +1.8% / +1.1% (C4 / cluster patrol); here the best fixed split is 0.5 (+3.2% / +2.3%) and 0.7 is
worse (+4.6% / +3.6%), the reverse of test 7. The rule beats both, but its margin over 0.5 (1.40 / 1.22 points) misses
the registered 2.0-point bar (V2 FAIL). TVT-style design +22.4% / +21.0% (max +68.5%), larger than on the synthetic
fields; separability +0.1% / +0.0%. Across tests 7-8 the best fixed split changes with the layout (0.7 vs 0.5),
which is the case for a rule; the rule's average margin over the right fixed split is 1.2-1.5 points.

## 10c. Structure of the optimal split (derived; fluid backhaul)
Model: J(beta) = J_c(beta) + R(beta), J_c(beta) = kappa / f(beta), f(beta) = 1 - a - (1 + b') h(beta),
h(beta) = Lambda / (K C1(beta)), a = t_c K Pf / U, b' = t_c K (Ph - Pf) / U, kappa > 0; fluid backhaul
R(beta) = (T/2) sum_k W_k (1 - c_k(beta)/a_k)^+, c_k = harmonic mean over territory k's sensors of
r_i(beta) = (x/n) log2(1 + n g_i / x), x = (1 - beta) W_t.
Assumptions: (A1) T = T_s and (A2) n = n_eff held at their values near the optimum; (A3) on the interval considered
h < 0.95 and f > 0.02 (no hover or energy cap binds).
Proposition 2. Under (A1)-(A3), J is strictly convex in beta, so the optimal split is unique and is characterised by
  -J_c'(beta*) in the subdifferential of R at beta*, i.e. kappa f'(beta*)/f(beta*)^2 = (T/2) sum_{k saturated} (W_k/a_k) |c_k'(beta*)|
(with the usual one-sided version at a kink where a territory enters saturation).
Proof. (i) C(x) = x log2(1 + g/x) has C'' = -g^2 / (x (x + g)^2 ln 2) < 0: C1(beta) is increasing and concave, and so
is each r_i as a function of x, hence concave and decreasing in beta (x affine in beta). (ii) h = Lambda/(K C1) is
convex and decreasing (reciprocal of a positive concave function); f is affine in h, hence concave and increasing;
J_c = kappa/f has (1/f)'' = (2 f'^2 - f f'')/f^3 > 0: strictly convex and decreasing. (iii) The harmonic mean is
concave and nondecreasing in each argument on the positive orthant, so c_k is concave and decreasing in beta;
1 - c_k/a_k is convex and increasing; its positive part is convex and nondecreasing. (iv) A sum of convex functions
with one strictly convex term is strictly convex. QED.
Corollary (limits of the backhaul). As g_b -> 0 every c_k -> 0 and c_k' -> 0, so R -> (T/2) sum_k W_k (carry) with
R' -> 0 and J is decreasing: beta* goes to the access-heavy end. As g_b -> infinity no territory saturates except as
beta -> 1, so R' = 0 on any interval bounded away from 1 and again beta* goes to the access-heavy end. The TVT-style
split is therefore optimal only in the two limits (relaying useless, or backhaul abundant); in between beta* dips,
and that is where ignoring the backhaul costs most. Model check (old delay; paper M100 s115): beta* 0.95 at
g_b = 1e5, 0.40 at 1e6, rising to about 0.85 at 1e11.
Corollary (where saturation starts). With R = 0 until the first territory saturates at beta_1, J is decreasing on
(0, beta_1], so beta* >= beta_1 in the fluid model: the backhaul must be at least just saturated at the optimum. The
"load balance" baseline (largest beta whose backhaul carries the load) is this lower bound, which is why it errs low
(+62% on tests 3-6).
What is not proved. (a) With the stochastic RBM delay, E[Q_s] is convex and nondecreasing in the drift a - c (Q_s is
a maximum of functions affine in the drift, path by path), so (E[Q_s] + b)/c is convex and decreasing in c; but the
cap at landing, min(., T - s), can make the time-averaged delay non-convex in c (in the fluid case the cap integrates
out to an affine function of c; in general a boundary term of indefinite sign remains). Numerically the full model
curve is unimodal in 22 of 24 test-4 configurations. (b) (A1)-(A2): with T_s and n_eff varying, the fluid model curve
is unimodal in 20 of 24. (c) The rule needs the stochastic term: with the fluid delay alone it costs +3.6% / +2.7%
(tests 3-6 / probe 9) against +2.2% / +1.8% with the RBM delay (dev_fluid_rule.txt). So Proposition 2 explains the
structure (unique optimum, the limits, why throughput-based rules err low) but the rule in use is not covered by it
alone.
Comparative statics (heuristic, not proved). Higher sensor link budget g_a lowers |J_c'| (C1'/C1^2 falls at high
SNR), so beta* falls; seen in probe 9 (beta* mostly 0.7-0.9 at g_a 1e7, 0.5-0.7 at 1e9). In g_b the two effects
(larger |c_k'| on the saturated set, fewer saturated territories) oppose; over 1e7-1e10 the second wins in probe 9.

## 10d. Choosing by an imperfect model: why the split tolerates model error and the fleet size does not
Proposition 6. Let X be a finite set of candidates, J the true objective and J^ = J + e a model of it. If x^ minimises
J^ and x* minimises J, then
  J(x^) - J(x*) <= e(x*) - e(x^) <= osc_X(e) := max_X e - min_X e.
Proof: J(x^) - J(x*) = [J^(x^) - J^(x*)] + [e(x*) - e(x^)] and the first bracket is <= 0. QED.
Errors common to all candidates cost nothing; only their spread over the candidates matters.
Corollary 6a (multiplicative error). If the delivery penalty is modelled as R^ = (1 + delta) R with a constant delta
and the collection age is exact, the split step (X = beta grid at K0) costs at most |delta| osc_beta R(., K0) and the
fleet-size step (X = K grid at beta_A) at most |delta| osc_K R(beta_A, .).
Corollary 6b (weak backhaul). As g_b -> 0, osc_beta R -> 0 (Corollary 1: R' -> 0) while R -> (W/2) U/(K P_bar)
(carry law), so osc_K R tends to (W/2)(U/P_bar)(1/K_min - 1/K_max) > 0. The same relative model error is harmless for
the split and costly for the fleet size; at strong backhaul the roles are closer.
Check on test 10 (seen; check_osc_bound.txt, every 7th configuration, model = simulated collection age + RBM
penalty): the bound holds in 138 of 138 configurations for both steps (it is a proof; it is loose by about 10x).
osc_K R / J* is 48-121% at g_b 1e4-1e6 against osc_beta R / J* of 3-33%; at 1e8-1e10 osc_K R is 2-28% and osc_beta R
14-29%. Realised regret on core at 1e4: split 0.55%, fleet size 8.07%. This explains test 10: v3's fleet-size step
inherited the model's error where the penalty varies most with K.

## 10e. Test 11: the corrected model in both steps (registered 1637cd2; results 0d9f2cb)
Rule v4 = closed-form split + delivery-aware fleet size, both with delay_rbm2 (upload time b/C1, tour-limited
sortie, path-averaged drain rate). 10-point split grid; half-duplex relay rows alongside full duplex; 960 configs.
Score (Ryzen) and independent recompute (verify_heldout11.txt) agree on every value.
| verdict | C4 | cluster patrol |
|---|---|---|
| Y1 v4 mean regret <= 2.5% | +2.68% FAIL | +1.81% PASS |
| Y2 v2 - v4 at g_b <= 1e6 >= 1.0 pt | +1.74 PASS | +2.61 PASS |
| Y3 v2 - v4 at g_b >= 1e8 >= -0.3 pt | -0.55 FAIL | -0.50 FAIL |
| Y4 max v4 < max v2 | 22.5 < 34.6 PASS | 25.2 < 33.8 PASS |
| Y5 6-point grid within 2% | +0.98% PASS | +0.43% PASS |
| Y6 HD: TVT >= 10%, v4 <= 3% | 13.7%, 2.99% PASS | 12.8%, 2.18% PASS |
Secondary: v2 +3.28% / +2.87%; TVT-style (full duplex) +14.0% / +13.1%; share of configs with v4 regret <= 5%: 82% /
88% (v2 77% / 80%). Half duplex gives a lower age than full duplex in 2617 of 108800 run pairs, by at most 0.15%
(equal sharing gives the other UAVs more band while one is blocked): not monotone; the averages move under 1 point.
Post hoc diagnosis (diag_t11_strong.txt; no rule change on these seeds): at g_b >= 1e8 the v4 - v2 difference is all
in the split step (+0.60 / +0.54 points; fleet step -0.05 / -0.04). Both rules over-allocate access there (mean
beta - beta*: v2 +0.071, v4 +0.085); the upload-time term pushes v4 higher in 80 of the 88 configs where the splits
differ; losses concentrate on paper and ring. At g_b <= 1e6 the fleet step gives 1.23 / 1.83 of the 1.74 / 2.61 points.
Reading: the corrected delay model fixed the fleet-size step (test 10's failure); the remaining error is the shared
collection-age scaling J_c ~ 1/f(beta), which is not derived. That is the next target (development on tests 9-11,
then a new registered test).

## 10f. Transmitter count seen while transmitting (rule v5; test 12 registered a46f49f)
Diagnosis on test 11 (seen; diag_anchor.txt): at strong backhaul the penalty model underpredicts (median model/sim
0.54-0.88 by split) and the anchor's collection age is close (within 6% at beta >= 0.35); substituting either
simulated term cuts the split error from 2.92% to about 1.2%. Not the simulator's 2 s step (probe_dt.txt, < 0.1
point from dt 2 -> 0.25 s). Cause: delay_rbm2 gives every territory the rate at n = sum_j min(1, rho_j), the
time-average number of transmitters. A territory that is transmitting sees itself plus the others that transmit at
that moment, n_k = 1 + sum_{j != k} min(1, rho_j) (independence assumed); n_k - n = 1 - min(1, rho_k) >= 0, zero at
saturation. delay_rbm3(ncond=True): mean |log(model/sim)| at strong backhaul 0.539 -> 0.344; weak unchanged.
Rule v5 = v4 with n_k. Seen data: test 11 C4 2.35 -> 1.77%, cluster patrol 2.08 -> 1.45% (half sample); dry run of
the test-12 scorer on all of test 11 (dry_run_t11_score.txt, after the bars were written): v5 1.99% / 1.16%, strong
backhaul gain over v4 1.39 / 1.26 points, over v2 0.84 / 0.76. Test 10 (seen): smaller gain for C4 (1.83 -> 1.76%).

## 10g. Test 12 result (registered a46f49f; results ab0ce22): 12 of 12 pass
Ryzen score and independent recompute (verify_heldout12.txt) agree on every value.
| verdict | C4 | cluster patrol |
|---|---|---|
| Z1 v5 mean <= 2.5% | 2.02% | 1.19% |
| Z2 v4 - v5 at g_b >= 1e8 >= 0.3 | +0.83 | +1.20 |
| Z3 v4 - v5 at g_b <= 1e6 >= -0.2 | -0.00 | -0.00 |
| Z4 v2 - v5 at g_b >= 1e8 >= -0.3 | +0.74 | +0.77 |
| Z5 max v5 < max v2 | 22.7 < 38.0 | 22.8 < 25.2 |
| Z6 half duplex v5 <= 3% | 2.18% | 1.43% |
Secondary: v4 2.44% (max 17.0) / 1.79% (max 22.8); v2 3.01% / 2.88%; TVT-style 13.6% / 13.1% (HD 13.3 / 12.8);
share of configs with regret <= 5%: v5 87% / 94%, v4 83% / 89%, v2 79% / 82%. C4's worst case is worse under v5
(22.7%) than under v4 (17.0%): one grid step of the split (0.6 vs 0.5) at W_t = 200 kHz, g_b = 1e8, paper layout,
where neighbouring splits differ by up to 23%. Test 12 is v5's only held-out evidence (developed on tests 9-11).

## 10h. Positioning bound (probe_position.txt; seen seed 216, development only)
Oracle: a UAV farther from the GS than its territory's nearest visited sensor transmits at that sensor's distance,
at no cost in time, energy or collection. Gain at the best split, fleet at the test-12 optimum, C4, M = 100,
g_a = 1e8, 3 layouts x 2 W_t x g_b {1e4, 1e6, 1e8}: median 1.4%, range 0-35% (core 1 MHz g_b 1e4: 34.6%; paper
15-16% at g_b 1e6; ring <= 0.4%). Upper bound only: real repositioning costs time and energy. Decision: limitation
and future work in this paper, with the bound; a backhaul-aware planner is a separate project.

## 10i. Test 13 result (Chicago, fs + urban; registered be994ab; results 2c8b8ac): 11 of 12 pass
Ryzen score and independent recompute (verify_heldout13.txt) agree on every value. 720 configs per planner (the
protocol text said 1440: miscount, HELDOUT13_ERRATUM.md; design as registered; no edge extension).
| verdict | C4 | cluster patrol |
|---|---|---|
| W1 v5 mean <= 3% | 3.04% FAIL | 1.19% |
| W2 v2 - v5 >= -0.3 | +0.52 | +0.91 |
| W3 same, urban | +0.51 | +0.91 |
| W4 v4 - v5 >= -0.2 | +0.60 | +0.91 |
| W5 max v5 < max v2 | 16.1 < 24.1 | 10.1 < 17.4 |
| W6 TVT-style >= 10% | 19.1% | 17.1% |
Best fixed split 0.6: 3.68% / 2.54%. Paired: v5 better than v2 in 35% / 37% of configs, worse in 30% / 28%.
Post hoc (diag_t13.txt): C4's loss is at g_b <= 1e7 with the 3.46 and 6.53 MJ inventories (5.7%, 5.1%), where v5 equals
v2 (3.94 vs 3.95 at g_b <= 1e7); optimal split chosen in only 19-36% of configs on the 10-point grid; at strong
backhaul the access bias persists (+0.085 / +0.079) at lower cost (2.1% / 0.8%). Open: the weak-backhaul,
small-fleet regime on the measured layout, and the residual access bias.

## 10j. Theory added 6 Dec (paper: Lemma lem:cap, Proposition prop:unimodal, transmitter-count check)
- Capped delay: E[D] = (1/T) int min{g(s,c), T-s} ds, g = (E[Q(s)]+b)/c. E[D] nonincreasing in c; with s* the single
  crossing g(s*) = T - s*, E[D]'' = (1/T)[int_0^{s*} g_cc ds - g_c(s*)^2/(1+g_s(s*))]. Exact (check_cap_identity.txt:
  max relative gap 3.8e-4 vs finite differences). Fluid limit: the two terms cancel (affine delay). Scan of 300
  random (rho, b/(cT), T) (scan_cap_convexity.txt): concave only for rho > 1; materially (< -0.05 |D'|/c) only for
  b/(cT) >= 0.17.
- Single crossing: J = J_c + R, J_c strictly decreasing convex, R' changes sign at most once (- to +); if
  R'' >= -(J_c''/|J_c'|) R' wherever R' > 0, J' changes sign once -> unimodal. Convex R is a special case.
  check_unimodal.txt (test-11 curves, v4 model): modelled J unimodal 958/960; discrete condition 860/960; 0 violations.
- Simulated J (diag_jc_monotone.txt): unimodal within 2% in 75% at K0 (82% best K); 194 of 242 exceptions are
  non-monotone simulated collection age (C4 on paper/ring re-plans); rule v4 regret there 3.39% vs 1.83% elsewhere.
  This is the main residual error source the model cannot capture.
- Transmitter count (probe_ncount.txt, seed 216): seen/independence prediction median 1.025 (0.960-1.205, 30 cases);
  seen/time average up to 5.2.

## 10k. Rule v6: joint (split, fleet) from collection age + delay model (tests 14-15 registered d72b641)
(beta_A, K_A) = argmin J_c(beta, K) + R_hat(beta, K) over candidates; J_c from the collection-age procedure at every
split; R_hat = Algorithm 1's corrected model (n_k). Motivation: diag_jc_monotone (planner's collection age not
monotone in beta). Seen data: split-step-only version (dev_v6_rule_t12/t13) 0.51/0.66% (t12), 0.87/0.35% (t13), but
its dry run on seed 216 failed U2-U4 for the cluster patrol (weak backhaul); joint version (dev_v6j_rule_*):
0.40/0.19% (t12), 0.87/0.37% (t13); dry runs on seeds 216, 221 pass all bars (bars written for the first version,
kept). Test 14 = test 12's design, seeds 226-230, verdicts U1-U6; test 15 = test 13's design, seeds 231-235, V1-V6.
Cost: collection age needed at every candidate split; |B| x |K| model evaluations.

## 10l. Tests 14-15 results (rule v6): 24 of 24 pass
Test 14 (synthetic; recompute matches): v6 0.54% / 0.27% (v5 2.08 / 1.20, v2 2.79 / 2.51); max 8.7 / 4.5 (v5 20.7 / 16.0);
HD 0.70 / 0.40; TVT 12.9 / 12.5; within 1%: 85% / 91% of configs. Test 15 (Chicago, fs + urban): v6 0.58% / 0.36%
(v5 2.44 / 1.25, v2 3.07 / 2.10); g_b <= 1e7 gain over v5 2.01 / 0.97; max 10.1 / 8.5 (v5 21.7 / 8.9); TVT 19.8 / 17.3.
v6 below 1.2% in every backhaul band of both tests. Planner comparison (compare_planners_t14/t15.txt): C4's delivered
age at its own optimum is a median 11.7% / 13.9% below the cluster patrol's (479/480, 720/720 configs).
Paper: v6 is now Algorithm 1; v5 = anchored variant; v2 = basic rule. Totals: 13 tests, 12700 configs, 141 verdicts,
10 failed.

## 10m. When the backhaul moves the fleet size (8 Dec; paper Proposition prop:fleet; check_fleet_backhaul.py)
Symmetric fluid model at a fixed split: K equal territories (load Lam/K, weight W/K), one backhaul SNR S = gam g_b/W_b
at a representative distance, sortie T(K) = U/(K Pbar) = U/(Pf K + H0) with H0 = (Ph - Pf) Lam/C1 (Pbar with the
uncapped hover share h = Lam/(K C1)). If every territory is saturated, n = n_k = K and rho = Lam/(W_b log2(1 + K S)),
so the saturated branch is self-consistent exactly when W_b log2(1 + K S) <= Lam; otherwise the fluid delay is zero:
    R(K) = (W/2) T(K) (1 - (W_b/Lam) log2(1 + K S))^+ .
(1) R nonincreasing in K, so every minimiser of J = J_c + R is >= K_c (K_c unique). General form, any R >= 0:
    J(K_c) - J(K*) <= R(K_c) - R(K*) <= R(K_c).
(2) K_c minimises J if W_b log2(1 + K_c S) >= Lam, i.e. g_b >= g_b^sep = (W_b/(gam K_c)) (2^(Lam/W_b) - 1); only then
    for continuous K and J_c differentiable at K_c (R'(K_c) < 0 otherwise).
(3) d2R/dK dg_b = (W gam U/(2 Lam ln2)) (Pf K^2 S - H0)/((Pf K + H0)^2 (1 + K S)^2) where saturated; with the kink
    cases (only one g_b saturated: difference = -R(K, g_b), nondecreasing by (1)), J has increasing differences in
    (K, g_b) if K^2 S >= H0/Pf at every saturated pair, so the smallest minimiser is nonincreasing in g_b (Topkis).
    Where K S is small (power-limited backhaul) each added UAV adds transmit power and a stronger backhaul can favour
    a larger fleet; H0/(Pf K) = (Ph - Pf) h/Pf <= h/3 for Pf = 300 W, Ph = 400 W.
(4) J = J_c + (W/2) T + G, G = -(W/2) T min{1, (W_b/Lam) log2(1 + K S)}; G nondecreasing in K iff, where saturated,
    d/dK [T ln(1 + K S)] <= 0, i.e. (1 + x) ln(1 + x)/x >= 1 + H0/(Pf K), x = K S. Then the smallest minimiser is
    <= K_carry.
Model check (check_fleet_backhaul_A.txt; 2625 random parameter sets, K 1..80, 37 values of g_b): (1), (4) and the
sufficient part of (2) hold in every case; saturated at K_c -> K* > K_c in 64.7% on the integer grid; the condition
of (3) fails somewhere in 2622 sets yet the integer K* never rises with g_b; continuous K rises by at most 0.0066 UAV
(14 of 693 sets above 1e-3). (4) also never failed where its condition fails.
Data check, post hoc on scored tests 14 and 15 (check_fleet_backhaul_t14/t15.txt; relay mode, every split; 9600 +
14400 configurations; K_c, K*, K_carry = simulated collection, GS-side and carry optima):
  | test, planner | K* >= K_c | K* <= K_carry | P2 unsat: K_c costs >1% (mean, max) | P2 sat: >1% (mean, max) | K* rises with g_b |
  |---|---|---|---|---|---|
  | 14 cluster | 99.5% | 99.8% | 0.1% (0.01, 4.1) | 29.2% (1.88, 40.7) | 0.3% |
  | 14 C4 | 99.5% | 99.5% | 0.2% (0.01, 4.6) | 22.4% (1.22, 37.9) | 0.4% |
  | 15 cluster | 99.7% | 99.9% | 0.1% (0.00, 2.0) | 15.9% (0.82, 11.4) | 0.1% |
  | 15 C4 | 97.4% | 96.3% | 0.6% (0.02, 2.4) | 15.9% (0.79, 18.2) | 3.6% |
  P2 = corrected-model per-territory rates (mean over the territory's sensors) at n_k, saturated if any rho_k > 1.
  P1 = closed form of (2) with S at the median sensor distance: unsaturated >1% in 0.2/0.3% (test 14), 1.6/2.7%
  (test 15, Chicago: unequal territories); saturated 30.1/23.0% and 17.7/16.8%.
  Reading: the proposition's sharp prediction (no saturated territory at K_c -> collection sizing is optimal) holds
  in the simulator; saturation is necessary but not sufficient for the integer optimum to move (16-29%).

## 10n. Corollary cor:sat fails at strong backhaul; the stochastic delay explains it (10 Dec; Proposition prop:below)
Finding (post hoc, tests 14-15; check_beta1.py, check_joint_optimum.py): with beta_1 = first grid split with
max_k rho_k > 1 at K_c(beta) (corrected-model per-territory rates at n_k), beta* >= beta_1 in 63-66% per test and
planner: 77-100% at g_b <= 1e7, 0-41% at g_b >= 1e8 (1e10: 0-5%). The same holds with n = K (all transmitting):
at g_b 1e8 / 1e10, beta* < beta_1 in 46/41 (cluster) and 49/40 (C4) of the configurations where beta_1 exists
(inline check, 10 Dec, not saved as a file). Where no territory saturates up to 0.9 (21-25%), beta = 0.9 costs
3.4-6.1% and beta* averages 0.61-0.69. Example (test 14, C4, ring M200 s227, W_t 200 kHz, g_b 1e10): rho 0.81 at
beta 0.6 (beta*, J/J_c 1.15), 1.32 at 0.7 (J/J_c 1.38).
Cause: the stochastic backhaul delay below saturation is positive and rises with beta (Lemma lem:cap: E[D]
nonincreasing in c; c_k decreasing in beta), while the fluid delay is zero there.
Proposition (paper prop:below), under (A1)-(A3), J = J_c + R_b quasiconvex, J_c = kappa_0/f:
  -J_c'/J_c = (1 + b') h eps / f,  eps = d ln C1/d beta = (1/beta)(1 - x/((1 + x) ln(1 + x))), x = g_a/(beta W_t);
  beta* < beta_1 if R_b'(beta_1-) > -J_c'(beta_1); beta* >= beta_1 if <.
  Below saturation R_b' >= sum_k W_k (s_k*/T) b |c_k'|/c_k^2 > 0 (from dE[D]/dc = (1/T) int_0^{s*} g_c ds and
  g_c <= -b/c^2). Upload term b/C1 counted with J_c.
Check (check_below.txt): eps vs differences max gap 3.6e-7; bound holds in 150 random cases, slope/bound median 23.
Data: ordered by the hover share h = Lam/(K_c C1(beta_1)), beta* >= beta_1 in 6-15% of the lowest quarter and 100% of
the highest (check_beta1_t14/t15.txt). Reading: Corollary cor:sat is the weak-backhaul (large-hover-share) regime and
the limit b -> 0; at strong backhaul the optimum stops short of saturation.
Joint optimum (check_joint_optimum_t14/t15.txt): K* = K_c(beta*) in 80-96%; K* > K_c almost only where the model
finds a saturated territory at (beta*, K_c(beta*)) (93/94, 55/56, 29/29, 45/49 of the moves).

## 10o. Square-root margin of the backhaul load at the optimal split: exact in its model, NEGATIVE in the simulator
(10 Dec; check_sqrt_margin.py; not in the paper)
Symmetric territories, stationary RBM backlog (variance rate a b), no landing cap, a, b, T fixed in beta:
    R_b = (W b/c)(2 - rho)/(2(1 - rho)),  R_b' = (W b/c) eps_c [1/2 + 1/(2(1 - rho)^2)],  eps_c = |d ln c/d beta|;
FOC R_b' = -J_c' gives  1 - rho* = (2 Gamma - 1)^(-1/2),  Gamma = c |J_c'|/(W b eps_c)  (Gamma > 1).
Gamma -> infinity (large hover-share slope or small chunk) gives rho* -> 1, the fluid Corollary cor:sat.
Model check (check_sqrt_margin_A.txt): 284 random symmetric cases, identity holds to 1.3e-3 (grid); with the
finite-horizon capped RBM delay the optimum's margin equals the stationary prediction (median ratio 1.00).
Simulator check (post hoc, tests 14-15; interior beta*, no saturated territory at (beta*, K*); Gamma from the binding
territory, chunk as in delay_rbm3):
  J_c' from (14) of the paper (check_sqrt_margin_t14/t15.txt): Spearman(predicted, observed 1 - rho) -0.07 to 0.08;
  observed/predicted margin median 1.58-1.79; predicted value inside the bracket of the two neighbouring grid splits in
  11-24%; mostly predicts a heavier load than the simulator's optimum uses.
  J_c' from the simulated collection curve (..._sim.txt): Spearman 0.45 / 0.29 (cluster patrol), -0.01 / 0.07 (C4);
  ratio median 1.36-1.90; inside the bracket 19-30%.
Reading: the law describes the model, not the simulator: the simulator's optimum keeps 1.4-1.9 times more headroom
than the stationary chunk model implies, so the sub-saturation delay in the simulator is larger than that model's
(unequal territories, rates that vary along the path, chunk variability are candidate causes; not separated).
Algorithm 1 uses the full corrected model and is unaffected. Not put in the paper.

## 10p. Baselines at a matched simulation budget (10 Dec; post hoc on scored tests 14-15; baselines_budget.py,
baselines_screen.py)
Cost of a method = distinct (split, fleet size) grid points it simulates for one design question; one simulator run
gives collection age and, by trace replay through the backhaul model, GS-side age. Values looked up in the runs files.
Full sets (baselines_budget_t14/t15.txt; coordinate-descent variants in *_coord.txt). Mean regret % (max), runs:
  | method | t14 cluster | t14 C4 | t15 cluster | t15 C4 | runs t14 / t15 |
  |---|---|---|---|---|---|
  | Algorithm 1 | 0.27 (4.5) | 0.54 (8.7) | 0.36 (8.5) | 0.58 (10.1) | 113 / 130 |
  | anchored | 1.20 | 2.08 | 1.25 | 2.44 | 20 / 25 |
  | coordinate descent from 0.7 | 0.12 (10.2) | 0.30 (11.0) | 0.11 (12.4) | 0.29 (13.1) | 29 / 33 |
  | hill climbing (4-neighbourhood) | 18.3 | 22.4 | 0.27 | 0.69 | 13 / 11 |
  | random 20 / 40 | 5.94 / 2.09 | 6.19 / 2.43 | 4.30 / 1.54 | 4.86 / 2.02 | 20 / 40 |
  | Bayesian opt. 20 / 40 | 1.98 / 0.11 | 2.25 / 0.25 | 0.93 / 0.08 | 1.20 / 0.16 | 20 / 40 |
  | fixed 0.7 + simulated fleet | 3.19 | 4.32 | 3.87 | 5.33 | 11 / 13 |
  Coordinate descent from other starts (0.5, 0.9, the anchored or basic rule's split): 0.08-0.67% mean, 29-43 runs.
FINDING (against the paper's current framing): with the simulator in hand, plain coordinate descent on simulated
GS-side age beats Algorithm 1 in mean regret with about a quarter of its runs; Bayesian optimisation with 40 runs also
beats it. Algorithm 1 keeps a smaller worst case (4.5-10.1% vs 10.2-13.1%).
Model-screened simulation (baselines_screen_t14/t15.txt; a random quarter of the design questions, seed 16; a first
run that took every fourth question in sorted order picked only g_b = 1e4 and is kept as
baselines_screen_t14_every4th_SUPERSEDED.txt): simulate the collection curve at 0.9, rank every grid point by the
anchored surface J_c(0.9, K) f_K(0.9)/f_K(beta) + R_hat (corrected model, n_k), simulate the m best, keep the best.
  | method (runs t14 / t15) | t14 cluster | t14 C4 | t15 cluster | t15 C4 |
  |---|---|---|---|---|
  | Algorithm 1 (114 / 127) | 0.21 (4.0) | 0.56 (8.7) | 0.43 (8.1) | 0.48 (5.4) |
  | coordinate descent (29 / 33) | 0.11 (4.8) | 0.18 (11.0) | 0.12 (12.1) | 0.26 (9.7) |
  | model surface alone (11 / 13) | 1.36 | 2.49 | 1.96 | 4.98 |
  | screen-5 (16 / 18) | 0.18 (4.5) | 0.29 (8.3) | 0.13 (2.5) | 1.05 (18.9) |
  | screen-10 (21 / 23) | 0.04 (2.1) | 0.11 (7.1) | 0.02 (1.9) | 0.12 (5.1) |
  | screen-20 (31 / 33) | 0.00 (0.1) | 0.00 (0.0) | 0.00 (0.0) | 0.00 (0.8) |
Reading: the model's value is in ranking, not in choosing: alone it costs 1.4-5.0%, but its ten best points plus the
anchor curve (about a fifth of the grid) contain the optimum or a point within 0.12% on average, with a smaller worst
case than coordinate descent at about 70% of its runs. The screening procedure was defined after seeing the
coordinate-descent result and is post hoc; it needs a registered held-out test before it can be claimed.

## 10q. Test 16 (registered a994adb, 10 Dec 19:41:42 IST; results b345e32, 11 Dec)
Ryzen score: 23 of 24 verdicts pass. Mean regret (max), runs per design question:
  | method | 16a cluster | 16a C4 | 16b cluster | 16b C4 |
  |---|---|---|---|---|
  | screen-10 | 0.05 (4.6), 21 | 0.11 (7.9), 21 | 0.01 (2.6), 23 | 0.13 (4.3), 23 |
  | coordinate descent | 0.19 (16.1), 29 | 0.15 (7.3), 29 | 0.10 (12.2), 33 | 0.29 (14.9), 34 |
  | Algorithm 1 | 0.33 (7.8), 113 | 0.49 (15.1), 113 | 0.34 (6.8), 130 | 0.71 (12.2), 130 |
  | BO-20 / BO-40 | 1.34 / 0.09 | 1.92 / 0.25 | 0.97 / 0.07 | 1.11 / 0.17 |
  | screen-5 | 0.20 | 0.28 | 0.20 | 0.54 |
FAIL: S3 for C4 part a (screen-10 worst 7.9% vs coordinate descent 7.3%): paper M200 s238 g_a 1e9 W_t 200k g_b 1e8,
optimum (0.6, 8), screen picks (0.5, 8); four of the next five worst are also on the paper layout (C4's collection
age not following 1/f in beta; known since diag_jc_monotone). S5 (coordinate descent beats Algorithm 1) passes in all
four: registered negative. BO-40 has a smaller worst case than screen-10 for C4 (3.8 / 4.1 vs 7.9 / 4.3) at ~2x runs.
Algorithm 1's worst case for C4 on synthetic layouts is 15.1% (test 14: 8.7%).
Integrity: seeds 236-245 only, no non-finite J_del, no repeated keys, 25840 + 22230 simulations, edge extension empty.
Independent recompute, part a (verify_heldout16a_cyc/cp.txt, sandbox): 480 + 480 questions, 0 mismatched choices for
alg1, anchored, screen-5, screen-10, coordinate descent and the optimum; every verdict and every method mean equal to
the Ryzen score (BO and random search too). Part b: to be run on the Ryzen with --procs 22 (52915f2).

## 10r. Literature split rules from IEEE journals; screening proposition (12 Dec; lit_baselines.py)
Rules (fleet by collection age at the chosen split; post hoc on tests 14, 15, 16a, 16b; no fitted parameter):
- aoi_line: two-hop line network of preemptive memoryless servers, average age 1/lambda + 1/mu_1 + 1/mu_2 (Yates,
  IEEE TIT 66(9) 2020); peak age through a UAV relay set by the per-update service times (Abd-Elmagid and Dhillon, IEEE
  TVT 2019): argmin_beta 1/C_1 + 1/c, c = per-UAV backhaul rate with K0 equal shares averaged over sensor positions.
  17.4-45.7% mean; split below beta* in 97-100%. Variant with one UAV taking the whole backhaul: 7.2-21.5%.
- iab_load: load-based integrated partition of mmWave IAB (Saha, Afshang, Dhillon, IEEE TWC 17(12) 2018; Saha and
  Dhillon, IEEE JSAC 37(12) 2019): share proportional to load; each collected bit crosses both links -> beta = 0.5:
  3.1-6.6%.
- rate_eq / thr_bal / load_bal (tests 7-8 rules): 24.1-118.8%. Algorithm 1 0.27-0.71%; screen-10 (test 16) 0.01-0.13%.
Cause: line-network age prices the access link by service time only; in an energy-limited fleet a slower upload also
costs hover energy and flight time ((1+b') h eps / f in the collection slope), which pulls the split towards access.
Proposition prop:screen (paper): with e = J_hat - J, A simulated anyway, S_m = A + m best of X\A by J_hat: if x* not in
S_m, regret <= e(x*) - max_{S_m\A} e <= Prop. osc bound for the model's own choice, nonincreasing in m; x* in S_m unless m
points have J <= J* + osc(e). Test 16: screen-10 finds the exact grid optimum in 90.1-98.5% of questions, coordinate
descent 87.4-94.9%, Algorithm 1 62.6-68.8%.

## 10s. Literature rules: the loss is in the split, not the fleet (12 Dec; lit_decomp.py, lit_decomp.txt; post hoc)
Each literature split rule re-scored with the best simulated fleet at its split (oracle fleet). Mean regret falls by
0.1-2.0 points only: aoi_line 17.1-44.8%, iab_load 2.7-5.9%, tvt 10.4-19.2% (from 17.4-45.7%, 3.1-6.6%, 12.5-19.8%).
Reverse check, collection fleet K_c(beta) at the best split for it (best+Kc, an oracle over the split that needs the
whole grid): mean 0.03-0.72%, max 3.0-22.0%, > 2% in 0.3-11.7%. At beta* itself: mean 0.15-1.16%, max 9.7-37.9%.
K_c(beta*) < K*(beta*) in 2.8-19.6% (largest on the 12.6 km synthetic layouts of tests 14 and 16a).
Reading: the split is the first-order decision; the collection fleet is right on average once the split is right, and
its failures are the saturated cases of Proposition prop:fleet (worst case 22%). Fleet sizing in the literature is
collection-only: minimum fleet whose tours meet a per-tour delay bound, with delivery to the base station taken as
immediate (W. Xu et al., IEEE/ACM ToN 30(2):812-825, 2022, 4-approximation; INFOCOM 2021 version by J. Zhang et al.);
multi-UAV AoI collection with offloading time in the age but no shared backhaul (X. Gao, X. Zhu, L. Zhai, IEEE TWC
22(8):5185-5197, 2023). Neither has a fleet rule that can be run on our grid without inventing a delay bound, so they
enter related work, not the baseline table; K_c is their closest runnable analogue and is what the rows above use.
Direction of the fleet error: in the 198 configurations where best+Kc costs > 2%, the collection fleet is at or below
the best fleet at that split in every one (below in 0-79% by block, above in 0%), as K* >= K_c predicts.

## 10t. Screening is certified by the model's local error, not its global error (12 Dec; certified_screen.py; post hoc)
With x_hat = argmin_X J_hat and L = {x: J(x) <= J(x_hat)} (contains x*): J_hat(x*) = J(x*) + e(x*) <= J(x_hat) + e(x*)
= min J_hat + e(x*) - e(x_hat) <= min J_hat + osc_L(e). So simulating {J_hat <= min J_hat + osc_L(e)} finds x* exactly.
Random quarter (seed 16) of test 16 questions (a: 123 + 117; b: 191 + 169):
- global osc(e)/J*: median 6.7-27.9 (90th pct 55-84); the model is far off at the poor corners of the grid. The
  certificate with the global spread is vacuous: 104-112 of 113-127 grid points.
- local osc_L(e)/J*: median 0.011-0.049 (90th pct 0.096-0.194); certified set with the line beta = 0.9: 16.2-22.2
  points (screen-10: 21.3-22.7 runs). Regret 0 in every question, as the bound requires.
- anchor-line estimate osc_A (spread of e on beta = 0.9): median 0.17-0.26 of J*; never >= the global spread.
  Adaptive threshold min J_hat + c osc_A: c = 1 -> 32.7-46.0 runs, exact optimum 98.4-100%, max regret 7.88% (16a cyc);
  c = 2 -> 48.1-61.5 runs, exact 100%. c chosen after seeing these data: not a result, a candidate for a registered test.
osc_L is unknown before the runs, so the local bound explains why screening works; it is not a stopping rule.

## 10u. Why the line-network age rule gives too little access band (12 Dec; paper prop:line; check_line_rule.py)
Line rule: beta_L = argmin 1/C_1 + 1/c (Yates TIT 2020; Abd-Elmagid-Dhillon TVT 2019). Equal territories, (A1)-(A3),
J_c = kappa_0/f, chunk b fixed: J_c' = W b A (1/C_1)', R' = W b q (1/c)', with
  A = (1 + b') a Abar / (f b)   (access amplification; Abar = J_c/W, a = Lambda/K)
  q = (c^2/b) |dE[D]/dc|          (delivery amplification)
At beta_L (1/C_1)' = -(1/c)', so J'(beta_L) = W b (q - A)(1/c)': for quasiconvex J, beta* > beta_L iff q < A
(beta* < beta_L iff q > A). A >= (1 + b') M/(2Kf) >= M/(2K) when each visit drains the backlog since the previous one
(equality for periodic visits; the model's chunk b = 2 lambda J_c/W gives equality). M/D/1 long sortie:
q = 1 + rho(2 - rho)/(2(1 - rho)^2) = (1 + u^2)/(2u^2), u = 1 - rho, so q < A iff rho < 1 - (2A - 1)^(-1/2). Fluid:
q = 0 below saturation, T a/(2 b rho^2) above. Chunk varying with beta only strengthens beta* > beta_L for these delays.
Post hoc, tests 14-16 (4800 configurations, K0, q from the capped RBM delay eq. dk by central difference, checked
against both closed forms in their limits): A median 14.1-32.0, min 6.5; q/A max 0.54 -> beta* > beta_L predicted
everywhere; simulated best split at K0: above 4732, equal 59, below 9. Closed-form q (M/D/1 / fluid) predicts below
in 283 configurations, all with rho 0.82-0.99 and b/(cT) 0.054-0.904, and in 280 of them the best split is above:
the long-sortie M/D/1 overstates q near saturation when a chunk is a sizeable part of a sortie's backhaul. The
capped delay is needed there (the same lesson as the failure of Corollary cor:sat).

## 10v. Additive separability of 1/J_c: NEGATIVE (12 Dec; check_additive.py; post hoc)
The companion paper's collection law J_c = kappa/(Phi(K) - Lambda/C_1(beta)) (theory_v3.surrogate_rule, stranding-free)
makes 1/J_c additive in (K, beta): K_c independent of the split, whole grid from one row and one column. On the
simulated collection ages of tests 14-16: K_c constant over the ten splits in only 5.6-41.7% of instances (spread median
1 UAV, max 19); using K_c(0.9) at every split costs 1.9-3.1% collection age on average (worst split median 1.2-9.1%,
tails to 408%); the additive cross prediction breaks down (1/J_c predicted negative on the hover-dominated low-split
side; median error 4.3-10.1%). A multiplicative cross prediction fits better (median 2.4-4.8%, near-optimal 0.9-5.0%)
but with tails to 984%. Not used in the paper. Cause (not tested further): stranding and planner re-planning at long
hovers, which the stranding-free law leaves out.

## 10w. The optimal split falls then rises with the backhaul budget (12 Dec; paper prop:gb; check_beta_gb.py)
Fluid, equal territories, (A1)-(A3): beta* = max(beta_1(g_b), beta_F(g_b)); beta_1 (saturation boundary) increasing in
g_b; beta_F (minimiser of the saturated branch J_c + T W (1 - c/a)/2) nonincreasing in g_b because |dc/dbeta| =
W_t psi(x)/n with psi(x) = log2(1+x) - x/((1+x) ln 2) increasing (increasing differences, Topkis). So beta* is
quasiconvex in g_b with its minimum where beta_F = beta_1; the limits are Corollary cor:limits.
Simulator, tests 14-16 (1200 series, each with all else fixed): quasiconvex in 1198 (shuffled-order null 54.3%),
strict V in 702 = 58.5% (null 22.9%), minimum at 1e6-1e8 Hz. Mean beta*: 0.74-0.79 at 1e4 (0.56-0.59 at 1e6 in the
test-15 design) -> 0.44-0.60 -> 0.63-0.69 at 1e10. The rising branch is mostly below beta_1 (prop:below), but rises.

## 10x. Second implementation of the delivery layer (SIM2) and simulator 1's time step (12 Dec; twc/sim2/)
SIM2 (sim2.cpp, c79939b) re-implements collect, carry, relay and the age accounting from the paper text
(SIM2_SPEC.md, interpretations I1-I7 fixed before any comparison), event-driven with adaptive Simpson quadrature of
the rate along each trajectory segment; unit checks against closed forms all pass (unit_tests.py: single and shared
links, fluid limit within 0.15%, moving UAV against scipy quad + brentq, carry/collect ages, urban channel).
Same author as simulator 1, so independent implementation, not independent author.
On identical traces: collect and carry agree to 1e-12. Relay differs through simulator 1's 2 s step, which rounds
transmissions up to a step: dt_probe (seen seed 1, cluster patrol, core 200, K = 32): penalty ratio sim1/SIM2 at
dt = 2, 1, 0.5, 0.25, 0.1, 0.05 s: 1.27, 1.13, 1.07, 1.03, 1.01, 1.007 (snr1km 3 dB) and 3.68, 2.31, 1.62, 1.29, 1.11,
1.06 (43 dB); J +0.29% / +0.19% at dt = 2. The two implementations agree in the limit. The paper's sentence "a 0.25 s
step changes the penalty by less than 0.1 point" came from probe_dt (K = 3-6, penalties 2-94% of J_c) and does not
hold at K = 32 with strong backhaul (0.19 points). Seen-data dry run of test 17 (seed 1, C4, paper layout, 1120 relay
rows): J1/J2 - 1 median +0.019%, max 0.187%; S1-S6 pattern identical. Registered test 17 (6158360) decides whether
the registered results depend on the implementation.

## 11. Limits
C4 / cluster patrol only (both territorial); one simulator; synthetic layouts; free-space or Al-Hourani average excess loss on the backhaul (no fading) with a 10 m mast;
equal-share FDMA scheduler (age-weighted concurrent shares under test, post hoc); backhaul-unaware planners; no buffer limit at the UAV; the
access link at a fixed rate (no fading). In-band access/backhaul splitting is well studied for UAV base stations
(throughput objectives); the new elements are the shared energy inventory, fleet sizing, destination age and the
separability result.

## 10y. Fading, shadowing and interference: effective rates (13 Dec 2026; development, seen seed 1)
Motivation: TWC scope requires a prominent role of the wireless channel (fading, interference); the paper's channel
was deterministic. Model (twc/channel_fade.py): access per-hover log-normal shadowing (6 dB) + Rician fading averaged
within the hover (K 15 dB); backhaul Rician K(theta) (Azari et al. TCOM 2018, 5 -> 15 dB) averaged per 2 s step x
log-normal shadowing (6 dB, 50 m AR(1)); FI adds full-reuse co-channel interference on the access band, free-space LoS
(worst case), processor-shared uploads.
Effective-rate statement (draft, to become a remark or proposition): the fluid collection model depends on the access
rate only through the mean hover time, so with independent per-hover shadowing and fast fading within a hover it holds
with C_1 replaced by C_1^eff = (E_S[1 / rbar(S)])^-1, rbar(S) the in-hover ergodic rate (a harmonic mean); the delay
model depends on the backhaul through rates averaged along the sortie, so it holds with c replaced by its arithmetic
mean over fading and shadowing. By Jensen, C_1^eff <= C_1^erg <= C_1 (with zero-median shadowing, C_1^erg can exceed C_1 at
low SNR). Interference makes C_1^eff decrease with K (closer territories, more concurrent hovers), mean-field fixed
point I_k = sum_k' h_k' mean H^2/(H^2 + d^2).
Development probe (dev_t18_score.txt, dev_t18_props.txt; core, M 100, W_t 1e6, 960 runs): J changes by a median
0.02-0.07%, up to +27% at the smallest access bands; nominal-world optimum costs <= 0.3% under F/FI; screen-10 finds
the optimum in every question; optimal K identical under F and FI; delay model median ratio 1.27 (effective) vs 1.29
(nominal), N world 1.19. Registered as test 18 (HELDOUT18_FADING.md).
DRL baseline (twc/drl_design.py): REINFORCE plateaued at 17-20% training regret (policy collapse; even full-information
policy gradient reached only 6.8% against the best context-to-action table's 2.9%); deep Q-learning reached 5.1% train,
validation DRL-0 9.0%, DRL-20 0.47% (iteration selected on validation). A context-only policy cannot beat about 3%
(train) / 7% (test 17) without instance information: the optimum depends on the instance, which Algorithm 1 sees
through the simulated collection curve.

## 10z. Fading proposition (prop:fade) and interference corollary (cor:inr) (13 Dec 2026; post hoc on test 18)
prop:fade: under (F1) per-hover i.i.d. shadowing constant within a hover and independent of the backlog, (F2) backhaul
fading/shadowing decorrelating within a sortie, (F3) fixed mean interference: (1) mean hover time per bit = E_S[1/rbar],
so J_c = kappa0/f with C1_eff = (E_S[1/rbar])^-1 (exact in the fluid model); (2) 1/C1_eff convex decreasing (phi(u) =
u ln(1 + a/(u+c)) concave: phi'' = (q-p)[u(p+q) - 2pq]/(p^2 q^2) < 0, p = u+c, q = p+a), averaged backhaul rates concave
decreasing, d cbar/dW_b = E[psi(.)]/n increasing in g_b -> Props 5-9, Cor 1-2, Lemma 1 carry over; (3) C1_eff <=
E rbar <= W_a log2(1 + x E S); high SNR C1_eff = W_a mu (1 - v/mu^2 + O(mu^-3)), mu = log2 x + E log2 G, v = Var log2 S.
Check (check_fading_theory.txt): C1_eff/C1 0.72-0.88 below 20 dB, 0.95-0.98 above 30 dB; high-SNR form within 1% for
x >= 100; screen-10 effective vs nominal model same choice in 377/384; Props 6, 9 hold 100% in F and FI (registered
scorer, reported). Direction of the optimum shift F vs N: no consistent sign (up 26-41, down 26-30 of 96 per set):
the shift is not a mean-rate effect.
cor:inr: INR = (g_a/W_a) hbar m_k, hbar = Lambda/(K C1), lattice m_k ~ (pi H^2 K/A) ln K => INR ~ pi H^2 g_a Lambda ln K /
(A W_a C1): grows only as ln K; loss <= log2(1 + INR). Check: lattice within 2x of K-means coupling; INR ranks J_FI/J_F
(Spearman 0.41, 3078 points; medians 0.00-0.08% for INR < 0.3, 0.5% 0.3-1, 2% 1-3, 15% > 3); INR at optimum median
0.02 (< 0.3 in 84%); K* changes in 6/192.
Addendum (13 Dec, check_fading_shift.txt): the cost of the nominal optimum under F/FI is entirely collection age
(collection 2.11/3.52/3.64/4.11 points of regret 2.00/3.27/3.65/4.35; penalty -0.25..+0.24): backhaul fading does not
move the optimum, access shadowing does. Effective-rate fluid model gets the median Jc change right (1.0052 vs 1.0042
a; 1.0150 vs 1.0169 b) but not its variation (corr 0.2); reproducible part sd 4.6% vs realisation noise 1.6% (b, F):
planners respond to random hover times grid-point by grid-point. Noisy-simulator remark after prop:screen: bound + 2 eta.
Addendum 2 (14 Dec, test 19 development, seen seed 1, paper layout): the nominal optimum's cost under fading does NOT
grow with the shadowing level (C4 4.16/1.36/4.64%, cluster patrol 1.08/0.83/0.71% for 3/6/10 dB): mild shadowing
already moves the optimum. NEGATIVE for "cost proportional to hover-time variance"; consistent with a threshold
effect (deterministic vs random hover times change the planners' schedules). Registered as test 19 H4 (F3 >= 0.5%).
Weakness 3 attempts (check_learned_correction.txt): learned delay-model correction does not transfer across layout
families (0.252 -> 0.254%, 0.159 -> 0.182%); Algorithm 1 regret identical under SIM2 truth (test 17). NEGATIVE.

## 10aa. One design for an uncertain channel: the fleet is channel-blind, the split is not (19 Dec 2026; post hoc on
tests 18-19; check_robust_design.py/.txt, check_fleet_robust.py/.txt; not registered, not in the paper)
Question. Tests 18-19 show the design made for the nominal channel costs 0.4-13.6% on average (max 39%) under fading.
The paper's answer is "simulate in the actual channel". New question: what does a designer lose who does not know the
channel, and which of the two decisions actually needs the channel? The fleet is a purchase made before deployment;
the split is a radio parameter that can be set on site. This is a two-stage (adjustable) robust design problem.

Definitions. Worlds w in W (channel parameter sets), grid X of (beta, K), r_w(x) = J_w(x)/min_X J_w - 1.
One-shot blind design: x_R = argmin_x max_w r_w(x); its worst-case regret P_1 = price of not knowing the channel
(no channel-blind design does better in the worst case, by definition). Two-stage design: K chosen blind, split
re-optimised in the actual world: r_w^2(K) = min_beta r_w(beta, K), P_2 = min_K max_w r_w^2(K).

Proposition R (robust split at a fixed fleet). Fix K. If every beta -> J_w(beta, K) is strictly convex (Prop 5, and
under fading Prop 12), then (1) max_w r_w(., K) is strictly convex, so the minimax split is unique; (2) it lies in
[min_w beta_w*, max_w beta_w*]; (3) if each r_w is m-strongly convex and L-smooth on that interval and
Delta = max_w beta_w* - min_w beta_w*, then m Delta^2/8 <= P_1(K) <= L Delta^2/8, while a design for one of the
worlds can cost up to L Delta^2/2 in the worst case (a factor 4 in the quadratic regime).
Proof. (1) maximum of strictly convex functions; (2) outside the interval every r_w is monotone in the same direction,
so moving towards the interval lowers all of them; (3) lower: for the two extreme worlds u, v, at any beta
max(r_u, r_v) >= (m/2) max((beta - beta_u*)^2, (beta - beta_v*)^2) >= m Delta^2/8; upper: at the midpoint every
optimum is within Delta/2, so every r_w <= (L/2)(Delta/2)^2; the design for an extreme world is Delta away from the
other extreme. QED.

Proposition F (the fleet size responds weakly to the access rate). Collection model J_c = kappa0(K)/f, with
f = 1 - h - delta - eta, h = Lambda u/K (u = 1/C1, hover fraction), delta = (t_c/U) P_f K (commute share),
eta = (t_c/U)(P_h - P_f) Lambda u (= (t_c/U)(P_h - P_f) K h, independent of K). Assume kappa0 ~ K^(-p), t_c and U
independent of K and u, and an interior optimum K_c with f > 0. Then
    e := d ln K_c / d ln u = (h (1 - p) - p eta) / (2 h + p (1 + p) f)      (all terms at K_c).
Proof. ln J_c = -p ln K - ln f. With K f_K = h - delta, u f_u = -(h + eta), K u f_Ku = h, K d(K f_K)/dK = -(h + delta):
d^2 ln J_c/(d ln K d ln u) = -[h/f + (h - delta)(h + eta)/f^2]; d^2 ln J_c/d(ln K)^2 = (h + delta)/f + p^2. The
first-order condition gives h - delta = -p f; substituting, the cross term is -(h(1 - p) - p eta)/f and the curvature
(2h + p(1 + p) f)/f; the implicit-function theorem gives e. QED. Numerical check: 3000 random parameter sets,
root-solved optimum, central difference: max |e_num - e| = 3.4e-10.
Consequences. For p in [1/4, 1] and eta >= 0, 0 <= e <= h(1 - p)/(2h + p(1 + p) f) < 1/2; at p = 1/2, e ~ (2/3) h/f for
small h. Fading lowers C1_eff by at most a factor 0.72 here (Prop 12 checks), |ln(u_w/u_N)| <= 0.33, so
|d ln K_c| <= e * 0.33. The split, by contrast, enters the first-order condition of Prop 5 directly through C1(beta).
Data (check_fleet_robust.txt, test 19 nominal world): p fitted from ln(J_c f) on ln K: median 0.52 (the TSP scaling
1/2), but quartiles -0.15 to 0.61 (the power law is a rough description in a quarter of the fits). e at the nominal
optimum median 0.061 (90th pct 0.130, max 0.205), h median 0.080, f median 0.544. Predicted |d ln K_c| over the six
faded worlds median 0.004, max 0.070: never enough for an integer step (about 0.18 at K = 5).
Simulated collection-optimal fleet unchanged from N in 77-89% per world (F10, U6 lowest), against 93% between two
shadowing realisations of the same channel (noise control, test 18 F). So 4-16 points of fleet moves are real channel
effects that the mean-rate model does not explain (where the prediction exceeds 0.05 the fleet moves in the predicted
direction in only 20%): consistent with addendum 1 of 10z, the planners' response to random hover times is not a
mean-rate effect. Prop F explains why the mean-rate change cannot move the fleet, not the residual moves. Partly NEGATIVE.

GS-side results (check_robust_design.txt; full grids of tests 18-19; worst case over all worlds of the test):
                                  test 19 (7 worlds, 128 q.)        test 18 (N, F, FI; 192 q.)
  nominal design (one shot)       median 9.55%, mean 11.52%, max 39.3%   median 2.49%, mean 4.57%, max 29.6%
  best blind one-shot (minimax)   median 5.25%, mean 5.81%, max 18.8%    median 0.87%, mean 1.80%, max 7.9%
  nominal split, fleet tuned      median 8.56%, mean 9.70%, max 29.7%    median 1.81%, mean 3.94%, max 27.7%
  nominal fleet, split tuned      median 0.00%, mean 1.30%, max 20.0%    median 0.00%, mean 0.29%, max 19.0%
  minimax fleet, split tuned (P_2) median 0.00%, mean 0.70%, max 9.4%    median 0.00%, mean 0.14%, max 3.8%
  minimax fleet = nominal fleet   95% (cyc 91%, cluster patrol 100%)     96%
Noise control (worlds F and F rep2 of test 18, same channel): one-shot minimax mean 0.21%, two-stage 0.02-0.04%,
nominal 0.43%: the test-19 numbers are 10-30 times the noise.
Reading. (i) Not knowing the channel costs at least 5.8% on average in the worst case over test 19's channels (P_1),
whatever single design is chosen: channel knowledge is necessary, not just the nominal design that is wrong.
(ii) Almost all of that value is in the split: fixing the fleet blind (nominal or minimax) and tuning only the split in
the actual channel loses 0.7-1.3% on average (0.00% median); fixing the split and tuning the fleet loses 9.7%.
(iii) Design principle: size the fleet for the nominal channel before deployment; set the split once the channel is
measured. (iv) Proposition R's factor-4 range shows up as a factor 2 (11.5% -> 5.8%), within the bounds.
On-site split tuning (check_fleet_robust.txt (4)): at the nominal fleet, golden-section search over the 10-point split
grid (5.1 evaluations) in each faded world: mean regret 1.26% (cyc 2.25%, cluster patrol 0.27%; <= 0.5% in 74%) vs
4.89% untuned and 0.43% exact tuning. Golden section loses on C4 because the simulated split curve is not unimodal
(strictly unimodal on the grid in only 24-37% of (world, K) curves; simulation noise on flat curves), so on-site tuning
should end with a neighbour check or use the screen in simulation. Caveat: each evaluation on site is hours of
operation; the realistic version measures the channel statistics on site and runs the split search in simulation.
Remaining exceptions: the nominal-fleet two-stage maximum of 20% (C4, test 19) is a case where the fleet must change.
Status: post hoc. To claim it, register test 20 on new seeds: (T1) two-stage regret (fleet from Algorithm 2 in the
nominal channel, split from Algorithm 2 restricted to that fleet in each world) <= 1% mean over worlds; (T2) P_1 >= 3%
median (channel knowledge needed); (T3) minimax fleet = nominal fleet in >= 90%; (T4) nominal-split/fleet-tuned
worse than nominal-fleet/split-tuned in every planner set. Same worlds as test 19; cost about test 19's.
Test 20 (registered 626fe6e, 19 Dec 2026, HELDOUT20_TWOSTAGE.md; seeds 252 a paper / 253 b Chicago; sandbox runs, the
Ryzen being unavailable; independent recompute verify_heldout20{a,b}.txt 28/28 agree, 0 mismatches): 27/28.
                                         C4 a     C4 b     cluster patrol a   cluster patrol b
  T1 two-stage mean regret (<= 1.5%)     0.26%    0.20%    0.00%              0.20%
  T2 price of not knowing, median (>= 1%) 5.24%   6.42%    1.82%              3.70%
  T3 robust fleet = nominal (>= 85%)     94%      92%      100%               94%
  T4 fix fleet vs fix split              0.52 vs 6.99   1.18 vs 7.57   0.00 vs 4.17   0.58 vs 8.44
  T5 collection fleet unchanged (>= 60%): a 91-96% every world; b F3 82, F6 76, F10 57 (FAIL), R0 72, U6 60, IU 75%.
The two-stage claim (T1-T4) holds 16/16 on new seeds. The failed T5 repeats the post hoc finding: under strong
shadowing (F10, U6) the collection-optimal fleet moves often on the measured layout, which Prop F does not explain;
at the GS level the robust fleet still equals the nominal one in 92-94% there. Secondary: screen-10 <= 0.29% in all
28 (planner, world, part) cells (replicates test 19 H1 on new seeds); nominal design costs 0.02-7.18% mean.
Paper totals if added: 18 tests, 15740 configs (+128 design questions), 341 verdicts, 29 failed.

## 10ab. The cost of a blind fleet is second order (19 Dec 2026; check_blind_fleet.py/.txt)
Corollary 4 (of Prop 14 = prop:fleetel). Same assumptions, split fixed. If the channel changes ln(1/C1) by D, the
collection age at the old optimal fleet K_N exceeds the new minimum by
  ln J_c(K_N) - ln J_c(K_w) = D^2 [h(1-p) - p b'h]^2 / (2 f (2h + p(1+p) f)) + O(D^3)   (terms at K_N).
Proof. Second-order Taylor expansion of ln J_c in ln K about K_w, where the first derivative vanishes and the second is
(2h + p(1+p)f)/f (proof of Prop 14); ln K_N - ln K_w = -e D + O(D^2) with e from eq:fleetel. QED.
Numerical check (exact optimum by root-finding, 2400-2500 random parameter sets per row): exact / formula median 1.019
(5-95% 0.980-1.021) at |D| = 0.02, 1.100 at 0.1, 1.403 (0.707-1.448) at 0.35 - second order, third-order error.
At the test-19 medians (h 0.080, f 0.544, p 1/2, b'h -> 0) and the largest effective-rate change seen (D = 0.33):
0.028%. So the mean-rate change costs a blind fleet a few hundredths of a percent; the 0.00-0.26% two-stage regret of
test 20 must come from the effects the mean-rate model does not see (random hover times), not from this mechanism.
Contrast: a blind split costs (1/2) J_bb (d beta*/d ln u)^2 D^2, and beta* moves by 0.15-0.35 between channels in the
data (check_robust_design.txt), i.e. first order with an O(1) coefficient.
Status: theory + numerical check; not yet in the paper (planned as a corollary after prop:fleetel in draft 20).

## 10ac. Tuning the split by trial on site does not work well (19 Dec 2026; check_online_split.py/.txt; post hoc) - NEGATIVE
Question (reviewer item: how is the split re-chosen on site?). Fleet fixed at the nominal optimum; a model-free
probe-and-move controller (probe a neighbouring split every 3rd epoch, move if 0.5% better, else reverse; parameters
fixed before looking) runs on the full grids of tests 19-20 (one epoch at split beta in channel w costs the simulated
J_w(beta, K_N)). Mean regret per epoch:
  stationary faded channel, 30 epochs: C4 online 4.13% vs nominal split 5.63%, minimax split 3.35%, oracle 0.50%;
                                       cluster patrol 1.79% vs 3.32%, 1.25%, 0.11%.
  slow drift (N, F3, F6, F10, F6, F3, N, R0, U6, IU, N; 12 epochs each): C4 online 4.09% vs nominal 3.66%, minimax
                                       3.05%, oracle 0.37%; cluster patrol 1.79% vs 2.17%, 1.25%, 0.08%.
Root cause. (1) Probing: a third of the epochs run at a neighbouring split, costing 7.87% (C4) and 3.56% (cluster
patrol) on average; neighbouring splits differ by several percent in age. (2) Local minima: the simulated age is not
unimodal in the split on the grid (10aa), so in 29% (C4) and 13% (cluster patrol) of stationary runs the controller
settles more than 0.5 points from the best split at K_N (part a of test 20: 55 of 65 off-optimum ends at a grid-local
minimum). At its home split it costs 2.26% / 0.91%. Where it does converge it takes a median of 3 non-probe epochs.
Conclusion. Trial-and-error on site is worse than holding the minimax split and, under drift, no better than the
nominal one for C4. The second stage should be: measure the channel's statistics on site and choose the split by
simulation in that channel (test 20's T1: 0.00-0.26%). This also answers the reviewer question with data. Not a
registered test; parameters not tuned (one controller, fixed before running).

## 10ad. CORRECTION: the exponent of kappa0 is layout-dependent, not 1/2 (20 Dec 2026; check_kappa_power.py/.txt)
Error found in draft 19/20. The text after Prop 14 motivated p = 1/2 by "a tour through M/K sensors grows as
sqrt(M/K)". That is wrong for territory planners: the territory also shrinks, and by the Beardwood-Halton-Hammersley
law a tour through n = M/K points in area A/K has length ~ sqrt(nA/K) = sqrt(MA)/K, i.e. p = 1 if kappa0 followed
the tour length (the TVT surrogate's visit rate, proportional to the productive fleet, also gives p = 1).
Measured (tests 19-21, nominal world, 974 fits; planners' own partitions):
- geometry: mean in-territory tour length ~ K^(-0.84..-1.00) (C4 sectors 0.84-0.87, k-means 0.98-1.00); with the depot legs
  K^(-0.73..-0.75). So the tours are close to BHH.
- data: fitted p from ln(J_c f) on ln K at fixed split: paper layout median 0.07 (cluster patrol) / 0.10 (C4), quartiles
  about -0.2 to 0.37 (a quarter of fits have p <= 0, where the power law has no interior optimum); measured Chicago
  layout 0.54 / 0.55, quartiles 0.49-0.61. All fits have M/K >= 15 at the optimum. So kappa0 does NOT follow the tour
  length; the collection age depends on K beyond f much less than the tours suggest, most on the clustered paper layout.
  The pooled "median 0.52" of 10aa was dominated by the Chicago fits; it hides the layout dependence.
Consequences for Prop 14 / Cor 4 (with the fitted p clipped to [0.05, 1], h, f, b'h at the collection optimum, and D =
the largest |ln(C1/C1_eff)| over the six fading worlds of test 19 at that point):
  paper layout:  e median 0.25-0.27 (95th pct 0.44); D median 0.20 (max 0.51); predicted |d ln K_c| median 0.05, max 0.14;
                 Cor 4 cost median 0.04%, max 4.4%; simulated collection-optimal fleet moves in 3-9% of (fit, world) pairs.
  Chicago:       e median 0.04 (95th 0.12-0.16); D median 0.24 (max 1.38); predicted |d ln K_c| median 0.01, max 0.12;
                 Cor 4 cost median 0.01%, max 0.9-1.2%; simulated fleet moves in 26-29%.
Reading. (i) The elasticity is below one fleet-size step in every case (max predicted shift 0.14 in ln K), so the
qualitative claim of Prop 14 survives with the corrected exponent. (ii) The ranking between layouts is inverted: the
mean-rate model predicts larger shifts on the paper layout, but the fleet moves far more on the measured one. Prop 14's
mechanism therefore does not explain WHERE the fleet moves; that is the random-hover-time effect of 10z addendum 1.
(iii) Draft 20's numbers after Prop 14 ("median 0.52 (quartiles -0.15 to 0.61)", "at most 0.07", "about 0.03%") must
be replaced by the layout-split numbers above, and the sqrt(M/K) sentence removed. Not a registered result.

## 10ae. Proposition 15: what fixing one decision costs, to second order (20 Dec 2026; check_prop15.py/.txt,
check_twostage_decomp.py/.txt)
Setting. J(beta, L; th), L = ln K, th a channel parameter (e.g. ln(1/C1)), nominal optimum x0 at th = 0, Hessian H in
(beta, L) positive definite, sensitivity g = d/dth grad J at x0. For a channel change th = D:
 (1) one-shot (both fixed) regret       R1  = D^2 g' H^-1 g / 2 + O(D^3)
 (2) fleet fixed, split re-chosen        R_F = D^2 (g_L - H_bL g_b / H_bb)^2 / (2 S_L) + O(D^3),  S_L = H_LL - H_bL^2/H_bb
 (3) split fixed, fleet re-chosen        R_S = D^2 (g_b - H_bL g_L / H_LL)^2 / (2 S_b) + O(D^3),  S_b = H_bb - H_bL^2/H_LL
 (4) R1 - R_F = D^2 g_b^2 / (2 H_bb) + O(D^3) exactly what re-choosing the split recovers; and if H_bL = 0 (the two
     decisions are separable), R_F = D^2 g_L^2 / (2 H_LL), R_S = D^2 g_b^2 / (2 H_bb) and R_F + R_S = R1 + O(D^3).
Proof. The optimum moves by -D H^-1 g + O(D^2); the regret of a point y is (y - x*)' H (y - x*)/2 + O(|y - x*|^3).
(1) y = x0. (2) minimising the quadratic over beta at L = L0 leaves S_L (L0 - L*)^2 / 2 (Schur complement), with
L0 - L* = D (H^-1 g)_L = D (g_L - H_bL g_b/H_bb)/S_L by the block inverse. (4) the block LDL' form
g'H^-1 g = g_b^2/H_bb + (g_L - H_bL g_b/H_bb)^2/S_L. QED. With H_bL = 0, R_F is Corollary 4 (cor:blind) for the GS age:
the fleet elasticity e = -g_L/H_LL of Prop 14 sets it.
Reading: the fleet can be chosen blind when the channel's effect on the fleet's marginal value, after the split is
re-chosen (g_L - H_bL g_b/H_bb), is small; that combines small g_L (Prop 14) with near-separability (Prop 3).
Numerical check (check_prop15.txt; 300 random smooth objectives): relative errors of (1), (2), (4) fall tenfold from
D = 0.1 to 0.01 (medians 0.002 / 0.005 / 0.0001 at 0.01).
Data (check_twostage_decomp.txt; tests 19-21 grids, per (question, faded world)): the GS-optimal fleet differs from
the nominal one in only 2-10% of pairs; elsewhere R_F = 0 and re-choosing the split recovers all of R1 (median share
1.00). Where the fleet does move, the two decisions interact: (R_F + R_S)/R1 median 0.51-1.30 (quartiles 0.34-1.80), and
R_F < R_S in 31-91% of those pairs. So the two-stage result rests mostly on the fleet rarely moving, not on separability.
Status: theory + numerical check + post hoc data; planned as Proposition 15 in draft 23.

## 10af. A converse for the delivery layer (20 Dec 2026; check_delivery_converse.py/.txt/_rows.csv; post hoc, seen data)
Proposition 16 (draft). Fix the trajectories and uploads. Any delivery scheme - any multiple access (FDMA, TDMA, NOMA
with SIC), scheduling, order and power up to each UAV's full power - delivers chunk c (UAV k, upload end t_u, b bits) no
earlier than t_c^LB = min{ next landing of k, inf{t : int_{t_u}^t W_b log2(1 + SNR_k(s)) ds >= b} } (the time UAV k
would need ALONE with the whole band). The GS-side age is nonincreasing in every delivery time, so the age with every
chunk delivered at t_c^LB is a lower bound J_LB on the GS-side age of any scheme, with J_c <= J_LB <= J(any scheme).
Proof: a UAV's rate under any scheme is at most its single-user capacity (the corner of the MAC region for that UAV);
landing delivers everything; monotonicity of age in delivery times. QED. (Same 2 s channel model as simulator 1;
linear within a step.)
Data (test 20 seeds 252/253, nominal channel, 128 design questions at the equal-share grid optimum; re-simulated traces
reproduce the stored ages exactly):
- delivery penalty (J - J_c)/J_c median 16-21% (max 53%);
- equal share above the converse J/LB - 1: median 0.96% / 1.68% (paper layout, C4 / cluster patrol), 7.0% / 7.4%
  (Chicago); max 24%. By backhaul budget: g_b = 1e4: median 1.2% (max 4.6%); 1e6: 12.2% (23.7%); 1e7: 14.1% (21.3%);
  1e8: 2.7% (13.8%); 1e10: 0.5% (4.6%). So at weak and strong backhaul no scheme can gain more than a few percent.
- achievable alternatives on the same traces: newest-first per UAV is WORSE (+0.3% to +2.5% median; chunks in a queue
  belong to different sensors, so serving the newest delays the others); SIC at the GS with the oldest data decoded last
  (sum capacity) gains a median 0.01-0.11% and at most 2.3%.
Reading. Equal-share FIFO is within 2.3% of the best scheme we tried everywhere and provably within a few percent of ANY
scheme at weak and strong backhaul. The converse ignores contention, so its 12-14% median gap at g_b = 1e6-1e7 - where
the shared backhaul is near saturation and sum capacity binds - is most likely looseness of the bound rather than lost
performance (SIC, which reaches the sum capacity, gains little there), but this is not proven. A contention-aware
converse (sum-capacity constraint across UAVs) would close it; left open.

## 10ag. A contention-aware converse (LP) and an age-priority scheduler (20 Dec 2026; check_delivery_converse2.py/.txt)
LP converse. With in-order delivery per sensor, the GS-side age penalty is exactly linear in the delivery times:
penalty = sum_c v_c |[t_a,c, D_c] cap [T_b, T]|, v_c = w_j (t_a,c - t_a,prev)/(T - T_b) (checked: equals the exact
J - J_c of the equal-share relay to 1e-4 in all 72 questions). Minimising it over x_{c,s} (bits of chunk c in 30 s slot
s) and y_c (bits left for landing) subject to: per-UAV single-user capacity per slot, the MAC sum capacity per slot
(W_b log2(1 + sum of the SNRs of all airborne UAVs), integrated), release at t_u, and z_c >= mean bit time and z_c >=
Prop 16's time, is a relaxation of every in-order scheme (slot start times, mean <= completion, sum capacity over all
airborne UAVs, chunks before T_b dropped), so its value is a valid lower bound. HiGHS, ~1 s per question.
Result (72 test-20 questions; g_b = 1e6-1e7 all, plus 1e4 and 1e10 on part a): equal share above the LP converse
median 0.95% (1e4), 6.9% (1e6, max 13.6%), 9.7% (1e7, max 15.8%), 0.41% (1e10); Prop 16 gave 1.2 / 12.2 / 14.1 / 0.41%.
Age-priority scheduling (the LP's weighted-shortest-processing-time structure): each UAV sends its chunk with the
largest v_c/b_c first, and with SIC the GS decodes the most valuable head last. Against equal-share FIFO: with SIC
-1.7% (1e6) and -3.1% (1e7) median, best -5.5%; with FDMA -1.0% / -1.6%; at 1e4 and 1e10 within 0.3%. Best achievable
is then within a median 5.2% (1e6) and 6.7% (1e7) of the LP converse (max 9.5%).
Reading. At weak and strong backhaul the delivery layer is within ~1% of any in-order scheme. Near backhaul saturation
an age-aware scheduler gains 1.7-3.1% (median) over equal-share FIFO, and at most 5-7% more is possible by the LP;
whether that last part is real or LP looseness is open. The design results (split, fleet) are relative to the paper's
equal-share delivery; with a better scheduler the penalty, and possibly the optimum, shift slightly at g_b = 1e6-1e7.
Not registered.

## 10ah. Tightening the LP converse; a second scheduler (20 Dec 2026; check_delivery_converse3.py/.txt/_rows.csv; post hoc)
Question: is the 5-7% left between the age-priority scheduler and the LP of 10ag real loss or looseness of the bound?
Three tightenings of the bound, two schedulers.
(i) Polymatroid capacity. The LP of 10ag caps each slot by single-user capacities and by the sum capacity of ALL
airborne UAVs, so UAVs with data could borrow the SNR of airborne UAVs with nothing to send. The Gaussian MAC region is
sum_{k in S} r_k <= W_b log2(1 + sum_{k in S} SNR_k) for every subset S; integrating each over a slot is valid. Added
by cutting planes (enumerate all 2^K - 1 subsets per slot, add violated ones, re-solve; at most 30 rounds). The LP with
any subset of these rows is still a relaxation, so its value is a valid lower bound whether or not the loop converged
(14 of 72 questions stopped at 30 rounds, at g_b = 1e4, 1e7 and 1e10).
Result (same 72 questions): the bound rises by a median 0.30% of J_c at 1e6 and 1.03% at 1e7; equal share above it
median 6.76% (1e6, max 11.7%; was 6.94 / 13.6%) and 8.98% (1e7, max 13.5%; was 9.66 / 15.8%); 1e4 and 1e10 unchanged
(0.95%, 0.41%).
(ii)+(iii) Finer slots and half-processing cuts (exploratory, 5 questions at 1e6-1e7 only; run in the shell with the
slot/tangents options of check_delivery_converse2.lp_bound, output not saved; the run hit its time limit after 5):
slots of 30 -> 10 -> 4 s and the cuts z_c >= mean + (2 x0 x - x0^2)/(2 R b) (tangents of completion >= mean + x^2/(2 R b) at
x0 = b/2, b) moved the gap by 0.1-0.5 points in total (e.g. 8.87 -> 8.35%). Small; not pursued.
Schedulers. LP-order (alpha-point rounding): per UAV, send chunks in increasing order of their LP mean bit time; SIC
decodes the UAV whose head has the earliest LP time last. Against equal share: median -1.75% (1e6), -2.25% (1e7), best
-2.9%; beats WSPT-SIC in 21/32 questions at 1e6 but only 2/24 at 1e7 (WSPT-SIC median -1.68% / -3.05%).
A landing-aware variant of WSPT (weight v_c (t_land - t)/b_c) is the same schedule by construction: t_land - t is the
same for all chunks queued on one UAV, so the order within a UAV does not change (checked: identical ages on the 5 exploratory questions).
Best of equal share, WSPT-SIC and LP-order is above the polymatroid LP by a median 4.80% (1e6, max 6.7%) and 5.86%
(1e7, max 7.3%); 0.66% at 1e4, 0.29% at 1e10.
Reading. The residual near saturation shrank from 5.2/6.7% to 4.8/5.9% (median), mostly by tightening the bound.
Two different schedulers stop at about the same level, and three tightenings of the bound move it by about one point.
The remaining relaxation that none of these touch is "completion time >= mean bit time": the LP may spread a chunk's
bits and is charged only their mean, the classical source of looseness in LP bounds for weighted completion time.
So the residual is most likely bound looseness of that kind, but this is not shown; an exact solution on small
instances would settle it. Not registered.

## 10ai. A certified stopping rule for the screened search does not beat a fixed screen (20 Dec 2026; certified_stop.py/.txt; post hoc) - NEGATIVE
Aim: replace the fixed m of Algorithm 2 by a sequential rule with a certificate. eps(x) = ln J_hat_s(x) - ln J(x).
Assumption: |eps(x) - eps(y)| <= c [x != y] + L_b |di_b| + L_k |di_k| (grid indices). Then every unsimulated x has
ln J(x) >= ln J_hat_s(x) - min_{s in S}[eps(s) + c + L_b |di_b| + L_k |di_k|]; simulate the anchor line, then the
point with the smallest such bound, until it is >= the best simulated ln J. Under the assumption this returns the exact
grid optimum (trivial proof). Constants calibrated on test-16 seeds 236, 237, 241, 242 as quantile q of neighbour
differences of eps (distance 1 and 4, per axis) over points within 2 J*; evaluated on the other test-16 seeds (both
planners on part a, cluster patrol only on part b: the build was stopped for time) and on test 17 (simulator 2).
1769 complete design questions.
Diagnostic: near the optimum |d eps| barely grows with distance along K (90th pct 0.090 at d = 1, 0.10 at d = 4) and
slowly along beta (0.057 -> 0.111): the error is jumpy (offset-dominated), not smooth.
Result: the assumption holds on the near-optimal set in only 2-57% of questions, depending on q and form. At q = 0.99
(offset form) the rule needs 34-35 runs on test 16 (exact optimum 98.6-99.0%, max regret 7.7%) and 23 on test 17
(exact 100%). A fixed screen with matched runs does better: screen-20 (31.3-31.4 runs) finds the exact optimum in all
905 test-16 questions, and screen-15 (24.8 runs) in all 192 of test 17. At lower q the rule uses ~15-27 runs but
misses more than screen-10 (exact 75-96% vs 92-98%).
Reading. The model's ranking is good but its error near the optimum is not smooth, so a smoothness certificate is
loose where it matters; Proposition prop:screen (the optimum is lost only if m other points lie within the local
error spread of it) remains the right explanation, and a fixed m is the better rule. By-product (post hoc): on these
data screen-20 found the exact grid optimum in every question (1097 of 1097 in the evaluation groups).

## 10ak. CORRECTION to the LP converses of 10ag-10ah (20 Dec 2026; check_delivery_converse2/3.py re-run, .txt and rows rewritten)
Found while testing exact solutions on small groups (10aj): an achievable schedule came out below a group "bound".
Two causes. (1) Modelling: each chunk's backhaul variables ran over slots s0 .. s1i - 1, leaving out the slot that
contains the landing time, so backhaul in the last partial slot before each landing was forbidden. That is a
restriction, not a relaxation, and can overstate the bound. Fixed: the landing slot is included when the UAV is
airborne in part of it. (2) Numerics: unscaled (bits ~1e7, times ~4e4 s), HiGHS returned "optimal" MILP values above
a feasible schedule's; bits are now in Mbit and times relative to T_b (LPs) or the group's first upload (MILPs).
Corrected numbers (72 questions; changes <= 0.15 points, conclusions unchanged):
  10ag LP: equal share above it 0.96% (1e4), 7.06% (1e6, max 13.70%), 9.67% (1e7, max 15.82%), 0.41% (1e10);
           best achievable above it 5.34% / 6.70% (max 9.51%). [was 0.95 / 6.94 / 9.66 / 0.41; 5.20 / 6.69]
  10ah polymatroid LP: equal share above it 6.89% (1e6, max 11.83%), 9.00% (1e7, max 13.54%); LP-order -1.74% /
           -2.25%; best achievable above it 4.90% (max 6.80%) and 5.87% (max 7.36%); 0.66% at 1e4, 0.29% at 1e10.
           [was 6.76 / 8.98; -1.75 / -2.25; 4.80 / 5.86]
Validity: best achievable above the corrected polymatroid bound in all 72 questions (minimum +0.11%).
The scheduler numbers (WSPT-SIC -1.68% / -3.05%) do not depend on the LP and are unchanged. Draft 26 carries the old
numbers; draft 27 corrects them.

## 10aj. Exact completion times on small groups (20 Dec 2026; check_delivery_exact.py/.txt, _extra.txt; post hoc)
Question left by 10ah: how much of the residual is the "completion >= mean bit time" relaxation? For a group of chunks
alone (others removed, whole capacity available) the min penalty over all schemes is bounded by an LP (as 10ah,
corrected per 10ak) and by a MILP with exact completion: binaries u_{c,s} = "complete by the end of slot s",
cumulative bits >= b_c u_{c,s}, z_c >= end_s (1 - u_{c,s}), end_s capped at the landing time. Same 30 s slots, so
MILP - LP isolates the mean-time relaxation; the MILP is still a relaxation (slot start times, capacity integrated per
slot). The bound used is HiGHS's dual bound (96-97% of MILPs solved to optimality within 120 s). Achievable on the
same group: WSPT with SIC and with FDMA. 336 groups of 12 consecutive chunks (6 per question, g_b = 1e6 and 1e7).
Validity: no achievable schedule below either bound (0 of 336). [Before the fixes of 10ak, 32 of 338 were.]
Result (ratios of group penalties, median / 90th pct / max):
   MILP bound over LP:                 1.104 / 1.241 / 1.396 (1e6);  1.213 / 1.320 / 1.468 (1e7)
   best achievable over MILP bound:    1.046 / 1.137 / 1.500 (1e6);  1.144 / 1.286 / 1.438 (1e7)
So on isolated groups the mean-time relaxation accounts for about two thirds of the gap between the best scheduler and
the LP in log terms (ln 1.104 / ln(1.104 x 1.046) = 0.69 at 1e6; 0.59 at 1e7), and a gap of a median 5% (1e6) to 14%
(1e7) of group penalty remains between WSPT and the exact-completion bound. Part of that may be the MILP's own slot
relaxation: an attempt with 10 s slots (check_delivery_exact_extra.txt, 3 groups) did not solve within 120 s per MILP
(dual bounds below the 30 s ones), so this is open; the run was stopped.
Caveats: isolated groups have less contention than the whole question, and group penalties are not shares of J. The
whole-question bound by a partition into groups (sum of group MILPs, valid) was implemented (extra(), part b) but not
run after the 10ak fixes. Reading: the LP converse is loose mainly through the mean-time relaxation, and WSPT is not
optimal either; neither side alone explains the 5-6% residual of 10ah.

## 10al. A closed form for the optimal split: the saturation split via Lambert W - exact in the fluid model, NEGATIVE
## as a rule (20 Dec 2026; check_split_closed_form.py/.txt/_rows.csv; post hoc on test 16)
Derivation. In the fluid model R = 0 until the first territory saturates (Cor. cor:sat: beta* >= beta_1). Territory k
(k-means at K_0, the collection-optimal fleet at split 0.9) carries a_k = lambda M_k; at backhaul band x with n UAVs
transmitting its rate is c_k(x) = (x/n) log2(1 + n g_k/x), g_k = g_b l_k. With u = n g_k/x and kappa = a_k ln2/g_k,
c_k(x) = a_k is ln(1+u)/u = kappa, so for kappa < 1
      1 + u = -W_{-1}(-kappa e^{-kappa})/kappa,   x_k = n g_k/u,   beta_1 = 1 - max_k x_k / W_t,
and kappa >= 1 (a_k >= g_k/ln 2) means no split carries territory k (weak-backhaul limit, beta -> 0.9). Closed-form
ingredients: l_k = geometric mean of the sensors' path gains (exact at high SNR), n = sum a / max a. Checked: the
inversion is exact to 1e-15; against the saturation split with the model's exact mean rates and transmitter-count
fixed point the band ratio is median 0.886 (IQR 0.83-0.94) and the rounded grid split agrees in 87.9% of 2400
questions. Comparative statics are explicit: beta_1 rises with g_b (W_{-1} branch, kappa falls) and falls with the
load a_k; a headroom rho_bar < 1 (load a/rho_bar) lowers it.
Result as a split rule (test 16, evaluation seeds 238-240, 243-245, 1440 questions; split regret with the fleet chosen
in hindsight): rho_bar = 1, rounded up: mean 12.7-15.0% per planner and part (median 1.7-9.2%); rounded to nearest
9.3-13.4%; one fitted headroom (rho_bar = 0.7, calibration seeds 236, 237, 241, 242) 6.5-23.2%; headroom as a power of
the hover share (rho_bar = e^0.2 h^0.2, fitted) 5.1-8.1%. Against: Algorithm 1's split 0.28-0.56%, fixed 0.5
2.8-5.6%, fixed 0.7 3.5-5.6%. The closed form loses even to a fixed split.
Why. The saturation split is above beta* in 80-93% of questions at g_b >= 1e6 (too little backhaul band: the
sub-saturation delay of prop:below), but at g_b = 1e8 on the synthetic layouts it sometimes asks for almost the whole
band for one far territory while the optimum leaves that territory saturated (max regret 560% at beta = 0.1). So beta_1
is neither a reliable bound (beta* <= rounded-up beta_1 in 83-100% by budget; restricting the search to splits at or
below it keeps 8.4-10 of 10 grid points and costs up to 17.8% mean at 1e8 on part a) nor a good estimate. Together with
10o (square-root headroom law, negative) this says the optimal split is set by the sub-saturation delay and by which
territories are worth carrying, which no one-line formula here captures; Algorithm 1's numeric minimisation of the full
model is needed. Not for the paper beyond, at most, the Lambert-W expression of beta_1 as a description of Cor. cor:sat.

## 10am. Independent check of draft 27 (20 Dec 2026; claude/twc/CHECK_TWC_REPORT.md) and draft 28
The check reproduced every verdict of tests 13-21, the totals, protocol integrity of tests 16-21, the Prop. 16 / LP /
group / Prop. 15 numbers and all 16 propositions (as stated). Findings verified here before changing the paper:
F1 a sentence inside a % src comment (true; fixed). F2 p <= 0 in 39-41% of paper-layout fits, not a quarter, and the
elasticity statistics used p clipped to [0.05, 1] (true: check_kappa_power.py now prints section (3) without clipping;
on fits with 0 < p <= 1: e median 0.110/0.137 paper, 0.040/0.036 Chicago, max |d ln K_c| 0.140, Cor-4 cost max 1.22%;
second-order term <= 0 in 28/33 paper fits; text rewritten). F3 the factor four needs equal curvature; for two channels
the factor is at most (1 + sqrt(L/m))^2 (re-derived: regrets (L/2)(x-x1)^2 and (m/2)(x2-x)^2 give nominal/minimax =
(1 + sqrt(L/m))^2 or (1 + sqrt(m/L))^2 by which channel is nominal; fixed). F4/F9 Prop. 16 assumes store and forward,
the share W_b and the simulator's 2 s channel; "nor before" read as the later time (fixed; the checker's cut-through
numbers are not in the paper; CORRECTION 22 Dec: this said its scripts were not in the repo, which was wrong - they are on
branch twc-check, f4ed3be, and only my local clone had not fetched it; superseded by 10ao). F5 abstract "all results" (fixed). F6 under the
first-draft bars test 20 fails 3 (T2 cp a 1.82%, T5 F10 b 57%, T5 U6 b 60%) and test 21 fails 3 (T2 cp a 1.49%, T5
F10 b 68%, U6 b 62%) - verified from the score files; added. F7 LP paragraph not labelled post hoc, cut loop stopped in
14 of 72, finer-slot sentence had no committed output (removed), group extrapolation qualified; converse3 docstring
corrected. F8 window-clipped penalty (fixed). F10 tests 11-21 (fixed). F11 per-field ranges instead of n = 4 t-intervals;
"within the spread" removed. F12 chronology, SIM2 scope, tautology, "as Cor. 3 predicts", Prop. 16 maxima (4.6% at 1e4
and 1e10, 13.8% at 1e8; recomputed) (all fixed). F13 step wording, Prop. 8 upload term, yates2021 removed from the
multi-UAV list (it is a survey), xu2022 description reduced to what its abstract says, alavicheh2024 "closed-form split"
kept: Eq. (25c) of arXiv 2407.15463 gives mu_a* in closed form at the active backhaul constraint (read through a fetch
tool's account of the PDF, not checked against the published version).

## 10an. Why the fleet survives a channel change and the split does not; the mean rate explains the moves (22 Dec 2026; post hoc)
Files: check_fleet_margin, check_fleet_noise, check_decision_margin, nominal_replicates + check_nominal_replicates,
mean_rate_runs + check_mean_rate (.py/.txt, rows/runs CSVs). Seen seeds only; nothing here is registered.
(1) Proposition (prop:margin). For J_N, J_w > 0 on a finite set, margin m, effect d = ln J_w/J_N:
    ln J_w(x_N)/min J_w = max_x [d(x_N) - d(x) - m(x)] <= max_x [d(x_N) - d(x)]. For J_c = kappa0(K)/f with ANY kappa0 the
    effect is free of kappa0, and K_N stays optimal exactly on an interval of access rates. 20000 random models: 0 violations.
(2) Both decisions on one scale (tests 19-21, 3840 pairs): unevenness between neighbours 1.42% (fleet) vs 4.26% (split); nominal
    margin 11.42% vs 1.80%; loss 0.28% vs 3.56%. Step-free (local parabola) median loss 0.02% vs 0.24%: integrality is part of
    the fleet's margin, not all. The nominal margin is an advance test: >= 10% -> fleet moves in 2.9%, mean loss 0.11%.
(3) What moves the fleet where it moves? Three hypotheses, two rejected:
    - NEGATIVE: the f model (fixed kappa0) predicts 0-6% of the moves.
    - NEGATIVE: single-run variation. Two shadowing realisations agree (72-94% of the variance of the change between fleets
      repeats), and nominal replicates (band x 1 +- 0.1-0.2%) move the optimum in 0.9% (cluster patrol) / 11.8% (C4) of the runs.
      Averaging nominal runs does not help (loss 1.62 -> 1.54%).
    - CONFIRMED: the mean rate through the real planner and simulator. Deterministic runs at C1_eff reproduce 69-91% of the moves
      exactly and explain 50-82% of the variance between fleets.
    Not separated: re-planning at the lower rate against longer hovers under the same plan (the run contains both).
(4) CORRECTION of 10z addendum 1 and of the paper (sec:fadetheory, conclusion): "it must come from how the planners respond to
    random hover times" was inferred by elimination and is wrong. Over the (split, fleet) grid the effective-rate run correlates
    0.71-0.96 with the channel's change of J_c in 23 of 24 cells (0.44 in the last, a / cluster patrol / F3, the smallest effect);
    kappa0/f only 0.00-0.46. The failing part is the fixed kappa0, not the effective rate of Prop. 12.
(5) Design without fading simulation: argmin of J_c(effective-rate run) + (J_N - Jc_N): mean regret 0.67 / 0.45 / 1.06 / 1.49%
    (C4 a, cp a, C4 b, cp b) against 4.55 / 1.49 / 4.00 / 4.82% for the nominal design; better in 23 of 24 cells (worse: b cp F3,
    1.38 vs 1.24%). Candidate for a registered test 22 on new seeds.

## 10ao. The delivery converse for any causal scheme (22 Dec 2026; check_delivery_converse4.py/.txt/_rows.csv; post hoc)
Removes the store-and-forward assumption found by the independent check (F4). No bit leaves before the upload starts (t_a), the
chunk is complete no earlier than the upload ends (t_u): D >= min{landing, max(t_u, t_a + tau_a)}, whatever the upload's rate
profile. LP: release at t_a, completion >= that time. Equal share above Prop. 16: 1.18 / 12.35 / 14.60 / 2.98 / 0.95% median at
1e4 / 1e6 / 1e7 / 1e8 / 1e10 (store and forward: 1.18 / 12.24 / 14.05 / 2.72 / 0.53). Above the LP: 0.96 / 6.94 / 9.36 / 0.91%; best
scheduler above it 4.97 / 6.12% at 1e6 / 1e7. 15 of 72 cut loops stopped at 30 rounds (bound still valid). The edited code reproduces
the 128 committed store-and-forward bounds exactly. Still assumed: the share W_b and the simulator's 2 s channel. The group MILP of
10aj remains store and forward.

## 10ap. Test 22 (registered 788e382, 22 Dec 2026; HELDOUT22_EFFRATE.md; seeds 260 a / 261 b; 20254 simulations): 19/20
Design for a fading channel from deterministic runs at its effective rate (Jc_E + nominal penalty). Independent recompute
(verify_heldout22.py, registered before the runs) agrees 20/20; manifest unchanged; no job missing or duplicated. The runs went through one
worker restart without interruption.
                                    C4 a    cluster a   C4 b    cluster b
  nominal design, mean regret       4.32%   0.85%       5.43%   3.18%
  E1 effective-rate design (<= 2%)  0.48%   0.48%       1.33%   0.84%
  E2 ratio (<= 0.5)                 0.11    0.57 FAIL   0.25    0.26
  E3 better in (>= 5 of 6)          6       5           6       5       (worse: cluster patrol, F3, both parts)
  E4 correlation >= 0.6 in          6       5           6       6       (fixed-kappa0 model lower in all 24)
  E5 loss at margin >= 10%          0.02%   0.00%       0.07%   0.01%
  secondary argmin J_E (no bar)     0.11%   0.48%       0.81%   0.63%
E2 failed where the nominal design loses little. Post hoc (posthoc_t22, posthoc_t22_twostage): Algorithm 2 run in the effective-rate
simulator 0.11 / 0.48 / 0.82 / 0.63% with 17-19 runs, against 0.00-0.04% in the channel itself (so simulate the fading when
possible); weakest C4 b F10 3.20%, max 19.2%. Nominal fleet + split from ten effective-rate runs: 0.61 / 0.48 / 0.65 / 0.63%.
The margin as an advance test is weaker than on tests 19-21: >= 10% -> 0.03% mean (max 2.0%), below 5% only 0.30%; on part b the
fleet moves in 4.6% at >= 10% and 1.1% at 5-10%, so a small margin does not predict a move there. Paper wording softened (draft 30).

## 10aq. The split theory without kappa0/f, the direction of the split under fading, and the price of not simulating
## (23 Dec 2026; check_rate_reading, check_fine_structure, check_model_floor, check_fading_direction .py/.txt; post hoc, tests 19-22)
(1) Assumption (R): at fixed K, J_c = J(K, u), u = 1/C_1, J(K, .) increasing and convex. kappa0/f with any kappa0(K) is one case.
    Proposition 5, Corollaries 1-2 and Proposition 6 need only (R), since 1/C_1 is strictly convex decreasing in beta. Propositions 8 and 9
    (prop:below, prop:line) still use kappa0/f. Data: one increasing convex curve of u per fleet size leaves sd 1.9-3.4% of 28-34%.
(2) Direction (prop:direction). If delta = u_w - u >= 0 is nonincreasing in beta, J(u + delta) - J(u) is nonincreasing, so with the same
    penalty the optimal split cannot fall, for any J satisfying (R) and any penalty. Proved for a lower mean gain (needs only
    ln(1+x) >= 2x/(2+x)); numerically for log-normal shadowing above 5 dB SNR and with fast fading from -30 dB; holds at all grid points of the
    six channels. 20000 random objectives: 0 violations (item 4).
    WEAK in the data: the smooth trend moves up in 7-15% (never down), the channel up in 35-38% and DOWN in 19-29% at fixed fleet.
(3) Why: fine structure. J_c = S(K, u) exp(eps), sd of eps 2-3% nominal, 3-5% in a channel. Correlation of eps with the channel's eps: nominal
    run 0.05-0.26, effective-rate run 0.51-0.75. The nominal optimum partly fits deviations the channel does not share. Smoothing the nominal curves,
    with no channel knowledge, lowers the mean loss 1.36/4.14/3.54/6.13 -> 1.04/3.44/2.06/4.87% (cp a, C4 a, cp b, C4 b).
    NEGATIVE: reading the nominal curve at the channel's rate (no new runs) helps only slightly more: 0.86/3.15/1.55/4.44%.
(4) Floor (prop:floor). A rule chosen independently of eps loses E ln(min S / min J) >= E max_A(-eps) - delta. The direct estimate of the
    middle term (1.01/2.49/2.31/3.42%) is NOT used in the paper: the fit follows part of eps, and for cluster patrol designs that are only nearly blind
    fall below it (e.g. smoothed at the channel's rate, 1.55 against 2.31 on b), so eps there is not independent of the nominal run.
    Used instead: eps permuted within each curve, where blindness holds by construction: a perfect smooth model loses 0.75/1.84/2.17/2.65%.
    The anchored model with the simulator's own penalty (sees eps only at 0.9) loses 1.49/2.35/2.18/3.44%.
Limits: eps is measured against a ten-point convex fit, so it contains any systematic departure from (R); all post hoc on seen seeds.

## 10ar. Test 23 (registered 37ef061, 23 Dec 2026; HELDOUT23_LAYOUT.md; second measured layout, 151 Los Angeles highway detectors; seed 262;
## 13338 simulations): 63/72. The search holds; the blind fleet does NOT.
Raw runs committed (cc87725) before scoring; no job missing or duplicated; manifest unchanged; independent
recompute (verify_heldout23.txt) agrees 72/72.
  H (test 19's bars) 37/40: screened search 0.00-0.09% in all 12 comparisons, 19 runs; <= coordinate descent 12/12, <= BO-20 11/12 (FAIL cluster patrol F3, 0.09 vs
    0.06%). FAIL H5 both planners: fleet the same with and without urban interference in 83.3 / 89.6% (bar 90%).
  T (test 20's) 10/14: FAIL T1 1.98 / 1.55% (bar 1.5; max 15.0 / 14.4%), FAIL T3 79 / 83% (bar 85). T2 10.3 / 3.4%, T4 6.1 < 9.2, 3.2 < 7.9, T5 73-78% pass.
  E (test 22's) 8/10: effective-rate design 1.79 / 0.92% against 6.04 / 5.20%; ratio 0.30 / 0.18; correlations 0.79-0.98. FAIL E5 1.32 / 1.43% (bar 0.5).
  N (new) 8/8: N1 5.26 < 6.04, 3.25 < 5.20%; N2 0.82 vs 0.16, 0.64 vs 0.23; N3 5.47 / 2.46%; N4 4.57 / 3.56%.
CORRECTION of the paper's claim (abstract, conclusion, contribution 5): "in the tested cases the fleet can be chosen before the channel is known" is false
since test 23. The claim now reads: 0.00-0.45% on two layouts, 1.6-2.0% (bar failed) on a third.
Why (post hoc; check_margin_t23, check_fleet_scope, check_robust_fleet): prop:margin holds as an identity, but the channel's effect on the neighbouring fleets
  is less even (median 3.7% vs 1.4%) and the margins are smaller (7.1 vs 11.4%); the fleet moves in 31% of the pairs (8% before), 157 of 179 moves from 4 to 3.
  NEGATIVE: the nominal margin does not predict it (10-20% margin: still 16.7% moves, 1.3% loss). NEGATIVE: hover share and extra hover share correlate with
  the loss at only 0.37-0.44 here and about 0 before. NEGATIVE: the fixed-kappa0 model predicts none of the moves. NEGATIVE: a robust fleet from
  effective-rate runs over the seven channels helps little (1.37 / 1.29%), and even the oracle's single fleet (smallest worst case) loses 1.34 / 0.56%.
  Not known: which property of the layout makes the effect uneven. One seed, one inventory.
Repair (post hoc, check_fleet_upto): the inventory belongs to the fleet, so a UAV can stay on the ground. Nominal fleet as an upper limit, number flown and split
  chosen in the channel: 0.36 / 0.00% on LA (max 13.3%), 0.00-0.32% on tests 19-22; one spare UAV: 0.00% on average everywhere (max 2.2%). With the
  choice made from effective-rate runs instead of fading simulation: 2.15 / 0.96% on LA, so without fading simulation the repair gains
  nothing over the effective-rate design itself (1.79 / 0.92%). Needs a registered
  test on new seeds before it is claimed as a rule.

## 10as. Research on the failed blind fleet and its repair (23 Dec 2026, post hoc on tests 19-23; check_reach, check_fleet_direction, check_fleet_slope)
(1) Why the nominal fleet becomes too large on LA: NOT explained. Four explanations tested, none usable as a rule.
  a. Energy reach. A sensor at r is served with a full buffer iff 2 Pf r/v + Ph B u <= U/K, so r_reach(K, u) = v (U/K - Ph B u)/(2 Pf) shrinks with K and u.
     REJECTED for the down-moves: no weight is stranded at K_N or K_N - 1 in any test-23 pair (added stranding < 0.5 points in all 5184 pairs of tests 19-23).
     It does describe the upper side: at K = 5 sensors start to drop out in every layout (1.4-4.1% of the weight even at an unlimited rate).
  b. Commute share. For J_c = kappa0(K)/f and ANY kappa0(K): d2 ln J_c/dK du = (h/(K u f^2)) [a(2 + b') - 1], a = t_c K Pf/U, b' = a(Ph - Pf)/Pf: a slower rate pushes
     the fleet down iff a > 1/(2 + b') (0.464 here). Identity checked on 20000 random sets. NEGATIVE as a predictor: right sign in 54% of the 89 clear slopes; correlation
     of measured and model slope -0.44 (0.15 without stranded sensors).
  c. The same with one term per k-means territory (own commute, load, hull area): correlation 0.10 over all K, 0.51 at 3->4. NEGATIVE.
  d. The slope gamma_K of ln J_c(K+1)/J_c(K) in ln u repeats across seeds on Chicago (cluster patrol 3->4: +3.4..+4.3 per 100 ln u from nominal runs, six seeds) and is
     largest at 3->4 on LA (+4.9, both planners): a property of layout and planner. As an advance test (fits of nominal curves read at u_w): correlation 0.63 with
     the simulated worst case, 85% of flagged questions are bad, but only 25% of the bad ones are flagged. Not usable as a guarantee.
(2) The repair has a guarantee that needs none of this (cor:upper). Buy a limit Kb >= K_N, fly any K <= Kb with its best split. With d, m of prop:margin for the
     fleet (split re-optimised): ln loss <= max_{K > Kb} [d(K_N) - d(K) - m(K)]^+, and the loss is zero iff a best fleet of the channel is <= Kb.
     Proof: the rule does at least as well as K_N; ln V_w(K_N) - ln V_w(K) = d(K_N) - d(K) - m(K); fleets <= Kb are available. Only margins ABOVE the limit matter.
     Seen data: median nominal margin of one UAV more is 35.1 / 40.4% on LA (one fewer 12.3 / 5.5%), 8.3-61.1% on the other layouts.
(3) Test 24 registers it (a0b4892; dev_t24.txt).

## 10at. Test 24 (registered a0b4892, 23 Dec 2026; HELDOUT24_UPPER.md and HELDOUT24_ERRATUM.md; Los Angeles layout, seeds 263, 264 at 3.04 MJ (u1), 265 at 4.39 MJ
## (u2); 21546 simulations): 13/16. The nominal fleet as an upper limit
Raw runs committed (e9ef46f) before scoring; no job missing or duplicated; manifest unchanged; recompute verify_heldout24.txt.
  u1: C4 0.05%, cluster patrol 0.05% (bar 0.75) against 1.32 / 1.83% for the fixed nominal fleet; with a spare 0.03 / 0.03%; larger fleet wanted in 0.7 / 1.0%. 8/8.
  u2: C4 0.17% against 2.10%, spare 0.23%, larger wanted 3.8%: 4/4. Cluster patrol FAILED U1 (0.97%, max 29.5%), U2 (against 1.61%), U4 (14.9% > 10); spare 0.29% <= 0.30: 1/4.
The fixed fleet of test 23 fails again on two of three new fields' averages (1.06-2.18% per seed and planner), so its failure is not one seed's accident.
Where the limit binds (posthoc_t24): u2 cluster patrol with K_A three below K_reach (7 of 48 questions) loses 4.85%; K_A = K_reach never wanted a larger fleet (1158 pairs), as the
  reach argument of 10as (1a) says: beyond K_reach sensors drop out, so the margin above is large.
Advance test (check_upward_margin). Nominal margin of the best larger fleet; larger fleet wanted in: below 5% 22% of 612 pairs, 5-20% 3.2% of 1500, from 20% 0 of 4800 (tests 19-24).
  A 5% threshold read off test 24 alone (0 of 1494) did NOT hold on tests 19-23 (48 of 4806). Recommendation: one spare unless the margin is large.
Not tested: the spare rule on other layouts with registered verdicts (seen data only: 0.001% mean on the grid, tests 19-23); its cost; inventories that cannot be pooled.

## 10au. What a purchased UAV is worth (24 Dec 2026; check_spare_value, check_purchase_bound; test 25 registers it, c1c3ca2)
Setting: the energy inventory is fixed, so a UAV more brings no energy; only purchase is priced. Price rho = relative age increase (in ln) that the owner accepts to save one
UAV. Limit Kb: any K <= Kb may fly on site. v_w(Kb) = ln[min_{K<=Kb} V_w / min V_w]; purchase cost C(Kb) = rho Kb + E_w v_w(Kb).
(1) The UAV that raises the limit from Kb-1 to Kb is worth s_w = [min_{K<Kb} ln V_w(K) - ln V_w(Kb)]^+, zero unless a best fleet of channel w is >= Kb.
(2) K_rho = argmin ln V_N(K) + rho K, m_rho its margins (>= 0). Then C(K_rho) - min C <= E_w max_K [d(K_rho) - d(K) - m_rho(K)]^+.
    Proof. Let K' minimise C. If K' > K_rho: C(K_rho) - C(K') = -rho (K' - K_rho) + E[v(K_rho) - v(K')]. In a channel where v differs, K* in (K_rho, K'] attains min_{K<=K'} and
    v(K_rho) - v(K') <= ln V_w(K_rho) - ln V_w(K*) = d(K_rho) - d(K*) - m_rho(K*) + rho (K* - K_rho), and rho (K* - K_rho) <= rho (K' - K_rho). If K' < K_rho:
    C(K_rho) - C(K') = rho (K_rho - K') - E[v(K') - v(K_rho)]; with K1 the best fleet <= K' in w, v(K') - v(K_rho) >= ln V_w(K1) - ln V_w(K_rho)
    = d(K1) - d(K_rho) + m_rho(K1) + rho (K_rho - K1) >= d(K1) - d(K_rho) + m_rho(K1) + rho (K_rho - K'). Both cases give the bound. QED
(3) One UAV more than K_rho is worth its price only if rho < E_w [d(K_rho) - d(K_rho + 1) - ln(V_N(K_rho + 1)/V_N(K_rho))]^+ (from (1), dropping the other fleets).
Checked: 200000 random cases, slack >= 0 to rounding; 1152 seen questions at five prices, no violation; the bound is 0 in 55-62% of them and loose elsewhere (mean 0.75-1.11
against 0.14-0.62).
Seen data (tests 19-24, 6912 pairs, 100 ln): second-last UAV of K_N worth 34.1, last 12.05, one more 0.13 (positive in 2.6% of the pairs; 5.1 there; max 25.9), two more 0.00.
By nominal margin of the larger fleets: below 5: 1.17 (102 questions); 5-20: 0.14 (250); from 20: 0.000 (800).
CONSEQUENCE: draft 33's advice "buy one UAV more unless the margin is large" is wrong for an owner who pays for it at more than about 0.1 (100 ln age per UAV) on average, 1.2 where the
margin is below 5. For K = 4 one UAV is 25% more fleet, so the owner would have to value 1% of age at about 20% of the fleet's price even in the second case. It is insurance
against a rare large loss (max 25.9), not a saving on average.
Pricing the nominal age (K_rho) is the useful rule for higher prices: mean excess cost 0.14-0.62 for rho 0.1-10 against 0.13-2.76 for K_N and 0.10-12.6 for K_N + 1.
Limits: channels weighted equally; hardware life, crew and charging not modelled; if each UAV brought its own batteries the question would be a different one (inventory grows with K).

## 10av. Test 25 (registered c1c3ca2, 24 Dec 2026; HELDOUT25_PRICE.md; paper layout 1.5 / 2.17 MJ, seeds 266-269; Chicago 3.46 / 5.00 MJ, seeds 270, 271; 31388
## simulations): 54/56. One additional UAV on the other layouts, and its value
Raw runs committed before scoring; no job missing or duplicated; manifest unchanged; recompute verify_heldout25.txt.
P1 (K_A + 1, number flown and split on site; 100 ln, bar 0.30): a1 0.09 / 0.00, a2 0.06 / 0.00, b1 0.02 / 0.05, b2 0.08 (C4) and FAILED cluster patrol 0.38 (max 16.4). P2 (bought only
where ITS margin < 5): same, FAILED there with 0.39. P3 the additional UAV is worth 0.00-0.56 (bar 1.0). P4 0.000 where its margin is >= 20. P5 the last UAV of K_A 7.65-19.70 (bar 5).
P6 K_rho 0.04-0.62 (bar 1.0). P7 K_rho below K_A in 7 of 8 (b1 C4 0.62 against 0.58, inside the 0.10 tolerance), K_A + 1 4.70-7.51.
CAUSE of the two failures: the rule, not the search. In all 20 losses above 0.04 K_A = 4 and the channel's best fleet is 6. The nominal age of cluster patrol has two minima there: K = 6 is 0.3-2.5
worse than K = 4, K = 5 about 20 worse (g_a >= 1e8, 200 kHz, g_b 1e8 or 1e10). A rule that looks one UAV ahead cannot see it. cor:upper has the max over ALL larger fleets, so the
right quantity is the margin of the best larger fleet; the registered simplification to K_A + 1 was mine and was wrong. (My first reading, a miss of the ten-point screen, was also
wrong: the loss on the grid is the same, 0.376.)
CORRECTED RULE (post hoc, check_gate_best): if the best larger fleet is < 5 worse in the nominal channel, buy up to it. Grid loss 0.015 in that cell; tests 19-25 (1472 questions) 0.031
against 0.151 for K_N, 0.014 for K_N + 1 and 0.043 for the registered gate, with 0.10 UAVs bought per design instead of 1.00. The best larger fleet is K_N + 1 in 124 and K_N + 2 in 8 of the
132 questions with a margin below 5. Not tested on new seeds. Worst case left 17.0.
Tests 19-25: larger fleet wanted in 26.0 / 2.5 / 0.0% of 792 / 2118 / 5922 pairs (best larger fleet < 5, 5-20, >= 20 worse in the nominal channel). Last UAV of K_N worth 11.77, one more 0.137.
The search in test 25 without a fleet limit (posthoc_t25): 0.00-0.09 in all eight cells, 0.000 in the failed one; with 15 points instead of ten 0.00-0.005. Every large search loss had its optimum at
model rank 11-14.

## 10aw. Is the full grid a sustainable alternative? (25 Dec 2026; check_grid_scaling, timing only, seed 1, rough: two timing jobs shared the two cores)
Yes, for the problem as posed (two scalars). With the C loops, C4, one core: 100 sensors 70 points 0.4 min; 200: 150, 2.6 min; 400: 310, 21 min; 800: 630, 181 min (plain Python 2.4 min to 9.3 h).
The screened search takes 0.1 / 0.5 / 3.1 / 23 min: 3.5 to 8 times less, and the factor stays below 10 because the search still needs one collection run per fleet size and the grid has ten splits.
Grid points are independent, so they also run in parallel. The paper must not claim that the model is needed for computational reasons.

## 10ax. Which extension makes the design problem too large for a grid AND has something to gain? (25 Dec 2026; all exploratory, seen seeds and layouts, nothing registered)
New coupled probe simulator dyn/coupled.c (collection and delivery together, 2 s step, fixed cyclic tours per k-means territory, about 5 ms a run); against cluster patrol of the main simulator on 12 cases its
collection age is within about 1-13%, its GS-side age similar. It is a probe, not a replacement.
(1) SPLIT THAT CHANGES WHILE FLYING. Genie (whole band for both links, main simulator, seeds 252, 253): headroom median 3.6%, mean 4.4%, up to 20%; 200 kHz with g_b 1e7-1e10 mostly 5-19%, 1 MHz mostly 0-9%
(check_dynamic_headroom). Probe, 384 settings (check_dynamic_policies): against the best fixed split, idle rule (an idle link's band goes to the other link; fixed split when both are active) -5.0 on average (-9.8 at
100 kHz, -0.8 at 1 MHz), genie -9.1. NEGATIVE: the price rule from our own formulas (value of a second of hover J_k(1+b')/f_k, of a queued chunk w x gap) -2.9 untuned, -4.1 with its weight tuned; it is better
than the idle rule in only 12% of the settings and worst at low g_b, where chunks that will not finish before landing are worth nothing and the rule ignores it. The idle rule has two numbers (split, fleet), so
a changing split does NOT make the grid infeasible. (The idle rule was tuned on the runs it is scored on; part of its lead is selection.)
(2) SEVERAL GROUND STATIONS sharing one band and one energy inventory: shares u_g, w_g, split beta_g, fleet K_g: 4G - 2 decisions. 12 settings (3 layouts, G = 3, 4, 200 kHz / 1 MHz, g_a = g_b = 1e8), shares in twelfths;
choices on two replicates, scores on two others (check_multicell_headroom). Against load-proportional shares: optimum of the full table -8.6 on average, down to -28.6; the better of equal and load-proportional -3.6.
Formulas alone (check_multicell_model): correlation with the simulated ln J over the shares 0.92-0.99, but the design they pick is WORSE than load-proportional, +4.8. Formulas + simulation (check_multicell_budget):
dynamic programming on the model, simulate the proposed cell designs, correct, repeat with optimism: -1.1 / -4.7 / -6.7 / -6.7 after 12 / 24 / 48 / 96 runs; local search without a model +26.5 / +14.5 / +0.2 / -4.1; same loop with a flat
model +92 / +34 / +21 / +14. The table takes 7290-9720 runs.
CAUTION: with orthogonal bands the cells are independent given their shares, so the full table grows only linearly with G and is hours, not years; the local search starts from a poor split and fleet
(0.65, 2); one or two layouts drive the largest gains; shares in twelfths make load-proportional rounding matter; cluster patrol only; the loop's allowance (1% steps) was chosen here.

## 10ay. Several ground stations that reuse one band: the log-priced design method (25 Dec 2026; exploratory part, seen seeds)
PROBLEM. G stations at given places, band of S = 12 slices, one energy inventory. Station g uses slice s for access, for backhaul or not at all (a_gs), gets the energy share u_g (steps of 0.02) and flies K_g UAVs. Stations may use the same
slice and then interfere (dyn/network.c: instantaneous interference, all stations simulated together, 2 s step; equal to dyn/coupled.c bit for bit for one station, 3 cases). Minimise J = sum_g J_g. 3^(SG) band maps: no table.
METHOD. One run is one log per UAV: shares of time touring f, hovering h, commuting c (f + h + c = 1; c is commute time LESS the tour legs skipped by going home), age at collection, queue record, snapshots of who sends where.
(A) Time-share prices. With sortie time T = E/(P_f (1 + om h)), c = t_c/T, h = Lambda/C_1, om = (P_h - P_f)/P_f and J_c = kappa/f: d ln J_c/d ln E = -c/f; d ln J_c/d ln C_1 = -(h + c om h/(1 + om h))/f. For finite changes
    h' = h x, c' = c y (1 + om h')/(1 + om h), J_c' = J_c f/f' (x, y: relative change of upload time and of 1/energy).
(B) Queue price. d J/d ln C_2 = -sum over chunks of w x (age drop at delivery) x (time since the queue's busy period began); 0 for chunks delivered by landing. THIS IS INFINITESIMAL PERTURBATION ANALYSIS, not new (RELATED_WORK_NOTES).
(C) Band map. The rates of every UAV under another map are computed on the logged snapshots, with interference and with the other stations' activity rescaled; (A) and the scaled delivery penalty then give all J_g.
(D) All logs are kept. Station g's age at a new design is interpolated in ln over the nearest logs, nearness counting only what matters to station g; so a good setting of one station found in one run is combined with that of another
    station from another run, and a failed run corrects the next plan. Greedy planner over single moves and energy + fleet pairs; the best simulated design never gets worse.
(E) Reach test, corrected today: the first version called the log's OWN design infeasible in 6 of 12 settings (check_log_stuck) and was blind around it. Now a station whose run served all its sensors is feasible at that design.
From (A), derived, NOT tested: K stationary iff c/(1 + om h) = h + p f with p = -d ln kappa/d ln K; at an interior energy optimum of the collection age u_g is proportional to J_c,g c_g/f_g.
HOW GOOD ARE THE PRICES (check_log_prices, _prices2, _predict): backhaul 0.99 correlation with finite differences, ratio of sums 0.81. Access 0.81 / 0.91 / 0.94 at steps of 8 / 20 / 35%. ENERGY ONLY 0.42 / 0.69 / 0.54 (whole sorties make the
age jump). Read per station instead of per UAV both fail (0.20, 0.23). Other designs 1 / 4 / 10 / 20 moves away: correlation 0.90 / 0.87 / 0.87 / 0.85, error sd 2.6 / 4.6 / 6.9 / 10.6 (100 ln).
DEVELOPMENT (check_log_search, 12 settings; the variant "mid" was chosen on them): 10 runs = 160 evolutionary runs (-40.9 both), 40 runs -43.2 against -43.3 for 2560; best known -45.5.
OTHER LINK BUDGETS (check_log_links, 48 seen settings, frozen settings): 40 runs -45.5, evolutionary search with 640 runs -45.0; every sensor served in 48 against 39 of 48.
REFERENCE CORRECTED (check_log_reference). Design D (orthogonal bands, energy by load) leaves sensors unserved in 16 of those 48 settings, so scores against it overstate gains. Against the better of two tuned conventional reuse designs, C (energy by
load) and C2 (energy by our start rule), 40 runs give -7.8 / -7.2 on average, -4.6 in the median (12 / 48 settings), and are worse by more than 1 in 0 / 6. Quote gains against that reference only.
Before the correction (E) the method lost to evolutionary search beyond about 12 s of computing and to C in 2 of 12 settings.

## 10az. Test 26 (registered d7d3a50, 25 Dec 2026; HELDOUT26_STATIONS.md; seeds 272-285, 64 settings, raw runs eaac860 committed before scoring): 24/24
Manifest unchanged; verify_heldout26 simulated all 1024 stored designs again (largest relative difference 2e-16). 100 ln of the summed age, tour starts not used for any choice; reference = better of C and C2, setting by setting.
  part                       n   mid (40 runs)  median   light (10)   evo 40 / 320 / 640       mid - evo at 320
  a paper, new positions    24      -13.4       -14.4     -11.3       -5.2 / -11.0 / -11.8         -2.4
  b ring and core layouts   16      -24.9       -20.8     -21.4       -8.5 / -18.6 / -20.7         -6.3
  c five stations            8      -10.0        -7.7      -8.7       -1.5 /  -5.1 /  -6.4         -4.9
  d Chicago, Los Angeles    16       -6.9        -2.8      -6.2       +2.7 /  -2.2 /  -3.4         -4.7
All sensors served by ours in 64 of 64. P2: worse than the reference by more than 1 in 2 of 64 (both Chicago, 4 stations, 1 MHz: +1.4, +1.7).
Post hoc (heldout26_posthoc.txt): all 64: mean -14.2, median -9.1 (13% and 9% lower age). 200 kHz: -22.5 (median -19.6); 1 MHz: -5.9 (median -3.3). In our designs 58% of the slices carry access at one station and backhaul at another; a common split
cannot do this. Seconds (one of two busy cores): light 0.6-0.8, mid 6-21, 640 evolutionary runs 14-31.
LIMITS. (1) The gain is small with a wide band. (2) Part d has old sensor positions (new priorities only). (3) One simulator, ours, with fixed cyclic tours; the planner shares its physics, so the test shows efficiency of the search, not truth of the
model; the event-driven simulator, C4 and other planners are not tried. (4) Competitors are plain evolutionary search and tuned common splits; no surrogate-based optimiser yet, which a reviewer will ask for. (5) The simulator takes about 14 ms, so
fewer runs matter in practice only where a run is expensive (event-driven simulation, real flights). (6) No optimality bound. (7) Bars were set after a replay that passed them.
NEXT: Bayesian optimisation with per-station outputs as competitor; ablation (planner without the prices); transfer of designs to the event-driven simulator; test of the untested consequences of (A).

## 10ba. Competitor, ablation, transfer: development on 28 seen settings (25 Dec 2026; check_log_ablation, _transfer_dev, _ours3; exploratory). 100 ln against the better of C and C2
ABLATION, 40 runs: full method -14.3; without time-share prices -7.5; without the queue price -5.2; without interference in the recomputed rates -7.4; without all three -3.1; only the log of the best design (first version) -7.9.
NEGATIVE: the average of the two nearest logs per station is no better than the nearest one (-14.3 against -14.4). What matters is that every station may use another log. The paper can describe the simpler form ("nearest log per station") only after a test
of that form; tests 26 and 27 used two.
BAYESIAN OPTIMISATION (bo_stations.py): one Gaussian process per station -8.2 / -12.1 / -14.0 at 40 / 80 / 160 runs; one for the sum -1.2 / -6.6 at 40 / 80. So the per-station version is the competitor to report.
NEGATIVE: ours3 (Gaussian process on the error of the log-priced prediction) -14.3 / -15.8 at 40 / 80 runs; Bayesian optimisation started from our first ten runs, without the prediction, -14.5 / -16.4. The prediction adds nothing once statistics
take over: its value lies in the first 10 to 40 runs. For budgets of 80 and more the better procedure is ours first, then Bayesian optimisation (not tested on new seeds).
EVENT SIMULATOR (event_stations.py + dyn/evtnet.c): each station flies its own dyn_env.DynSim; unknown data rates 0.5-1.5 x the mean; separately written interference and delivery code. Ages with cluster patrol differ from dyn/network.c by -3.6 on average
(sd 5.6) over 168 designs, with C4 by -16.4 (C4 collects better). Stored designs, not re-tuned: ours -12.3 (cluster patrol) and -13.0 (C4) against -14.3 in network.c; evolutionary search, 640 runs, -7.5 and -6.0 against -10.3, i.e. more of its gain is
specific to the simulator it was tuned in.

## 10bb. Test 27 (registered 5d5fa8f, 25 Dec 2026; HELDOUT27_COMPETITOR.md; seeds 286-293, 32 settings; raw runs 65d20b9 committed before scoring): 13/13
Manifest unchanged; verify_heldout27: 352 network designs again (2e-16), 32 of 256 event-simulator rows again (identical).
  mean / median, 100 ln      network.c         event simulator, cluster patrol    event simulator, C4
  ours, 40 runs            -15.1 / -13.0            -14.8 / -13.5                    -12.5 / -9.4
  ours, 10 runs            -12.8 / -10.9
  Bayesian opt. 40 / 80 / 160   -7.6 / -10.8 / -12.4 (means)    160: -11.1            160: -8.1
  without T / Q / I / all three  -9.3 / -6.7 / -8.0 / -3.9
Differences to ours at 40 runs (standard error): Bayesian optimisation 40: 7.5 (1.9), 80: 4.3 (1.6), 160: 2.7 (1.3; medians 5.0, 2.8, 1.5). Ablations 5.8 (1.1), 8.5 (1.9), 7.1 (2.5), 11.2 (2.3). Settings share layouts and seeds (G, band), so
these standard errors are too small if read as from 32 independent fields.
Our designs served every sensor in 32 of 32 settings in all three simulations; Bayesian optimisation at 160 runs in 30.
Narrow band carries the result: 200 kHz -23.3 / -23.0 / -20.0 (network / cluster patrol / C4), 1 MHz -6.9 / -6.7 / -5.0. At 1 MHz the queue price and the interference contribute only 0.7 and 0.6.
LIMITS. Bayesian optimisation is our own implementation with one seed; a reviewer may ask for a published package. The reference designs were tuned in network.c, not in the event simulator, as were ours. Interference model (path loss, no fading, ground path
extra loss 0.01) is common to both simulators. No optimality bound. Fleet and energy consequences of the prices still untested. Station places are given.

## 10bc. The queue price, corrected and proved (25 Dec 2026; check_queue_price.py/.txt, dyn/network_q.c)
CORRECTION OF 10ay (B). The derivative was written as "time since the start of the queue's busy period". That holds only for a constant rate. The code always used (bits sent since the start of the busy period) / (current rate), which is the right form
of the part WITHOUT coupling; no result changes. The part was also said to be 19% low for unknown reasons; the reason is the coupling below.
SETTING. Visits, upload ends and landings are given (they do not depend on the backhaul; true when no slice carries access at one station and backhaul at another). UAV k sends its chunks first in, first out at rate r_k(t) = e^th rho_k(t, B(t)), B(t) the set
of UAVs with queued data, rho_k piecewise continuous in t; landing delivers what is left. Chunk n of UAV k has generation time v_n; its delivery at D_n lowers the age of its sensor by a_n = [v_n - g(D_n-)]^+. J = (1/H) sum_i w_i integral of the age over the
window of length H. W_n: bits sent by k from the start s of the current busy period up to the end of chunk n.
PROPOSITION Q (price of the backhaul rate). Where no two events coincide,
    - dJ/dth = (1/H) sum over chunks delivered in flight, inside the window, of  w a_n (W_n + Q_k(D_n)) / r_k(D_n),
    Q_k(t) = sum over the busy periods of other UAVs m that end by emptying at a time t_m in (s, t) of  z_m [r_k(t_m; B without m) - r_k(t_m; B)],      z_m = (W_m + Q_m(t_m)) / r_m(t_m).
Proof. Between events J is a smooth function of the delivery times, and d(age integral)/dD_n = w a_n, since between D_n and the next delivery the age is lower by a_n. Chunks delivered by landing do not move. In flight D_n solves int_s^{D_n} r_k dt = W_n with s
fixed (the busy period starts at an upload end). Differentiate in th: r_k(D_n) D_n' + int_s^{D_n} (d/dth) r_k dt + sum of jump terms = 0. The integrand's explicit derivative is r_k, which gives W_n. The set B changes at upload ends and landings, which do not
move, and where another queue empties: t_m moves by t_m' = -z_m, and on that interval r_k takes the value for B without m instead of B, which adds z_m [r_k(t_m; B without m) - r_k(t_m; B)]. So D_n' = -(W_n + Q_k)/r_k(D_n). The same equation for the last chunk
of a busy period of m gives z_m. Emptying times are ordered and finitely many, so the recursion is well defined. QED
COROLLARY (the simple price is a lower bound). If r_k(t; B) does not increase when a UAV is added to B, then Q >= 0 and the price with Q = 0 is at most -dJ/dth. The condition holds here: (1/n) log(1 + n S) falls in n, and a further interferer lowers the SINR.
So a UAV that empties its queue earlier always helps the others, at its own station (sharing) and elsewhere (interference).
CHECK against finite differences of +-3% (8 tour starts): separate slices, 108 stations: ratio of sums 0.884 without and 1.003 with coupling, correlation 0.987 and 1.000; one / two / four UAVs per station 1.003 / 0.853 / 0.725 without, 1.003 / 1.001 / 1.009 with.
Stations reusing the whole band, 48 cases: 0.752 without, 1.017 with, correlation 1.000. The simple price is the smaller one in 156 of 156 cases, as the corollary says.
WHAT IS KNOWN AND WHAT IS NOT. Perturbation analysis of queues, including events that pass a perturbation on to other queues, is known (Cassandras and others). The formula for the age with band sharing and interference between stations was not found in our
abstract-level searches; claim it as an application with a new coupling term, not as a new technique.
USE IN THE PLANNER. The planner keeps the simple price: it recomputes the rates with the changed activity of the other UAVs, which already carries the coupling, so the full price would count it twice. Whether the full price without that step is better: not tested.
LIMIT. In our designs 58% of the slices carry access at one station and backhaul at another; there the backhaul also disturbs uploads and so moves the flights, which the proposition excludes.
SIZE OF THE PROBLEM, correction of 10ay: slices are interchangeable; distinct band maps 2.7e9 / 3.6e14 / 1.2e20 for G = 3 / 4 / 5, not 3^(SG).

## 10bd. Fading for several stations: simulators (25 Dec 2026)
dyn/network_f.c (generated from network.c) and event_stations_f.py + dyn/evtnet_f.c (written separately): channel law of tests 18-19 (uploads 6 dB per hover, Rician 15 dB; backhaul 6 dB correlated over 50 m, Rician 5-15 dB by elevation; the shadowing of a UAV
also acts on its interference at other stations; interference onto UAVs and from uploads at mean power). Checks (check_network_f*.txt): fading off = network.c in 24 of 24 runs at strict rounding; hover share at 1 MHz 1.129 times that without fading, 1.121 from
the harmonic-mean rate; first version treated the first partial step of a hover at the mean rate and missed half of the effect there, fixed. The two simulators agree within -1.2 to +0.1 (100 ln) with cluster patrol in 6 cases. Fading raises the age by 3-6 at
200 kHz and by -0.4 to +0.9 at 1 MHz at the start designs.

## 10be. How far can a design be from the best one? An interference-free bound (25 Dec 2026; check_gap_bound.py, dyn/network_i.c)
L_g(a, b, u, K): age of station g ALONE (no other station disturbs it) with a access and b backhaul slices, energy share u and K UAVs.
LEMMA M (backhaul). Same flights, visits and uploads; FIFO queues; rates r_k(t; B), B = set of UAVs with queued data, not increasing when B grows. If r2_k(t; B) >= r1_k(t; B) for all k, t, B, then every queue is at every time at most as long under r2, every chunk
is delivered no later, and the age of every sensor is at every time at most as large. Proof. Suppose the queues are ordered up to time t. Then B2 is contained in B1, so a queue k that is equally long in both systems drains at rate r2_k(B2) >= r2_k(B1) >= r1_k(B1): it
cannot become longer under r2. Arrivals and landings are the same in both. So the order is kept; with FIFO and equal chunks a shorter queue has delivered at least the same chunks, and the age falls in what has been delivered. QED  The argument also holds step by
step in network.c (rates fixed within a step from the queues at its start).
ASSUMPTION A (uploads). A higher upload rate does not raise the age. True in the time-share model; not always in the simulator, where shorter hovers change where the sorties end.
PROPOSITION G. Under A, every joint design has age at least  LB = min over energy shares (sum 1) of sum_g min over (a, K) of L_g(a, S - a, u_g, K).  Proof. Drop the interference: all rates rise. Turn unused slices into backhaul: the backhaul rate rises (n log2(1 + c/n) increases
in n) and nothing else changes. Only the energy still couples the stations. QED   Cost: 11 splits x 8 fleets x 49 shares = 4312 runs that simulate all G stations at once, then dynamic programming over the shares: 2-3 minutes, for ANY number of stations,
while the joint problem has 1e9 to 1e20 band maps. J / LB - 1 bounds the loss of any design against the best one, without knowing the best one.
What it is not: a bound for real systems (it holds for the simulated model), nor exact because of A; the script counts the stored designs with J < L and their size. Dropping the interference to get a bound is a standard step; new is only its use as a certificate for age here.

## 10bf. Test 28 (registered f0e7786, 25 Dec 2026; HELDOUT28_FADING.md; seeds 294-303, 41 settings WITH FADING; raw runs 15f86f8 committed before scoring): 15/15
Manifest unchanged; verify_heldout28: 656 network designs simulated again (2.2e-16), 40 event-simulator rows identical, no service flag differs, 15/15 verdicts by separate code. 100 ln, against the best of C, C2 and Deng's workload rule; "one" = nearest log per station.
  one, 40 runs: mean -12.6, median -7.9; light, 10 runs: -10.8 / -6.9; two logs (mid) -12.0 / -8.0; without prices and interference -2.2 / -1.4
  Bayesian optimisation per station 40 / 80 / 160 runs: -7.2 / -10.9 / -13.4;  TPE (Optuna) +6.0 / +5.1 / +3.0;  SMAC3 +5.4 / +4.0 / +0.4
  event simulator with fading: cluster patrol -12.7 / -7.5, C4 -11.7 / -8.8 (32 settings); every sensor served by "one" in 41 / 32 / 32 settings
  by bandwidth (all settings): 100 kHz -10.9, 200 kHz -25.0, 500 kHz -3.5, 1 MHz -4.4, 2 MHz -0.3; part b (same three fields at every width) -10.9, -16.0, -3.5, -0.6, -0.3
Paired, one minus: mid -0.5 (se 0.3), no prices -10.4 (2.2), BO 40 -5.3 (1.2), BO 80 -1.6 (0.8), BO 160 +0.8 (0.8), light -1.7 (0.4), TPE 160 -15.5 (2.1), SMAC 160 -13.0 (2.2). Settings share fields, so the se are too small if read as from 41 independent fields.
CONSEQUENCES. (1) The paper describes the simple form, nearest log per station. (2) Fading does not remove the gain. (3) The honest claim against Bayesian optimisation is runs: 40 of ours equal 160, 10 of ours equal 80. With 160 runs it is slightly better.
(4) At 500 kHz and more the gain is small or absent; four settings are worse than the reference by 1.5 to 2.2, all at 1 or 2 MHz. (5) The published packages, given only the total and the categorical map, do not beat tuned conventional designs with 160 runs: weak
competitors here, so they show the size of the space, not the strength of our method.

## 10bg. The bound of 10be on 20 settings of tests 26 and 27 (25-26 Dec 2026; check_gap_bound.txt; 10 per bandwidth drawn at random with seed 0; no fading; tour start 0, the start every method chooses on). Post hoc.
Age above the interference-free bound, 100 ln, mean / median / largest:
                          200 kHz               1 MHz
  ours, 40 runs       15.9 / 14.7 / 28.4     2.3 / 2.2 / 4.8
  ours, 10 runs       20.1 / 16.8 / 57.7     3.3 / 3.0 / 7.5
  C, tuned            47.6 / 38.0 / 89.2     9.6 / 9.9 / 29.0
  C2, tuned           45.8 / 37.7 / 91.4     9.5 / 6.8 / 28.3
The cautious bound (upload rate free between 50 and 100%) is lower by at most 0.7. Single stations are younger with interference than without (J < L) in 27 of 327 station cases, by at most 4% here and by 13% once in the first trial (seed 291): this is where the
assumption on uploads fails in the simulator.
READING. (1) At 1 MHz the small gain is not a weakness of the method: at most about 2% on average is left for ANY design. (2) At 200 kHz at most 16% on average is left, part of it the bound's own slack, because it ignores interference; conventional designs are 46-48 above
the bound. (3) The bound costs about two minutes, whatever G. LIMITS: simulated model without fading; assumption on uploads; in-sample tour start.

## 10bh. Small cases in which every design can be tried (26 Dec 2026; check_small_exact.txt; seen fields, no fading)
Two stations, four slices, energy steps of 0.1, up to 5 UAVs per station: 278 band maps x 9 x 25 = 62550 designs, all simulated; paper, Chicago, Los Angeles layouts at 200 kHz and 1 MHz. Distance to the true best in 100 ln, mean over the 6 cases (best found in):
  one 10 / 20 / 40 runs: 4.55 (3) / 2.38 (4) / 0.60 (5);  light 1.22 (4) / 0.60 (5) / 0.60 (5);  per-station Bayesian optimisation 7.88 (0) / 2.74 (1) / 1.93 (3);  start design 11.7 (0)
The one miss is 3.6 (Los Angeles, 1 MHz), and 40 runs of Bayesian optimisation end at the same design. The bound of 10be lies below the true best in 6 of 6, by 2.7 on average and 1.0 in the median (0.04 to about 12); most of its slack is in the 200 kHz paper case.
LIMITS: six small cases on seen fields; two stations only.

## 10bi. NEGATIVE FOR THE HEADLINE: the staggered split was missing from every reference (26 Dec 2026; check_staggered.txt; post hoc on test 28)
Our designs put the backhaul slices of one station where the other stations upload. This can be written down without a search: b backhaul slices per station, side by side, everybody uploads on all others (form T; form X leaves the others' backhaul slices empty). Tuned like C and C2 (b, three energy
rules, fleets: 606 to 644 simulator runs per setting), on the 41 settings of test 28 (100 ln, mean / median):
  staggered minus old reference (best of C, C2, workload rule): -9.4 / -2.0;  200 kHz -21.8, 100 kHz -5.0, 500 kHz -2.7, 1 MHz -0.8, 2 MHz -0.2;  better in 40 of 41;  T better than X in 39
  against the reference WITH it: one 40 -3.1 / -3.0 (worse by more than 1 in 10 of 41), light 10 -1.4 / -1.5, Bayesian optimisation 40 / 80 / 160: +2.2 / -1.5 / -4.0
So about three quarters of the gain of test 28 is one simple pattern. The registered verdicts of tests 26 to 28 stand for the references that they name, but -12.6, -14.2 and -15.1 must not be quoted as the gain over what a careful designer could do.
WHY THE PATTERN WORKS. Four kinds of disturbance on a slice (gains of 1e8 Hz): (i) UAV -> foreign station, backhaul on both sides: same order as the wanted signal, because both paths are line of sight over a kilometre or more; (ii) sensor -> foreign station: ground path, about 1e4 Hz, near the noise;
(iii) UAV -> foreign hovering UAV: strong, but the wanted upload crosses only 100 m and has 9 to 10 bit/s/Hz, so its rate falls and does not vanish; (iv) sensor -> foreign hovering UAV: medium. Aligned maps meet (i), staggered maps (ii) on the slow link and (iii) on the fast one.
PRIOR ART. The same idea is known in two-tier cellular networks as reverse time-division duplexing with in-band backhaul (Sanguinetti, Moustakas, Debbah, IEEE JSAC 2015, arXiv 1407.6481; found by abstract, not read in full). Cite it; claim only its use for age and what is added here.
METHOD FROM NOW ON (method29.py): staggered maps with energy and fleets from the collection model (3-4 runs, no tuning), then prices (to 40 runs), then per-station statistics. Development on 18 seen settings (check_method29.txt), against the reference WITH the tuned staggered split:
  4 / 10 / 20 / 40 / 80 / 160 runs: +3.3 / -2.5 / -3.4 / -3.6 / -4.5 / -4.9;  per-station Bayesian optimisation from the same staggered runs (check_stag_start.txt): 10 / 20 / 40 / 80 / 160 runs: +2.7 / +2.1 / -0.6 / -4.0 / -4.3
The prices matter for 10 to 40 runs; beyond 80 the two are close.

## 10bj. NEGATIVE: the bound's solution is not a design (26 Dec 2026; check_bound_design.txt)
Idea: take split, energy and fleet of every station from the bound of 10be and lay the backhaul slices side by side. It fails: alone, a station takes 3 to 6 backhaul slices and little energy, because uploads on the rest are fast; with the others present the upload rate falls to 0.3 - 0.8 of that, sorties
no longer reach the far sensors, and the age is 33 to 419 (100 ln) above the bound, against 11 to 28 for our searched designs (9 settings at 200 kHz, then stopped; 1 MHz not run). A guarantee for the staggered map does not follow this way.

## 10bk. An independent simulator on ns-3 (26 Dec 2026; ns3sim/stations_ns3.cc, stations_ns3.py)
ns-3 3.44 from the Python package index supplies events, mobility, the spectrum channel, loss, Nakagami fading, the interference sums and the Shannon error model; flights, buffers, ages and a DIFFERENT access scheme (stations poll their UAVs in turn, packets of 0.5 s, rate from the last packet, losses sent
again) are written afresh. Channel 0: free space; channel 1: distance exponent 2.2 (3GPP TR 36.777, UMa-AV, line of sight) with Nakagami fading per packet. First comparisons with network.c on seen seeds: collection age within 7% per station, total age 1 to 13% higher; one staggered design, two starts:
200 kHz 767939 (free space) and 832473 (channel 1) against 705075 (own, no fading) and 736552 (own, fading); 1 MHz 517360 and 521935 against 520563 and 518399. A run takes 2 to 11 s, network.c 0.03 to 0.13 s.

## 10bl. When does staggering pay, and can one run tell? (26 Dec 2026; check_stag_value.txt, check_stag_replay.txt; settings of tests 26 and 27, no fading, post hoc)
Same b, energy and fleets, aligned against staggered backhaul slices, 241 pairs in which every sensor is served and a prediction exists (of 318): staggering lowers the age in 229, by 15.1 on average (100 ln; 200 kHz 21.6, 1 MHz 9.5). It multiplies the backhaul rate by 4.4 (median; 5.6 at 200 kHz, 3.4 at 1 MHz).
Prediction from the ONE aligned run:  price (power law phi^(-P/R)): mean -7.0, correlation 0.78, mean |error| 8.2, sign right 0.93.  REPLAY (the logged queues served again at phi times the logged rates; visits, uploads and landings unchanged, exact for aligned maps): mean -17.7, correlation 0.95, error 3.1, sign 0.94.
  200 kHz: price 0.62 / 14.5, replay 0.80 / 6.0; 1 MHz: 0.98 / 2.9 and 1.00 / 0.7 (correlation / error). The replay overstates the gain at 200 kHz (-26.8 against -21.6); the price understates it, because data carried home have price zero but would be delivered in flight by a backhaul that is five times as fast.
The slope of the replay curve at phi = 1 is the queue price of 10bc.
NEGATIVE: the planner with replayed penalty curves instead of the price (method30.py, dyn/planner_r.c) does not design better: 18 seen settings, 10 / 20 / 40 / 80 / 160 runs: -2.0 / -2.5 / -3.0 / -4.3 / -4.8 against -2.5 / -3.4 / -3.6 / -4.5 / -4.9 with the price (check_method30.txt, check_method29.txt).
Once the start is staggered, what is left are small changes, for which the price is good enough. The replay explains the pattern; the method keeps the price.
NEGATIVE: a final selection of the design on fresh tour starts and channel draws at the same number of runs changes nothing (check_pick.txt: -0.05 to +0.08 in network_f, -0.5 to +0.7 in the event simulators). So the weaker transfer to C4 and ns-3 is not a matter of a lucky draw.
PRIOR ART of the pattern: reverse TDD with in-band backhaul: Sanguinetti, Moustakas, Debbah, IEEE JSAC 2015, doi 10.1109/JSAC.2015.2416991 (DOI to be checked); Wang, Hossain, Bhargava, IEEE TWC 2016 (joint cell association and bandwidth allocation, reverse TDD and soft frequency reuse). Abstracts only.

## 10bm. Test 29 (registered e6d48d8, 26 Dec 2026; HELDOUT29_FINAL.md; seeds 304-314, 36 settings with fading; raw runs 651e31d committed before scoring): 22/23
OLD = best aligned reference, NEW = OLD plus the staggered split tuned with about 620 runs, both chosen on the scoring draws. 100 ln, mean (median).
  network (30 settings): staggered - OLD -9.8, better in 29.  Ours against NEW at 4 / 10 / 20 / 40 / 80 / 160 runs: +3.9 (+2.8) / -2.0 (-1.4) / -3.6 (-2.6) / -4.4 (-3.0) / -6.3 (-4.9) / -7.9 (-6.5); against OLD: -5.8 / -11.7 / -13.3 / -14.2 / -16.0 / -17.7
    Bayesian optimisation from the same staggered runs, against NEW, 10 / 20 / 40 / 80 / 160: +6.7 / +3.6 / +0.2 / -4.2 / -6.1;  BoTorch (16 settings) 40 / 80: +2.6 / -1.1;  same 16 settings, ours minus BoTorch: -8.4 / -7.4
    ours 40 worse than NEW by more than 1 in 4 of 30; every sensor served by ours 40 in 30 of 30, by ours 160 in 27, by Bayesian optimisation 160 in 25
    by bandwidth, ours 40 against NEW: 100 kHz -6.4, 200 kHz -1.2, 500 kHz +0.2, 1 MHz -9.2, 2 MHz -1.7
  event simulator (22): cluster patrol -5.2 (-3.9), C4 -3.6 (-3.8) for ours 40 against NEW; staggered - OLD -10.2 and -11.1
  ns-3, designs taken over (22): staggered - OLD -18.0; ours 40 against OLD -14.4, against NEW +3.6 (median -3.0): V13 FAILED
  ns-3, method run on ns-3 (6): ours 4 / 10 / 20 / 40 against NEW +4.2 / -0.8 / -4.8 / -5.3, against OLD -11.4 at 40; Bayesian optimisation +3.6 / -0.3 / -2.6 at 10 / 20 / 40; every sensor served by ours 40 in 6 of 6
CAUSE OF THE FAILURE (post hoc). In the 18 of 22 settings in which ours 40 serves every sensor on ns-3 it beats NEW by 7.5 (median 3.3); in the other 4 it is 54 worse (one: +206). Its sortie energy is only 1 to 9% above the need of the farthest sensor in 20 of 22; uploads are slower on ns-3, and the sensor is lost. The search drives designs to
the edge of the reach in the simulator that it uses. The aligned and staggered references are at the edge or beyond as well (served on ns-3 in fewer than all settings), but choose the best of five designs on the scoring draws.
REPAIR under test: method31.py, reach margin (uploads q times as long as in the run must still leave every sensor in reach).

## 10bn. Reach margin, development (26 Dec 2026; method31.py, check_margin.txt; post hoc on the 22 settings of parts a and c of test 29)
Designs of 40 runs scored on ns-3 (nothing chosen there), 100 ln against the full reference, and settings with every sensor served: no margin +3.6, 18 of 22;  q = 1.15 +2.3, 19;  q = 1.25 +1.3, 20;  q = 1.4 -4.8, 22.  Price in our own simulator: -5.1 / -4.6 / -3.9 / -3.7; C4: -3.6 / -3.3 / -3.5 / -2.9. Test 30 registers q = 1.4 (6a0cb69).

## 10bo. Where the gain over the tuned staggered split comes from (26 Dec 2026; check_gain_source.txt; test 29, parts a-c, 40 runs, post hoc)
1 MHz (11 settings): ours -9.2; reference map with OUR energy and fleets -8.7; our map with the reference energy and fleets -0.1: the gain is energy and fleets. 200 kHz (13): ours -1.2, the two swaps +15.6 and +2.8: only map and energy together work. The reference has three energy rules (load, collection model, workload), none tuned step by step;
that is what the prices add. Our maps have different numbers of backhaul slices per station in 25 of 30 settings.

## 10bp. Distance to the bound for the final method (26 Dec 2026; check_gap_final.txt; post hoc, seen seeds, no fading, 20 settings and stored bounds of 10bg)
Above the bound, mean of 100 ln. 1 MHz: aligned 7.5, staggered (tuned) 7.1, ours 4 / 10 / 40 / 160 runs 8.7 / 3.4 / 2.8 / 0.9 (largest 2.7 at 160). 200 kHz: 44.7, 21.6, 26.2 / 19.8 / 15.1 / 12.4 (largest 17.4 at 160).
The earlier form (40 runs, aligned start) had 2.3 and 15.9: the new form is no better at 40 runs in a 1 MHz band (2.8), and slightly better at 200 kHz (15.1). Chicago seed 284, G 4: 7.1 at 40 runs, 1.0 at 160.
The slack at 200 kHz remains unknown: the bound removes all interference between stations.

## 10bq. Test 30: the reach margin (registered 6a0cb69, raw runs c97ac28, seeds 315-320, 22 settings; heldout30_score.txt, check_t30_served.txt): 7 of 8
ns-3, designs of 40 runs, nothing chosen there: every sensor served in 22 of 22 with q = 1.4, in 11 of 22 without margin (14 with 10 runs). The method of test 29 is therefore NOT safe outside its simulator; test 29 had shown 18 of 22.
With margin against full / aligned reference, mean (median): network -4.3 (-2.0) / -16.0 (-12.5); cluster patrol -3.5 (-2.3) / -14.2 (-10.7); C4 -1.9 (-0.9) / -13.4 (-11.4); ns-3 -7.7 (-3.0) / -18.6 (-10.7).
FAILED V7: price of the margin in our simulator +2.8 (median +0.5), bar 2.5.
CAUTION (post hoc): the ns-3 mean against the full reference has a standard error of 5.0; one setting (core 318, G 4, 200 kHz, -103.8) carries more than half of it; without it -3.1. Better than the full reference in 14 of 22 there, 12 of 22 under C4 (standard error 1.6: not resolved). The full reference itself serves every sensor on ns-3 in 19 of 22, the aligned one in 17;
on the 19 the gain is -10.0 (median -3.3), so unserved references do not inflate it.
OPEN: budgets of 80 and 160 runs with the margin, and Bayesian optimisation with the same margin, are not tested.

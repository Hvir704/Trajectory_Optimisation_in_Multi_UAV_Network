# Independent error check of the TWC draft (draft 27) — 20 Dec 2026

What was checked: `twc/paper/drafts/main_t21_draft27.tex` on branch `twc-explore` at e9c39fa (after 74cc57c), as
the brief `claude/twc/CHECK_TWC_BRIEF.md` (updated 20 Dec, draft 27) asks. All work ran in the sandbox. New files are
only under `twc/checks_twc/` on branch `twc-check`. The paper and the other repo files were not edited. No new
simulations were run. Traces were regenerated only for the delivery-layer bounds, where the brief asks for an own LP,
and they reproduce the stored test-20 ages exactly.

Build: draft 27 copied over `main.tex`, built with pdflatex three times. Result: 20 pages, 0 errors, 0 undefined
references, 0 overfull boxes. Note: `twc/paper/figs/` holds only F4. The other figures are in `twc/figs/`, which
`make_overleaf.sh` copies. A build "in twc/paper" as the brief describes fails until they are copied.

The printed numbering matches the brief's list exactly: Prop. 1–16, Cor. 1–4, Lemma 1 (`lem:cap`), Algorithms 1–2,
and the appendix lemma, which prints as Lemma 2.

## Summary of findings (most severe first)

| # | Line(s) in draft 27 | Severity | Finding |
|---|---|---|---|
| F1 | 1184 | wrong | A sentence sits inside a `% src:` comment. The PDF (p. 15) prints the broken fragment "coordinate descent in 87–95% and Algorithm 1 in 63–69%." |
| F2 | 876–884 | wrong / misleading | "a quarter of the fits at or below 0" is false: it is 39–41% on the paper layout. The elasticities "at the fitted exponents" (0.25–0.27) and "at most 0.14" use p clipped to [0.05, 1]. Without clipping, Prop. 14 gives elasticities of about 1 for those fits, and the second-order term is ≤ 0 in 61 of 394 fits. |
| F3 | 838, 1287 | wrong | "A robust split can cut the worst case of a single-channel design by at most a factor of four" does not follow from Prop. 13 unless m = L. The general factor is (1+√(L/m))². In test 19, P1 < nominal/4 in 10% of questions. |
| F4 | 1367–1379, 1387–1392 | misleading (unstated assumption) | Prop. 16 and the LP assume store-and-forward per chunk and the simulator's 2 s step channel. The model allows simultaneous receive and transmit (l. 1428), so a cut-through scheme is not covered by "any delivery scheme". Measured effect: 0.2–0.6% of J on the Prop. 16 bound and 0.3–1.1% on the LP. |
| F5 | 36 | misleading | "All results come from nineteen registered held-out tests". Several abstract numbers (literature rules 11–111%) and all of Props 15–16 / LP / MILP are post hoc on those tests' data. |
| F6 | 1293–1311 | misleading | The test-20 bar change is disclosed, but not its effect. Under the first-draft bars, test 20 would have failed 3 verdicts instead of 1, and test 21 3 instead of 0. |
| F7 | 1387–1402 | misleading | The LP and group-MILP paragraph is not labelled post hoc. "Every set S" is not true in 14 of 72 questions (the cutting-plane loop stopped at 30 rounds). "Finer slots … under half a point" has no committed output. "Most of the remaining gap is the bound's" rests on isolated groups. |
| F8 | 1388 | misleading | J − J_c = Σ v_c (D_c − t_a,c) is exact only in its window-clipped form, which the code uses. |
| F9 | 1368–1371 | misleading | "cannot reach the GS before its UAV lands nor before t_u + τ" reads as the later of the two times. The proposition (correctly) uses the earlier. |
| F10 | 933 | wrong (minor) | "(tests 11–15: ten splits)": tests 16–21 also use the ten-split grid. |
| F11 | 1305–1311 | misleading (minor) | Over n = 4 fields, the t-intervals include negative regrets (0.08 ± 0.19%). "Test 20's failure lies within the spread between fields" is weak: F10 on the measured layout is 58% in test 20 against 69/67/67% in the three new fields. |
| F12 | 113–115, 120, 912–915, 1249–1250, 1382 | misleading (minor) | Chronology ("hence the rule"); "every age" recomputed by SIM2 (only test 17's); a tautology presented as evidence; "as Corollary 3 predicts"; "no scheme can gain more than a few percent" (median only). |
| F13 | 320, 525–526, 133/139/160 | minor | Simulator-step wording; upload term in Prop. 8; three related-work sentences not supported by RELATED_WORK_NOTES.md. |

Everything else checked came out correct. That covers all 16 propositions, 4 corollaries and 2 lemmas (as stated, with
the assumptions named below) and every recomputed verdict of tests 13–21 (all 0 mismatches). It also covers the totals
(19 tests, 16124 configurations, 373 verdicts, 29 failed), protocol integrity of tests 16–21, the Prop. 16 / LP /
group / Prop. 15 numbers, and the test-21 intervals.

No error was found in the TVT maths; nothing was added to `claude/twc/TVT_REPORT_FOR_MAIN.md`.

Scripts and outputs (all in `twc/checks_twc/`; none imports a `verify_heldout*`, `heldout*_delivery`,
`heldout16_baselines` or `heldout18_fading` module):
`ck_load.py` (own loader), `ck_t13_15.py/.txt`, `ck_t16_17.py/.txt`, `ck_t18_21.py/.txt`, `ck_t5_seeds.py/.txt`,
`ck_robust19.py/.txt`, `ck_prop15_kappa.py/.txt`, `ck_lp.py/.txt` (own LP), `ck_wspt_order.py/.txt`,
`ck_protocol.py/.txt`, `ck_maths.py/.txt`.

---

## Task 1. Maths

### Status of every result

| Result | Status | Notes |
|---|---|---|
| Prop. 1 (eq:decomp) | correct | Area per inter-delivery interval D_nY_n + Y_n²/2, expanded with stationarity, gives E[X²]/2 + E[X_nD_{n+1}]. It needs in-order delivery (Y_n ≥ 0), which is stated ("in visit order"). |
| Carry law (eq:carry) | correct | Needs visits spread evenly over the working phase, equal commutes, and X, D uncorrelated (stated). |
| Fluid law (eq:fluid) | correct | Crossing at s = T/ρ; the integral gives (T/2)(1 − 1/ρ). |
| eq:rbm, eq:dk | correct | Standard transient RBM law started at 0. |
| Prop. 2 | correct | M/D/1 sojourn b/c + ab/(2c(c − a)) matches the stationary RBM mean divided by c. σ → 0 forces b → 0 because σ² = ab. |
| Prop. 3 | correct | |
| Prop. 4 (1)–(4) | correct | Cross-derivative and the sign form of (4) verified symbolically (`ck_maths.txt`, residual 0). (1) uses uniqueness of K_c (stated). "At most h/3" needs P_h/P_f = 4/3 (Table I: 400/300 W ✓). |
| Prop. 5, eq:foc | correct | C″ verified. (A3) h < 0.95 is not used by the proof (harmless). |
| Cor. 1, Cor. 2 | correct | Fluid model. |
| Prop. 6 | correct | ∂c/∂W_b = ψ/n and ψ′ verified. Topkis step direction correct: increasing differences for a minimisation give a nonincreasing minimiser. |
| Lemma 1 (eq:capcurv) | correct | Boundary terms cancel; ds*/dc = −g_c/(1 + g_s). Needs g nondecreasing in s (true: E[Q(s)] for an RBM from 0 equals E[max_{v≤s} X(v)]). |
| Prop. 7 | correct | φ′ formula correct. Needs J_c′ ≠ 0 where R′ > 0 (strictly decreasing J_c gives that except at isolated points). |
| Prop. 8 (eq:jcslope) and its bound | correct | ε verified symbolically. Minor (F13): eq:jcslope is for κ0/f without the upload term that the text says is "counted with J_c". |
| Prop. 9 (1)–(3) | correct | q formula of (2) verified symbolically; (1) and (3) re-derived. |
| Prop. 10, Prop. 11, local bound after 11, noisy-simulator 2η | correct | |
| Prop. 12 (1)–(3) | correct under F1–F3 | φ″ formula verified symbolically. Props 5–9, Corollaries 1–2 and Lemma 1 survive effective rates because their proofs use only concavity/convexity of C1 and c, the form κ0/f, and monotonicity of ψ. The delta-method form is an approximation, labelled as such. |
| Cor. 3 (eq:inr) | correct | Lattice integral gives (2πH²K/A) ln√(K/π); INR algebra and the log2(1 + INR) bound correct. |
| Prop. 13 (1)–(2) | correct; sentence after it wrong (F3) | Bounds mΔ²/8 and LΔ²/8 correct (needs interior optima and C² regrets). The factor-four sentence needs m = L. |
| Prop. 14 (eq:fleetel) | correct | All four derivative identities re-derived. The elasticity matches the implicit derivative of a brute-force root of the first-order condition to 2e−9 (200 random models). The text after it: F2. |
| Cor. 4 (eq:blind) | correct to second order | Exact/predicted at D = 0.02 is 1.02–1.21 in random models. It is larger than the paper's "within 2%" only near cancellation h(1 − p) ≈ p·b′h, where the loss is tiny. Order of the coefficient re-derived: (h/f)² for p bounded away from 0, h/f as p → 0 ✓. |
| Prop. 15 (eq:RF) | correct | It is a minimisation of J; H is the Hessian of J in (β, ln K); g = ∂_θ∇J. Signs do not matter because g enters quadratically. R1 = D²gᵀH⁻¹g/2, the Schur form of R_F, R1 − R_F = D²g_β²/(2H_ββ) and R_F + R_S = R1 when H_βL = 0 all match brute-force quadratic minimisation to 1e−13 over 2000 random H. The converse of "if" is false: with H_βL = 0.5, R_F + R_S = R1 for two g directions. The paper states only "if", which is correct. |
| Prop. 16 | correct with two unstated assumptions (F4) | Monotonicity holds for the age metric actually used (`delivery.age_J`: g(t) = max of delivered t_gen, weighted, window [T_b, T], burn-in). The integrand t − g(t) is pointwise nonincreasing in every delivery time, so the weighted windowed mean is too. "Alone with the whole band" bounds the rate under FDMA/TDMA, SIC and any power up to the maximum: any rate tuple lies in the MAC region, so r_k ≤ W_b log2(1 + SNR_k). Unstated: store-and-forward per chunk; backhaul confined to W_b; channel = simulator's 2 s step model. |
| Appendix lemma (Lemma 2) | correct | Q(s) = max_u {μ(s − u) + σ(B(s) − B(u))} is pathwise a maximum of affine nondecreasing functions of μ. The product of two positive, nonincreasing, convex functions is convex. |

### New material (drafts 22–27), in detail

**Text after Prop. 14 (draft 22), lines 872–889 — F2.**
- The territory-tour exponents 0.84–1.00 come from `check_kappa_power.txt` (not re-run).
- The fitted p is reproduced exactly by an own fit with an own f (h, a, b′h from the paper's definitions; `ck_prop15_kappa.txt`): 974 fits; medians 0.074 / 0.099 on the paper layout and 0.542 / 0.546 on Chicago.
- The share of fits with p ≤ 0 is **41% (cluster patrol) and 39% (C4)** on the paper layout, not "a quarter". The first quartiles are −0.15 and −0.20.
- `check_kappa_power.py` evaluates the elasticity at `pe = min(max(pfit, 0.05), 1.0)`. Without clipping, at the fitted p on the paper layout:
  - median elasticity 0.19 / 0.20, but 0.86 / 0.96 among the p ≤ 0 fits;
  - 90th percentile 1.02 / 1.15, maximum 8.9 / 15.5;
  - the second-order term 2h + p(1 + p)f is ≤ 0 in 28 and 33 of the 197 fits each, so the power-law model has no interior minimum there.
- So "at the fitted exponents its median is 0.25–0.27", "predicts a change of ln K_c of at most 0.14, less than one step" and "Prop. 14 thus says that the mean access rate cannot move the fleet by a whole UAV" hold only for the Chicago fits and the paper-layout fits with p > 0.
- The empirical conclusion still stands: the fleet moves in only 3–9% of cases on the paper layout. But Prop. 14 does not deliver it there.
- Fix:
  - report 39–41%;
  - say that Prop. 14 applies (0 < p ≤ 1) to 59–61% of the paper-layout fits and all Chicago fits;
  - give the elasticity statistics on those fits only, or state the clipping;
  - restrict the "whole UAV" sentence to where p > 0.
- The corrected order of the Cor. 4 coefficient ((h/f)² vs h/f) is right.

**Prop. 15 (draft 23).** See the table. Data: see Task 2.

**Prop. 16 (draft 24) — F4, F9.**
(a) Store-and-forward is not stated.
- The bound releases a chunk at its upload end t_u. The paper's own model lets a UAV "receive and transmit at once on disjoint sub-bands" (l. 1428–1429), so a scheme that forwards bits during the upload (cut-through) is allowed by the model and can deliver a chunk before t_u + τ.
- `ck_lp.py` computes the cut-through version: bits arrive uniformly over [t_a, t_u]; completion ≥ t_u; single-user fluid server. On 3 test-20 questions it lowers J_LB by 0.2–0.6% of J. Equal share above the bound: +0.2060 → +0.2112, +0.0656 → +0.0675, +0.1623 → +0.1693.
- Small, but "any delivery scheme" is then not literally true.

(b) The bound is computed in the simulator's 2 s channel (SNR held at each step start; `lower_bound_deliveries`). That is the right comparison for simulator 1's ages, but it is not a bound for the continuous channel the paper's integral writes.

(c) The access share is not available to the backhaul (implicit).

Fix: add to the proposition "for schemes that forward a chunk only after its upload has ended, within the backhaul
share W_b, in the simulator's 2 s channel", or replace the release time by the cut-through time (code in `ck_lp.py`).

F9: line 1368 says the chunk "cannot reach the GS before its UAV lands nor before t_u + τ". As written that is the
later of the two. The bound (correctly) uses the earlier. Write "before the earlier of …".

**LP converse (drafts 25–27), lines 1387–1402; code `check_delivery_converse2.lp_bound`, `check_delivery_converse3.lp_poly`.**

(a) Exact linearity of the in-order penalty.
- Proved: for in-order delivery, (τ_A(t) − τ_D(t)) = Σ_n X_n 1[visit n+1 made, not yet delivered], so the integral of A^d − A is Σ X_n D_{n+1}.
- In the scoring window it is Σ v_c |[t_a,c, D_c] ∩ [T_b, T]| (code), not Σ v_c (D_c − t_a,c) as printed (F8).
- Own computation: linear / exact = 1.00000 on 3 questions.
- v_c = w_j (t_a,c − t_a,c⁻)/(T − T_b) ✓, with g = 0 before the first visit as in `age_J`.

(b) Every constraint is a relaxation of any in-order store-and-forward scheme in the 2 s channel:
- Slot capacities (singletons, full set, cut subsets) integrated over 30 s slots, with SNR 0 when not airborne ✓.
- Release at t_u, with the whole first slot's capacity available (relaxation) ✓.
- Landing bits at t_l ✓.
- Mean bit time ≤ completion, with bits timed at slot start (relaxation) ✓.
- z ≥ Prop. 16 time ✓.
- Times capped at T, both in the mean-time row and in the Prop. 16 bound, so the penalty saturates at T as in the true clipped penalty ✓.
- Chunks with t_a < T_b dropped (drops nonnegative terms and frees capacity) ✓.
- Landing-slot fix of 10ak present in both LP codes and in the MILP: `xs = range(s0, s1i+1) if tl > s1i*SL` ✓.
- Chunks uploaded and landing in the same slot get that slot ✓.
- The step just after a mid-step launch counts zero capacity, but no chunk can exist then ✓.
- The step containing a landing counts a full step (relaxation) ✓.
- No other restriction found, apart from store-and-forward (F4).

Own LP (`ck_lp.py`):
- Written from the paper's description with every subset enumerated (no cutting planes); HiGHS via scipy.
- It reproduces the stored polymatroid values on all 3 questions to 5 digits (penalty/J_c 0.36809, 0.36150, 0.28684).
- 10 s slots raise the bound by 0.10–0.59% of J_c.
- No achievable schedule falls below any own bound.
- In the rows file, the best achievable is above the polymatroid bound in all 72 questions (minimum +0.11%), and pen_poly ≥ pen_init in all 72.

(c) "in-order": the text says the LP "bounds every in-order scheme" ✓. Prop. 16 covers any scheme (with F4); the LP
only in-order ones. The WSPT-SIC scheduler delivered every sensor's samples in order on the 4 questions checked
(`ck_wspt_order.txt`), so the achievable/bound comparison is like for like there.

(d) Cutting planes: a value with a subset of the rows is a valid lower bound ✓. The loop stopped at 30 rounds in
**14 of 72** (8 at 1e4, 4 at 1e10, 2 at 1e7; rows CSV). The paper says "for every set S" without this.
`check_delivery_converse3.py`'s docstring says "The final LP value is the exact optimum of the LP with all subset
constraints", which is false when the loop stops. Fix both (F7).

**Group MILP (`check_delivery_exact.py`, 10aj).**
- Σ_g min_g ≤ whole minimum is valid: a scheme restricted to a group is feasible for that group alone with full capacity, and the penalty is additive over chunks.
- Completion rows z ≥ end_s(1 − u_s) with end_s = min((s+1)·SL, t_l, T) ✓.
- The landing row z ≥ min(t_l, T)(1 − u_last) ✓ (forces z ≥ t_l when not completed by backhaul).
- u monotone; cumulative bits ≥ b·u ✓.
- The reported bound is `res.mip_dual_bound`, falling back to the incumbent only when status 0 (optimal) ✓.
- 0 of 336 groups have an achievable schedule below either bound.
- The paper's extrapolation to whole questions is F7.

---

## Task 2. Numbers

All recomputed with own scripts from the runs CSVs (`ck_load.py` loader). "✓" = matches the paper and the src file.

**Totals (abstract):**
- 19 tests (3–21) ✓.
- 16124 configurations ✓: choices rows 960 + 1440 (t16), 96 + 96 (t17), 96 + 96 (t18), 32 + 96 (t19), 32 + 96 (t20), 96 + 288 (t21), plus 12700 for tests 3–15.
- 373 verdicts ✓ (141 + 24 + 16 + 52 + 80 + 28 + 32).
- 29 failed ✓ (10 + 1 + 4 + 9 + 4 + 1 + 0). Every failed verdict reproduced.

**Tests 13–15 (`ck_t13_15.txt`).** Optimum and K0 mismatches 0.
- Test 13: W1 FAIL for C4 (3.04%), the rest PASS, all values as scored.
- Test 14: U1–U6 PASS (0.54/0.27%, +1.54/+0.94, +1.36/+0.51, 8.7 < 20.7 / 4.5 < 16.0, half duplex 0.70/0.40%, TVT 12.9/12.5%).
- Test 15: V1–V6 PASS (0.58/0.36%, +1.86/+0.89, urban +1.86/+0.86, +2.01/+0.97, 10.1 < 21.7 / 8.5 < 8.9, 19.8/17.3%).
- Paper l. 1149–1155 ✓.

**Test 16 (`ck_t16_17.txt`).**
- 0 mismatches against the choices CSV (optimum, regrets of Alg. 1 / screen-10 / coordinate descent, own coordinate descent and runs, own TVT).
- Algorithm 2 re-implemented from the paper's text: the same point and the same runs in 71 of 71 sampled questions.
- S1–S6: part a C4 PASS PASS **FAIL** PASS PASS PASS; the other three PASS ×6.
- Screen-10 0.109/0.051/0.126/0.013%; coordinate descent 0.149/0.189/0.293/0.103% with 29.2–33.7 runs; BO-20 0.97–1.92%; Alg. 1 0.33–0.71%; worst case 7.9 vs 7.3%; elsewhere 2.6–4.6 vs 12.2–16.1% ✓.
- Exact optimum: screen-10 90.1–98.5%, coordinate descent 87.4–94.9%, Alg. 1 62.6–68.8%; anchored 1.2–2.7% ✓. These are the numbers in the lost sentence of F1.

**Test 17.**
- A1 PASS/PASS. A2 **FAIL** (a: max 1.348%, median 0.043%) / PASS (b: 0.145%, 0.013%).
- S1–S6 patterns identical under both simulators (V1 PASS ×4). V2 FAIL ×3 (a C4, a cluster patrol, b C4). V3 PASS ×4.
- Abstract "0.00–0.15% with 19–23 runs; coordinate descent 0.03–0.29% with 26–34; BO-20 0.2–1.9%" ✓ (coordinate descent minimum 0.0349%).
- "six of eight", "0.03 vs 0.10", "0.08 vs 0.15", "0.18 vs 0.29", "Alg. 1 0.07–0.30% under both" ✓.

**Test 18 (`ck_t18_21.txt`).**
- 0 choice mismatches.
- G1–G3 as scored (G2 FI C4 part a **FAIL**: 0.136 vs 0.063%); G4 **FAIL ×8** (own nominal-optimum regrets 0.78–5.55%, max 29.6%); G5a/G5b PASS ×4.
- G6: R_sim = J − J_c re-checked on 500 sampled rows; PASS ×4 (0.094 ≤ 0.103, 0.102 ≤ 0.102, 0.086 ≤ 0.136, 0.088 ≤ 0.140).
- P6 PASS ×4 (12 series each, 100%).
- Paper l. 1225–1281 ✓ (0.00–0.14%, BO 0.16–1.18%, coordinate descent 0.00–0.73%, DRL-0 1.3–9.2%, DRL-20 0.00–0.32%, Alg. 1 0.12–0.34%).

**Test 19.**
- 0 choice mismatches.
- H1–H5 as scored. Failures: H4 cluster patrol part a (0.47%); H1 and H2 F3 C4 part b (0.36% vs 0.00%); H2 F6 cluster patrol part b (0.193 vs 0.188%).
- Nominal design 0.44–13.64% ✓; screen-10 ≤ 0.358% ✓; H5 96–100% ✓.
- "0.47–4.3% at 3 dB, 0.45–5.7% at 6 dB, 1.8–11.5% at 10 dB" ✓.
- Post hoc robust numbers (`ck_robust19.txt`) ✓: minimax 5.81% mean, 5.25% median, max 18.8%; nominal 11.52%; fleet fixed 1.30%/0.00%; split fixed 9.70%.

**Test 20.**
- T1–T5 recomputed, with Algorithm 2's nominal fleet re-derived from the paper (= nominal-optimal fleet in 100%).
- T1 0.26/0.00/0.20/0.20%; T2 5.24/1.82/6.42/3.70%; T3 94/100/92/94%; T4 0.52 < 6.99, 0.00 < 4.17, 1.18 < 7.57, 0.58 < 8.44.
- T5 all PASS except F10 part b **FAIL** (69/120). 27/28 ✓.

**Test 21.**
- Pooled T1 0.02/0.16/0.45/0.24%, S1 PASS ×4, T5 PASS ×12; 32/32 ✓.
- Four-field means and t-intervals reproduced exactly: 0.08 ± 0.19, 0.12 ± 0.29, 0.39 ± 0.59, 0.23 ± 0.08; price 5.93 ± 1.23, 1.61 ± 0.69, 8.43 ± 2.61, 2.98 ± 0.89.
- Conclusion "0.00–0.45%", "1.5–8.9%" ✓.

**Prop. 16 paragraph.**
- Own Prop. 16 times (`ck_lp.py`) reproduce the rows file: 0.2060 vs 0.205956, 0.0656 vs 0.065636, 0.1623 vs 0.162255.
- From the rows file: medians 1.18/12.24/14.05/2.72/0.53% by g_b, max 23.7% ✓; SIC min −2.26%, medians −0.01 to −0.11% ✓; newest-first +0.27 to +2.48% ✓.
- Re-simulated traces reproduce the stored ages (max |ratio − 1| = 0, and own re-run 3/3 equal) ✓.
- LB < J_c, or LB above any achievable: 0 cases.

**LP paragraph (draft 27).**
- From `check_delivery_converse3_rows.csv`, recomputed: 6.89/9.00% (max 13.54%); 0.96/0.41% at 1e4/1e10; WSPT-SIC −1.68/−3.05% (best −5.45%); LP-order −1.74/−2.25%; best achievable above the bound 4.90/5.87% (max 7.36%) ✓.
- Group result from `check_delivery_exact.txt`: 1.104/1.213 and 1.046/1.144 ✓.
- Own LP: see Task 1.

**Prop. 15 data (`ck_prop15_kappa.txt`).**
- The GS-optimal fleet differs from nominal in 3.3/2.5/8.5/10.3% of (question, channel) pairs ("2–10%") ✓.
- (R_F + R_S)/R1 medians 1.30/0.51/0.81/1.16 ✓.

**Kappa numbers.** Medians ✓; "a quarter at or below 0" ✗ (F2).

**Other spot checks** ✓:
- carry 1.006 and 0.503;
- P6 shuffled 58–79%, q/A 0.035–0.047;
- test 18 P9/P6 counts;
- 10906 and 32718 simulations;
- "92–100%";
- "60–96%";
- "within 0.29% in every channel".

Every `% src` file named in draft 27 exists, with a/b shorthands expanded. One number has no committed source:
"Finer slots and stronger cuts … under half a point" (l. 1398). DELIVERY_THEORY 10ah says "output not saved" (F7).

---

## Task 3. Protocol integrity (`ck_protocol.txt`)

- **Order and ancestry.** The registration commit is an ancestor of every commit that adds a runs CSV, for tests 16 (a994adb), 17 (6158360), 18 (d9b4f21), 19 (eebd558), 20 (626fe6e) and 21 (b3d7cfe). Runs follow registration by 78–1591 min.
- **Manifests.** Every listed file (17–22 per test) matches its SHA-256:
  - at the registration commit;
  - at the commits that added the score files (so scorer code at results = registered code);
  - at HEAD.
- **Seeds.** 236–259 appear in no `seed`/`seeds` column of any CSV blob on any ref outside each test's own descendants. They are also absent from `results_v2.zip` (release paper-v3, downloaded through the API).
- **Test 18.** DRL weights and code are byte-identical at d9b4f21, at both results commits and at HEAD (`94f5513e…`, `75d8ee7e…`). `drl_design.py` trains on 16a/16b and selects on 17a/17b (sim 1) only.
- **Test 19.**
  - `channel_params_tests.py`: ALL PASS. Its D1–D7 check that the default Channel() reproduces channel_fade/delay_fade (test 18's F world), including identical shadow paths and deliveries.
  - The dev probe `dev_t19_runs.csv` uses seed 1 only. It is committed in eebd558, and the protocol records the H3/H4 changes made after it ✓.
- **Test 20.** The bars were set after replaying test 19's runs. `dev_t20_replay19{a,b}_score.txt` are in 626fe6e, and the protocol records the first-draft bars ✓ (see F6 for their effect).
- **Tests 20–21 completeness.**
  - Every runs file has 3724 (a) or 7182 (b) collection jobs, 0 duplicates, all seven worlds per job, and 4–8 or 8–16 relay rows per job. Relay duplicates: 0.
  - Summed per-job seconds / 2 cores is consistent with the commit times: 138 of 144 min for test 20; 467 of 486 min for test 21, run back to back.
  - No job is missing or duplicated after `repair_runs.py`.

No integrity problem found.

---

## Task 4. Claims against evidence

- **F5 (l. 36, abstract).** "All results come from nineteen registered held-out tests". The data do. But the literature-rule costs (11–111%) are rows 4–7 of Table tab:rules, "computed afterwards". Props 15–16, the LP and the group MILP are also post hoc on test 19–21 data.
  - Fix: "All data come from …; the comparisons with literature rules and the delivery-layer bounds are post hoc on those data."
- **Post hoc labels.** Prop. 15 data (l. 912 "post hoc") ✓; Prop. 16 data (l. 1380) ✓; kappa numbers (l. 875) ✓; tab:rules caption ✓.
  - The LP and group-MILP paragraph (l. 1387–1402) is not labelled (F7). Fix: "(post hoc, test-20 traces)".
- **F6 (test 20 bars).** The text discloses the change. It does not say that, on the new data, the first-draft bars would have failed:
  - test 20: T2 cluster patrol part a (1.82% < 2.0%) and T5 U6 part b (60% < 70%), in addition to T5 F10;
  - test 21: T2 cluster patrol part a (1.49%), T5 F10 part b (68%) and T5 U6 part b (62%) (`ck_t5_seeds.txt`, `ck_t18_21.txt`). Under the old bars test 21 would not be 32/32.
  - T1 passes under either bar.
  - Fix: one sentence. The two-stage conclusion rests on T1, T3 and T4, which are robust.
- **F11 (l. 1305–1311, n = 4).**
  - The 95% t-intervals over four fields include negative regrets (0.08 ± 0.19%). Report the four values (0.26/0.06/0.00/0.00 etc.) or min–max.
  - "Test 20's failure lies within the spread between fields": F10 on the measured layout is 58% (test 20) against 69/67/67% for the three new fields. Test 20's field is ~9 points below the other three. State the values instead.
- **Prop. 16 "any delivery scheme" against the LP's in-order assumption.** Prop. 16 itself needs no in-order assumption (monotonicity of age_J), but it does need store-and-forward (F4). The LP is correctly stated as covering in-order schemes only.
- **F12.**
  - l. 113–115: "a second-order decomposition …; hence the rule, registered and tested". Prop. 15 (draft 23, 20 Dec) postdates the registration of tests 20 and 21 (19 Dec). Fix: "which explains the rule registered and tested".
  - l. 120: "a registered recomputation of every age by a second implementation". Only test 17's ages were recomputed (l. 924 says so). Both implementations are by the same authors. Fix: "of every age of test 17 by a second implementation written by the authors from the model text".
  - l. 913–915: "in the others the nominal design's cost is recovered entirely by re-choosing the split" is true by definition (R_F = 0 whenever the channel's optimal fleet equals K_N). It is not evidence for Prop. 15. Say "by definition".
  - l. 1249–1250: "as Corollary 3 predicts". Cor. 3 bounds the INR's growth; it makes no prediction about the fleet. Use "consistent with".
  - l. 1382: "no scheme can gain more than a few percent" holds for the medians. The max is 4.6% at 1e4/1e10 and 13.8% at 1e8. Add "in the median (at most 4.6% at 10⁴ and 10¹⁰ Hz)".
- **Generality (l. 35).** "the fleet size, unlike the split, can be chosen before the channel is known" was tested on the paper layout (M = 100) and on Chicago at its smallest inventory, with seven channel sets. Add "in the tested layouts and channels".
- **"no fitted constant".** The phrase is not in draft 27 (it appears only in a `delay_rbm.py` docstring). "No parameter fitted" (l. 1051) refers to the literature rules ✓.
- **Two-stage on soft bars / n = 4.** See F6 and F11.
- **"Held-out".** Algorithm 1 is labelled "developed on tests 9–13, scored in 14–15" ✓. The anchored variant is labelled ✓. No case was found of a method called held-out on data it was developed on.
- **Related work (F13)** against RELATED_WORK_NOTES.md:
  - l. 133: yates2021 is a survey (JSAC 2021). It is cited among "multi-UAV work … measures age at the UAV".
  - l. 139–140: the description of xu2022 (closed tours with a per-tour time bound, forwarding taken as immediate) is not in the notes.
  - l. 160: alavicheh2024 "closed-form split". The notes record a sum-rate / energy-efficiency allocation, with no closed form.
  - Verify these three against the papers.
  - The other sentences match the notes: gao2026, bafarassat2026, gao2023 (full text), choi2026, long2024, lang2025, fu2024, lin2025, neetu2024, rahimi2024, zheng2025, zhang2021robust (abstract), yuan2026.

---

## Task 5. Model and code

- **Simulator 1 (`delivery.relay`).** Equal shares (W_b/n) log2(1 + n·SNR) among airborne UAVs with queued data ✓; FIFO ✓; flush at landing ✓. Three step artefacts:
  - a chunk enters the queue at the first 2 s grid point ≥ t_u;
  - n and the SNR are held over the step;
  - a UAV whose landing falls inside a step transmits for the whole step.
  - Deliveries are timed inside the step. "The 2 s backhaul step rounds each transmission up to a step" (l. 320) is therefore imprecise. Suggest "delays each chunk's entry to the next 2 s step and holds the transmitter count over the step".
- **SIM2.** The spec and code match l. 1201–1204 (event-driven, adaptive quadrature, landing replacement). `unit_tests.py` T1–T6 ALL PASS and test what the paper says: single and shared links, the fluid limit, a moving UAV, carry/collect ages, urban loss. The shared-link case covers n = 2 with simultaneous arrivals only; there is no test with n changing mid-transmission (minor).
- **Delay model.**
  - `delay_rbm.py`/`delay_rbm3.py` match eq:rbm, eq:dk, σ² = ab, b = min{2λJ_c/W, B}, 48 points in s and the integration limits of Appendix B (12σ√s; min{12σ√s, 20σ²/|μ|}).
  - n_k is a per-territory fixed point ✓.
- **Fading channel.** `channel_fade_tests.py` ALL PASS. It tests what Sec. II describes:
  - ergodic Rician rate;
  - harmonic mean over shadowing (C5);
  - K-factor 5 → 15 dB with elevation (C6);
  - AR(1) shadowing with 50 m decorrelation (C8);
  - line-of-sight coupling H²/(H² + D²) (C9);
  - relay_fade equal to delivery.relay without fading (C10).
- **relay_wspt (drafts 24–27)** is feasible under the paper's channel model:
  - SIC rates W_b log2(1 + SNR_k/(1 + Σ_{decoded later} SNR)) lie in the MAC polymatroid (max violation 1.8e−15 over 2000 random draws) and sum to the active set's sum capacity;
  - all UAVs use full power over W_b, the same power constraint as the equal-share relay;
  - rates are held per 2 s step and not raised when a queue empties mid-step, which is conservative;
  - chunks enter the queue at the next grid point, as in simulator 1;
  - it delivered in order per sensor on the 4 questions checked.
  - Its numbers are achievable in the simulator's channel.

---

## Proposed fixes, in order

1. l. 1184: move the `% src: runtime_table.txt …` comment to its own line (F1).
2. l. 876–884: correct the p ≤ 0 share (39–41%), state where Prop. 14 applies and drop the clipping or state it; restrict the "whole UAV" sentence (F2).
3. l. 838 and 1287: replace "at most a factor of four" by "(1 + √(L/m))², four for equal curvature"; say the test-19 ratio holds on average (F3).
4. Prop. 16 (l. 1367–1379): add the store-and-forward, backhaul-share and 2 s-channel assumptions, and fix "nor before" (F4, F9).
5. l. 1387–1402: label post hoc; give the clipped penalty; say the loop stopped in 14 of 72; commit the slot/cut output or cite `ck_lp.txt`; qualify the group extrapolation (F7, F8). Also correct the `check_delivery_converse3.py` docstring.
6. Abstract l. 36: "All data come from …" (F5).
7. l. 1305–1311: give per-field values; report the first-draft-bar outcome (F6, F11).
8. l. 933: "tests 11–21" (F10).
9. The minor wording items F12–F13.

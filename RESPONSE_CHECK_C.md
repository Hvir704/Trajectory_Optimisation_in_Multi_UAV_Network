# Response to Check C (propositions, proofs, derived formulas)

20 Nov 2026. Every finding was checked before anything was changed. Applied to v1, v2 and v3 (`Writeup-v1/2/3.tex`), to the
17-page base (`Writeup_v1.tex`) and to the long report (repo `paper_v22/main.tex`); the supplement needed no change.
No result changes.

| ID | verdict | how checked | action |
|---|---|---|---|
| E1 | **confirmed** | By construction: when K_c ≤ K_reach(S_{j-1}), C_j is the smallest integer of I_j, which can lie in the gray band of the nearest stranded sensor and so be inadmissible; the admissible minimiser on I_j is then a different integer. The rule's code brute-forces admissible integers, so no prediction is affected; only the sentence is wrong | Result 2: "it is the best candidate of Theorem 1 once each I_j is restricted to its admissible part, again an interval" |
| E2 | **confirmed** | `report_v22/mass_static.txt`: medians +0.5% / +1.9%, ranges −0.8 to +2.9% / −2.8 to +9.7%; the long report says "medians" | "a median 0.5–1.9% (range −2.8 to +9.7%)" |
| R1 | **confirmed** | Reran the checker's copy of the v3.4 loop (it reproduces all 320 registered predictions; logic read against the paper's Remark): 4,019 evaluations, 1,947 off the fixed point by >1e-6, 1,518 by >1%, 1,362 with \|g'(d*)\| ≥ 1, cap never binding at the fixed point | Remark 4 reworded (repelling fixed point, 1,518 of 4,019); Algorithm 1 now says the hop is the fixed point found by bisection, and that the registered tests used 20 iterations. Registered results kept as run |
| W1 | accepted | long report l.171 has K_air | "bounds the airborne fleet ... K_air ≥ U/E_batt" |
| W2 | accepted | Prop. 1(iii) is conditional | "Under the staggering condition of (iii), ..." |
| W3 | accepted | with the UAV as monitor the newest sample collected was generated at t_last | one sentence after Prop. 2 |
| W4 | **confirmed** | `exante_rc.order_stat_rc`: real n, linear blend for 1 ≤ n < 2 | stated after (21) |
| W5 | **confirmed, and proved** | Φ = −(a/b)K + q − C/(bK+U) with C = U²(a+b)/b² > 0, so Φ''' = 6Cb³/(bK+U)⁴ > 0 for b > 0 (Φ a parabola when b = 0): Φ' is convex, so Φ(K_c+t) ≥ Φ(K_c−t); with K_commute ≥ K₀ − 1/2 this gives Φ(K) ≤ Φ(K₀) for integers K < K₀ | sentence rewritten with this argument (also removes v3's pointer to a section without it) |
| W6 | **confirmed** | same rerun: candidate sets change in 1 (fixed point), 4 (19 its), 5 (21 its); check result changes in one field at 21 | sentence corrected |
| W7 | accepted | C_0 uses the integer argmax of Φ, ℓ uses round K_commute | "coinciding with the point predictor in every instance here" |
| W8 | accepted | long report l.156 | mass model stated in one parenthesis |
| N1 | **not applied** | the equality case K = K_flight has measure zero, and the registered code uses the same strict/non-strict convention as the text; changing the text alone would make it disagree with the code | none |
| N2 | accepted | counterexample checked by hand | "coincide when" |
| N3 | accepted | `strand_final.py` stops where Φ(K+1) ≤ 0, as the condensed versions say; the long report's "Φ(K) > 0" is the one that differs | hypothesis Φ(K+1) > 0 added to Prop. 5; long report to be aligned |
| N4 | accepted | — | Lemma 2 proof defines Δ_s, Δ_a (v2, v3; v1's proof is in the supplement, already complete) |
| N5 | accepted | — | hypothesis U/t_c > (P_h−P_f)H added to Corollary 1 |
| N6, N7, N9 | not applied | checker marks them acceptable/optional | none |
| N8 | not applied | xr in both directions would make the two files depend on each other's .aux; the hard-coded labels are correct | none |
| N10 | accepted | — | [K_c, ⌊K_reach⌋] |
| out of scope: base planner text uses an event-belief weight while v1–v3 say event-blind | noted | base keeps the old planner section; v1–v3 replaced it | none (base is not a submission candidate) |

**Space.** The fixes add about 170 words. To keep the page counts, with the same facts: the criterion's five error
sources run in as (i)–(v); the scope list is one run-in paragraph; Remark 2 is shorter; a sentence duplicating the
related-work point on sink-side age is removed; the discussion's environment list now points to the scope list; the
discussion's 49% / 6% figures now point to Remark 4, which states them; v2's eta Monte Carlo detail is shorter; Figs.
planners and five are at 0.75 of the text width (was 0.8).

**Result.** v1 15 pp (+ supplement, unchanged, 2 pp), v2 16 pp, v3 15 pp; 0 errors, 0 undefined references; last-page
slack about 11, 7 and 9 lines.

**Long report** (`paper_v22/main.tex`): E1, R1, W6, R1 (algorithm), N2, N3, W5, W2, W3, W4, N5, W7 applied with
its own wording; E2, W1, W8 and N10 were already right there. R1's list of affected cells was also corrected: by the
same check at the 1% threshold the misses are in the core cells at 3 MJ (305-406 per cell) and at M = 50, 1.5 MJ
(141), clustered M = 100, 6 MJ (283), and 30 clustered M = 50 evaluations; the earlier list named core M = 100,
1.5 MJ, which has none above 1%. N3 there was the long report's "Phi(K) > 0", which disagreed with the code
(`strand_final.py` stops where Phi(K+1) <= 0). 35 pp, 0 errors, 0 undefined references (preview built with ieeetr).

**Base** (`Writeup_v1.tex`, 17 pp): same edits as v1-v3 except the run-in error list; 17 pp, 0 errors, 0 undefined.

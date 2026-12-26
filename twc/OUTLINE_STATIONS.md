# Outline for the TWC paper: several ground stations sharing one band and one energy inventory

Version 3, 26 Dec 2026. **Approved by Harshvir on 25 Dec, 19:13, with the four recommendations of section 2.** Draft 34 stays as it is. New text goes to twc/paper/stations/.
Gains are 100 x the log ratio of age, so -10 means about 10% lower age. "Reference" = the better of two tuned conventional designs in which every station uses the whole band with one common split.

## 0. What changed on 26 Dec (read this first; it replaces the numbers of sections 1, 3, 6 and 6a where they differ)
- **The earlier headline (-12.6) is withdrawn as the main claim.** Most of it was a pattern that our references had lacked: *staggered* maps, where each station sends its backhaul on slices on which the others upload. The principle is known from cellular networks (reverse time-division duplexing with in-band backhaul, 2015-2016): cited, not claimed.
- **References now include the tuned staggered split** (about 620 runs per setting). Method: starts from staggered maps, follows the prices to run 40, then a statistical model per station (method29.py).
- **Test 29** (registered; 36 new settings; 22 of 23 verdicts; recompute agrees). Against the best aligned design, mean (median): tuned staggered -9.8 (-3.7); ours -11.7 / -14.2 / -17.7 with 10 / 40 / 160 runs. Against the full reference: -2.0 / -4.4 / -7.9. Bayesian optimisation from the same start: +6.7 / +0.2 / -6.1.
- **Failed verdict of test 29:** designs carried over to a simulator built on ns-3 were 3.6 worse on average than the reference (median 3.0 better), because in 4 of 22 settings a far sensor was out of reach. Repair: a reach factor of 1.4.
- **Test 30** of that repair: registered, 22 new settings, 7 of 8 verdicts. On ns-3 every sensor is served in 22 of 22 settings with the margin, in 11 without it. Against the full reference: ns-3 -7.7 (median -3.0, one setting carries more than half of the mean), own simulator -4.3 (-2.0), cluster patrol -3.5, C4 -1.9 (not resolved). Failed: the price of the margin is 2.8 (bar 2.5).
- **Open after test 30:** the run-number curve and Bayesian optimisation with the same margin
- **Distance to the bound with 160 runs** (20 settings, no fading, post hoc): 0.9 at 1 MHz, 12.4 at 200 kHz (tuned staggered 7.1 and 21.6).
- **Where the gain beyond staggering comes from:** at 1 MHz from energy shares and fleets; at 200 kHz only from map, energy and fleets together.
- **New title:** Age of Information in Multi-Station UAV Data Collection: Staggered Band Reuse and Design From a Few Runs (waits for approval).
- **Text:** complete draft v2, 8 pages of 13, in twc/paper/stations/stations_v2.tex.

## 1. The paper in five sentences
Several ground stations collect sensor data with UAV fleets. They reuse one band and draw on one energy inventory. We choose, for every station and band slice, whether it serves uploads, backhaul or nothing, together with the energy shares and the fleets, so that the age of the data at the stations is lowest. A single run already records how each UAV spends its time and what its queue does; we turn that record into prices for energy, upload rate, backhaul rate and any change of the band map. A planner that uses these prices needs about 10 to 40 runs where Bayesian optimisation needs 160, and its designs keep their gain in an independent simulator.

**Working title:** Age of Information in Multi-Station UAV Data Collection: Pricing Band Reuse and Energy From a Single Run

## 2. Decisions for you
1. **What happens to the single-station work (draft 34)?** Recommended: this paper keeps only what it needs from it (the split of age into collection and delivery, and the delay idea). The rest stays unused for now and could later become a separate paper. The alternative, moving all of it to a supplement, would ask reviewers to read about 20 pages on another problem.
2. **Narrow band as the stated scope?** Recommended: yes. The gain is large at 200 kHz and small at 1 MHz, so the abstract should say "narrow band" instead of leaving a reviewer to find it.
3. **C4 or cluster patrol as the main planner?** Recommended: cluster patrol for the method, C4 in the event simulator as the stronger result. Making C4 the main planner needs the method to run directly on the event simulator, which has not been done.
4. **Venue:** TWC, 13 pages for a new submission (our note of 27 Nov; to be checked again before submission).

## 3. Contributions as the introduction would state them
1. **Problem.** Band map with reuse, energy shares and fleets chosen together for age at several stations. *Safe wording: "to the best of our knowledge"; our searches read abstracts, and the closest papers in full.*
2. **Prices from one run.** Closed forms for energy and upload rate from the shares of time spent touring, hovering and commuting; a backhaul price from the queue record; the value of any band-map change, with interference, from the same record.
3. **Design method.** Runs of all designs are kept, and each station uses the run closest to its own situation.
4. **Evidence.** Registered tests, a strong competitor, an ablation, and a second simulator with different flight and interference code.

**Not claimed:** several bases with age at the base, or dividing UAVs over bases (Deng 2025); band reuse with interference by itself (Geng 2024 and others); the queue price as a technique (perturbation analysis); the use of per-station outputs by itself (grey-box Bayesian optimisation).

## 4. Sections and page budget (13 pages)

| Section | Pages | Content | Source |
|---|---|---|---|
| I. Introduction | 1.25 | Why stations compete for band and energy; contributions; scope | New |
| II. Related work | 1.0 | Age in UAV collection; several bases (Roy, Deng, SLIM+); access/backhaul (Geng, Hu, Huang); simulation-based design | Draft 34 shortened, plus new papers |
| III. System model | 1.5 | Stations, slices, interference, energy inventory, age at the station, the design problem and its size | Draft 34 for sensors, flight, age; rest new |
| IV. What one run reveals | 2.5 | Age split; energy and upload prices; queue price; value of a band-map change; where the prices fail | New; age split from draft 34 |
| V. Design method | 1.25 | Algorithm; which run each station uses; reach rule; cost per run | New |
| VI. Test protocol | 0.75 | Settings, references, competitors, what was fixed before the runs | Draft 34 shortened |
| VII. Results | 3.25 | Section 6 below | New |
| VIII. Limits and conclusion | 0.75 | Section 8 below | New |
| References | 0.75 | About 45 | Mixed |

Supplement: proofs, parameters, the full list of registered verdicts, development record including failures.

## 5. Theory: what is proved and what is not

| Statement | State |
|---|---|
| Age at a station = collection age + mean delivery delay | Proved in draft 34; to be restated per station |
| Energy and upload prices, small and finite changes | Derived; formulas checked against numerical derivatives. Exact only within the time-share model, which ignores that sorties are whole |
| Queue price | Proved, now with the coupling between queues (theory 10bc); checked to 0.3 to 1.7% against finite differences |
| Best simulated design never gets worse; predictions are exact at designs already run | Simple, holds by construction |
| Rule for the best fleet and for sharing energy | Derived, **not tested**: test or leave out |
| How far a design can be from the best one | Bound proved for the backhaul; for uploads it rests on an assumption that fails for single stations in 27 of 327 cases, by at most 4% (13% once in an earlier trial; theory 10be, 10bg) |

Size of the problem: slices are interchangeable, so there are 2.7e9 different band maps for three stations, 3.6e14 for four and 1.2e20 for five, times energy shares and fleets. *This replaces the 3^(12G) of our notes, which counts identical maps several times.*

## 6. Results section: claims and their evidence

| Claim | Numbers | Evidence |
|---|---|---|
| Better than tuned conventional designs | 96 settings: -14.5 mean, -12.2 median. With Deng's workload rule added to the reference: **-13.6 mean, -9.8 median** | Tests 26, 27 (registered); the version with the rule is after the fact |
| Where the gain is | Same, with the rule: 200 kHz -21.6 mean, 1 MHz -5.5 mean and -2.5 median | As above |
| Fewer runs than the competitor | Ours -12.8 at 10 runs, -15.1 at 40; Bayesian optimisation -7.6, -10.8, -12.4 at 40, 80, 160 | Test 27 |
| Every ingredient counts | Without time-share prices -9.3, without queue price -6.7, without interference -8.0, without all three -3.9 | Test 27 |
| Holds in the second simulator | -14.8 with cluster patrol, -12.5 with C4 | Test 27 |
| All sensors served | 96 of 96 settings; the conventional load-proportional design 84 of 96 | Tests 26, 27 |

**Figures (4):** (1) stations, slices and one designed band map; (2) predicted against simulated change of age, with the energy price shown as the weak one; (3) age against number of runs for ours, Bayesian optimisation and evolutionary search, the main figure; (4) gain against bandwidth.
**Tables (3):** parameters; gain by layout and simulator; ablation.

## 6a. New since the approval (26 Dec)
| Claim | Numbers | Evidence |
|---|---|---|
| Holds with fading and the stronger reference | 41 new settings: **-12.6 mean, -7.9 median** at 40 runs, -10.8 at 10 runs. *Quote these as the headline; they are registered, those of section 6 with the rule are not* | Test 28 (15 of 15) |
| By bandwidth | 100 kHz -10.9, 200 kHz -25.0, 500 kHz -3.5, 1 MHz -4.4, 2 MHz -0.3 (3, 16, 3, 16, 3 settings) | Test 28 |
| Runs needed | Bayesian optimisation -7.2 / -10.9 / -13.4 at 40 / 80 / 160 runs: 40 of ours equal about 160. *Not "better designs"* | Test 28 |
| Second simulator with fading | -12.7 cluster patrol, -11.7 C4 | Test 28 |
| Simple form is enough | nearest log only: 0.5 better than two logs | Test 28 |
| **Distance to the best possible design** | Above a bound no design can beat (assumption on uploads): **ours 2.3 at 1 MHz, 15.9 at 200 kHz; tuned conventional designs 9.5 and 46** | check_gap_bound (post hoc, 20 settings, no fading) |
| **True best design found** | 5 of 6 small cases with all 62550 designs tried | check_small_exact (seen fields) |

The bound also answers the "small gain in a wide band" criticism: at 1 MHz about 2% is left for any method.

## 7. Work needed before writing (items 1, 2, 3, 4 and 5 done on 26 Dec; the fleet and energy rules are left out of the paper)
1. **Registered test 28**, new seeds from 294: Deng's rule in the reference; a published Bayesian optimisation package beside our own; several bandwidths between 100 kHz and 2 MHz (needed for figure 4); fading.
2. **Fading in the several-station simulators.** Neither has it. For TWC this is the most important missing piece.
3. **Proof of the queue price** for weighted age, and a decision on the fleet and energy rules.
4. **Attempt at a bound** on the distance to the best design, at least for small cases where all maps can be tried.
5. Simplify the method to "nearest run per station" only if test 28 confirms it (equal on old seeds).

Independent check: later, as you decided.

## 8. Weak points a reviewer will raise
- Gain is small in a wide band.
- Simulation only; both simulators are ours and share the path-loss model.
- The energy price is the least accurate one (correlation 0.42 to 0.69 with measured changes).
- Our simulator takes 14 ms a run, so saving runs matters mainly where a run is expensive (event simulation, real flights). The paper must say so.
- Station places are given, not chosen.
- The bound rests on an assumption for the uploads and has slack of unknown size at 200 kHz.
- Overlap with the TVT paper: that one sizes one fleet at one depot; it is cited and its results are not repeated.

## 9. What leaves the paper compared with draft 34
The split rules, screened search, fleet purchase and two-stage results, most of the 20 propositions, and tests 3 to 25. Their 44 failed verdicts concern claims this paper no longer makes. Nothing is deleted: drafts, tests and reports stay in the repository.

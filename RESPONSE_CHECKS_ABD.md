# Response to independent checks A, B and D (21 Nov 2026)

Applied on top of the Check C versions. Documents: base (`Writeup_v1.tex`, 17 pp), v1 (`Writeup-v1.tex`, 15 pp, and
its 2-page supplement), v2 (`Writeup-v2.tex`, 16 pp), v3 (`Writeup-v3.tex`, 15 pp), long report
(`paper_v22/main.tex`, 35 pp). Every version compiles with 0 errors, 0 undefined references and 0 overfull boxes at
the same page count as before. Remaining space before the last page fills: base about 10 lines, v1 6, v2 10, v3 8.

Verdicts: **fixed** (text or code changed), **sourced** (claim kept, source added), **no change** (finding
checked and the text stands), **open** (needs the Ryzen or an author decision).

New source files:
- `verify_candidates.py`, a step of `reproduce_v2.py`, output `report_v22/verify_candidates.txt`. It checks
  Theorem 1 and Result 2 on every instance, the first-order check, buffer overflow, the v3-without-exclusion
  stranding counts and the Fig. 3 counts.
- `eta_mc.py` now prints standard errors. Outputs: `report_v22/eta_mc.txt` (2,000 fields) and
  `report_v22/eta_mc_20000.txt`.

## Check A (numbers)

| ID | verdict | what changed / evidence |
|---|---|---|
| A-1 | fixed | Caption now says the age term J_age, which is what the figure plots. `verify_candidates.txt` §5: J_age gives 148/41/1 and J gives 147/42/1, of 190. |
| A-2 | no change | Already fixed in Check C: medians, the per-instance range −2.8 to +9.7 %, and the mass model with γ = 0.5–1.5. |
| A-3 | fixed | "holds until sensors are stranded" was false. The text now says the runs meet the condition only approximately: of the 262 instances with a stranding-free size, 79 drop data at the best one, at most 16 % (`verify_candidates.txt` §4). The long report's scoped sentence was already correct. |
| A-4 / L-1 | fixed, sourced | "924 … 12 of a horizon arm" is replaced by "all 912 instances (272 retrospective, 640 held out) and all 61 at a 24 h horizon". 924 = 912 + 12 fields that occur only in test 2's 24 h arm. All conditions hold in 912/912 and 61/61 (§1). |
| A-5 | fixed | "(in 70 of the 72 core instances)" removed. No script defines the count, and the direction of the bias follows from its sign. |
| A-6 | sourced | 0 of 272 instances, holding H fixed or updating it; smallest change +0.30 % (§2). The long report names the script. |
| A-7 | fixed, sourced | "one to nine" holds: §3, the 12 retrospective instances where v3 gains one UAV strand 1–9 sensors. "did not pay in a preliminary held-out test" is now specific: in test 1 the tour patrol's regret rose on all 7 clustered fields where v3 applied, mean +15.5 points (`theory_v3_results/heldout_v3_posthoc.txt` §2). |
| A-8 / L-4 | fixed, sourced | Seed 3 named. Sensors 26 and 35: 40 and 47 visits, fill 16 % and 11 % (`results_v2/diag_sec5.txt` §C, UTF-16). |
| A-9 / L-2 | no change | 34.0 % and 61.6 % are in `results/stats_c4_vs_gzz.txt` and `results/stats_c4_vs_asghar_final.txt` (found by Check B). −21.0 / −10.6 / −6.6 % are in the freeze document, l.73. |
| A-10 / L-3 | fixed | Counting rule stated: "43 verdicts in the four tests' registered summaries" (H6 of test 2 is one summary verdict for two planners). Per planner it would be 39 of 44, with the same five failures. |
| A-11 / D-C6 | fixed | Abstract and conclusion now say "lower median AoI". To keep the abstract at 248 words, "The optimum is governed by two physically distinct mechanisms" became "Two physically distinct mechanisms govern the optimum". "In every layout family" is not added to the abstract because it would exceed 250 words; the body and conclusion carry it. **This changes the abstract you had finalised.** |
| A-12 | fixed | "M ≥ 100" became "M = 100–200". C4 was not run at M = 400. |
| A-13 | fixed | "a median of 0 % (4.5 % for Gao et al.)" (`report_v22/planners.txt` §5). |
| A-14 | fixed | "which strands in none of these instances". |
| A-15 | fixed | "For C4 (fourth test) it lowers the worst regret from 37.8 % for the rule alone to 6.2 %" (`heldout4_v3.txt`: v33 max 37.8 %, CHECK max 6.2 %). |
| A-16 / B18 | fixed | "For tests 2–4, a SHA-256 manifest … was pushed before the run, and their field seeds occur in no earlier file." |
| A-17 | fixed | The "unweighted 1.087–1.113" figure was 1 + (mean CV)², not a mean of 1 + CV_i². The release has no per-sensor CVs to compute the true value, so the figure is removed. The weighted factor 1.076–1.109 and the mean CV stay. |
| A-18 | fixed | Pointer to Section V-A where the planner names first appear. |
| A-19 | fixed | "at most about 4–6 %" (bootstrap lower bounds −4.3, −4.4, −5.6 %); also in the long report. |
| A-20 | fixed | "core at M = 200, 3 MJ"; also in the long report. |
| A-21 | fixed | τ̄_s defined as the mean stop time. |
| A-22 | fixed | "the optimum … is K = 3 = ℓ in 32 of 36 instances and 4 in the others". Recounted: ℓ = 3 in all 36. |
| A3-1 | fixed | v3 caption: "dashed line: the mean of ℓ in (a, b), ℓ in (c, d)". |
| A3-2 | fixed | All four versions: "with the crowding-corrected hop … the served-set rule predicts 7". It no longer claims that it "corrects this". |
| S-1 | fixed | Supplement, v2 and base: the sentence ends "which a constant per-stop cost cannot capture" (the long report's claim). |
| S-2 | sourced | Standard error 0.0012–0.0015 at M = 50–100 (`eta_mc.txt`). |
| S-3 | fixed | The 20,000-field value at M = 100 is 0.891, not 0.892. The formula is 0.002 low at M = 50 and matches at M = 100. Output committed. |
| S-4 / D-F4 | fixed | `fig_five` regenerated with panel title "clustered, seed 10". It is used in base, v1 and v2 as `fig_five_clustered.pdf`. |
| S-5 | fixed | Base: "108 (Asghar et al.) to 170 (C4) of the 216 deployments", as in v1–v3. |

## Check B (repository)

| ID | verdict | what changed |
|---|---|---|
| B1 | fixed | `README.md` added. |
| B2 | fixed | REPRODUCE.md gives the output path for `evaluate`. |
| B3 | fixed | "Unpack the zip in the repository root". |
| B4, B5 | fixed | REPRODUCE.md "Checks" section: `check_sim.py` and the unit tests are current. `check_liu_code.py` and `verify_v22.py` are historical gates, expected to FAIL at this tag. Their own text is not edited: a registration cites `check_liu_code.py` as the gate that was used. |
| B6 | fixed | REPRODUCE.md tells Linux users how to read the six UTF-16 files. |
| B7 / D-S1 | fixed | `fig_five.py` docstring now names the selection rule (C4 and cluster-patrol results only) and its seeds (10 and 2 on v2.2 data; 12 on v1). |
| B8 | fixed (future commits) | History is not rewritten, because the paper cites commit IDs. The Ryzen now commits as Harshvir Singh with GitHub's no-reply address. |
| B9, B10, B17 | no change | Cosmetic. |
| B11 | no change | Checked on the Ryzen (W7): GitHub records the pushes at 20:49:58, 11:07:22 and 12:54:03 IST, exactly as the long report says. |
| B12 | no change | Registered file; the commit date (14 Oct) is correct in the paper. |
| B13, B14 | fixed | Every hashed file is now published and matches: the 7 files of the 2 Oct handover in `handover_2026-10-02/`, and the 9 files of the 5 Oct freeze in `freeze_2026-10-05/code/` with a `SHA256SUMS.txt`. They were found by hash on the Ryzen and in its WSL home, and `.gitattributes` stores them byte-exact. The tree copies of `dyn_slot_env.py`, `slot_gate.py`, `drl_stats.py` and `make_drl_configs.py` are 7 Oct edits that match neither set; the README says so and says the repository does not record which copy the DRL runs used. A dated section is appended to `registrations/baselines/README.md`; the 20 Oct text is left as written. |
| B15 | fixed | Paper: "drafted on 2 October and frozen, with SHA-256 hashes …, on 5 October, and the Liu et al. extension was registered on 7 October". The README notes that the 2 Oct files are drafts. |
| B16 | fixed | REPRODUCE.md names the `fixcheck.csv` exception. |
| B19 | fixed | "(C4's and Liu et al.'s design surrogates use the simulator's energy accounting and changed with it)". |
| B20 | fixed | Caption: "a rule that uses only the C4 and cluster-patrol results". |
| B21, B24 | open (author) | Code and data availability statement. |
| B22 | fixed | One sentence in the baselines paragraph: a registered comparison with the DRL method of [15], run from the authors' code, has no data because the policy did not learn the task. |
| B23 | fixed in this package | `make_figures.py` and `fig_combined.py` are committed. Re-tag only after this commit. |
| B25 | open | Annotated tag (`git tag -a`) at submission. |

## Check D (build, references, presentation)

| ID | verdict | what changed |
|---|---|---|
| B1–B4 | fixed | Preamble rebuilt: `caption`, `subcaption`, `titlesec`, `flushend`, `float`, `placeins`, `ulem`, `xcolor`, `adjustbox`, `makecell`, `multirow`, `array`, `enumerate`, `threeparttable`, `bm`, `relsize`, `multicol`, `epstopdf` and `outdir`/`\graphicspath` removed; `[hidelinks]{hyperref}` loaded last. Captions now print as "Fig. 1." and "TABLE I" on its own line. Also the keywords now use `IEEEkeywords` ("Index Terms—"), replacing a home-made macro that printed "keywords —". |
| B5 | open | Check on Overleaf. Locally: 0 float-only pages. |
| B7 | open | At submission, commit the chosen version, `refs.bib` and its figures (the long report keeps its own `refs.bib`). |
| X1 | fixed | `\phantomsection` before `\label{subsec:exante}`. |
| X2 | fixed | v1 bullet points to Section S-III of the supplement. v3 bullet states what η is ("the ratio of the expected largest sensor distance to the half-diagonal"), which v3's Section IV-D shows. |
| X3, X4 | no change | Hard-coded S-numbers are correct. |
| F1 | fixed | Early `Table~\ref{tab:sizing}` removed. |
| F2 | no change | Base only. |
| F3 | fixed | Base and v1: the notation table now prints on p. 3 (cited p. 2). |
| F5 | fixed | `plot_snapshot_pair.py` draws Fig. 1 at its printed width (5.0 in), so text prints at 7.5–8 pt. Same data: J = 8.015e5 / 1.162e6, unserved 0 / 3. |
| F6 | fixed | "(outside the field at K = 4)". |
| F7 | fixed | Dashed ℓ lines equal width; overlapping optimum markers drawn in decreasing size. |
| M1–M4 | fixed | AIAA paper number and initials; "Art. no." for the three article-number entries; OpenReview URL for Kool et al. (checked on iclr.cc); header comment. |
| C1 | fixed | Wang and Xu cited for single-UAV AoI patrols; Asghar et al. alone for approximation algorithms. |
| C2 | fixed | Kool et al. for attention-based routing policies, Bengio et al. as a survey of learned combinatorial optimization, as in the long report. |
| C3 | fixed | Mozaffari and Wei for UAV data collection; Amodu for AoI in it. |
| C4 | fixed | "have been demonstrated for persistent missions" (all versions and the long report). |
| C5 | fixed | One term throughout: methods "that partition the sensors among the UAVs", naming which (two published; three planners in Sec. V-D). |
| C7 | fixed | "interference in a common frequency band". |
| FM1, FM2, FM3 | open (author) | Title, first-page footnote, keywords. |
| FM4 | handled | Abstract 248 words after A-11. |
| FM5 | fixed | American spelling in base, v1, v2, v3 and the supplement (54–64 words per version; applied without highlighting). The long report stays British. |
| FM6 | fixed (part) | The supplement cites Gao, Liu and Asghar et al. and has its own three-entry reference list. Its title is still the placeholder. |

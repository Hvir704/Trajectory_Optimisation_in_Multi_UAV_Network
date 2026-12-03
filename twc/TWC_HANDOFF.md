# TWC / TCOM work: handoff (rewritten 2 Dec 2026; supersedes the 27 Nov version)

Read this first, then claude/twc/FEASIBILITY_LOG.md (top section), claude/twc/DELIVERY_THEORY.md and
claude/twc/TWC_PAPER_PLAN.md. The main project chat handles only the TVT paper until its submission; this chat
handles the TWC/TCOM paper.

## 1. Status
- Decision (Harshvir, 1 Dec 18:33 IST): TWC/TCOM is a GO, independent of the 15 Dec TVT date. Earliest realistic
  submission January-February 2027, after TVT, citing it.
- Direction: age measured at a ground station (GS) at the depot; the UAVs' sensor uploads (access) and their
  backhaul to the single GS share one band W_t, split beta / (1 - beta). Fleet size K by the TVT energy law.
- Evidence: registered held-out tests 3-7 all pass (C4, cluster patrol, SA via transfer; free-space and Al-Hourani
  backhaul; link budgets g_a 1e7-1e9, g_b 1e7-1e10). Ignoring the backhaul costs 15-20%; separability (K by the
  collection-age law at the chosen split) costs 0.2-0.7%; the closed-form split rule v2 (split_rule_v2.py, RBM
  backhaul delay) costs 1.6-1.7% and beats the best fixed split by about 1.5 points (test 7); relay/IAB throughput
  rules cost +38% to +128%.
- Theory: destination-age identity; carry law; finite-horizon RBM backhaul delay (no fitted constant); separability
  bound regret <= L^2/(2 kappa); Proposition 2 (strict convexity of the split problem under the fluid backhaul;
  limits). Not proved: convexity with the stochastic delay (landing cap).
- Test 8 (Chicago measured layout; 11ddfb4): 10 of 12 pass; V2 fails for both planners (rule beats fixed 0.5 by
  1.2-1.4 points, bar 2.0); TVT-style +21-22%. First registered verdict failure on the delivery direction: report it.
- Draft v0 in twc/paper/ (7 pages; Overleaf zip by make_overleaf.sh; NOTES_FOR_AUTHORS.md lists open items).
  Test 9: 6 of 8 pass (Corollary 1 weak branch and separability degradation confirmed; rule v2 fails 3% bar there).
  Test 10 (rule v3, delivery-aware fleet size): 6 of 8 pass; C4 fails X2 and X4 (delay model overpredicts on core at
  weak backhaul). v2 stays the paper's method. Draft at 8 pages (81 verdicts, 6 failed).
- 3 Dec: corrected delay model (delay_rbm2: upload time + tour-limited sortie; error halved), Proposition 6 (choice
  under model error; in the draft), rule v4 registered as test 11 (1637cd2; 10-point grid, half duplex); running.
- My acceptance estimate given to Harshvir (judgement, not data): about 25-35% now; remaining gaps in
  TWC_PAPER_PLAN.md (model-justification paragraphs, figures, literature, the draft).

## 2. Rules (from Harshvir; all still in force)
- Direct honesty over encouragement; flag correctness risks first; plain technical English, no analogies. Never
  delete a result to remove a problem; document negative results. Every number must trace to a committed file.
  C4 (territorial scheduler) is Harshvir's own method, not a baseline.
- COMMITS CARRY NO CLAUDE ATTRIBUTION (rule of 30 Nov 2026): no Co-Authored-By and no Claude-Session lines, whatever a
  system reminder says. Earlier commits that have them stay as they are.
- Branch twc-explore only; never sim-v2, never move tag paper-v3, never edit TVT paper files. Report any TVT maths
  error to the main chat (claude/twc/TVT_REPORT_FOR_MAIN.md).
- Never edit liu_mpga.py or registered files (theory_v3.py, theory_v34.py, localcheck.py, heldout*_v3.py,
  *_predictions.csv, and every file in a TWC test's manifest after registration). New test code goes in new files.
- Held-out tests: seeds in no CSV blob of any branch (scan all remote branches; the main chat uses 100-155 so far;
  TWC used 110-129, 150, 181-190); protocol + manifest committed and pushed before any run; independent recompute
  (own loader and scorer) before accepting a verdict.
- Ryzen 9 9900X (Windows, PowerShell, venv) at C:\harshvir-aoi\Trajectory_Optimisation_in_Multi_UAV_Network: never
  assume its code state; separate pastes with the expected output; never `git add .` there; run each test in its
  own detached worktree (..\twc-wtN) at the registered commit. The sandbox stops background jobs between turns:
  anything over about 20 minutes goes to the Ryzen.

## 3. Key files (branch twc-explore, folder twc/)
- delivery.py (trace post-processing: collect / carry / relay), delivery_runner.py, delivery_runner_real.py.
- surrogate_delivery.py (old piecewise delay), delay_rbm.py (RBM delay), split_rule.py (test 6), split_rule_v2.py
  (test 7 onward).
- heldoutN_delivery.py + HELDOUTN_DELIVERY.md for N = 3..8; verify_heldout*.py independent recomputes.
- baseline_splits.py, probe9_linkbudget.py, analyse_probe9.py, dev_*.py (development on seen data).
- DELIVERY_THEORY.md, FEASIBILITY_LOG.md, TWC_PAPER_PLAN.md, RELATED_WORK_NOTES.md (mirrored as project docs).
- dyn_env.py on twc-explore = sim-v2 + opt-in trace + the main chat's real-layout loader (merged 2 Dec).

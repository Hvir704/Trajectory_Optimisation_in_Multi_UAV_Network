# Reproducing the paper

All commands run from the repository root with Python 3.11+ and the packages in `requirements.txt`
(numpy, pandas, scipy, matplotlib, ortools). Sections 1-5 refer to the long report `paper_v22/main.tex` as compiled
(Table II = certification ... Table XVII = fitted exponent). Section 6 maps the IEEE TVT paper (Writeup-v2) to its
sources.

**Bit-reproducibility.** The simulator is deterministic on one machine, but simulated-annealing runs are not
bit-identical across numerical library versions: on another environment (Python 3.13, numpy 2.5) individual J values
differ by up to about 8% and some optima in flat regions move by one. Every run in `results_v2/` and
`theory_v3_results/` was made on one machine; `requirements_ryzen.txt` pins its environment. Every report file
reproduces exactly from the recorded runs on any environment.

## 1. Everything in Sections VI-VII and the appendices, from the recorded runs (no simulation)

The run files (`results_v2.zip`, about 30 MB unpacked) are attached to the repository's tagged release. Unpack
the zip in the repository root (it creates `results_v2/`) and run

```
python reproduce_v2.py results_v2
```

It checks the simulator version of every file, assembles them, reports every sweep that does not meet the
extension rule, and writes one text file per step to `results_v2/report/` (about 25 minutes on two cores). Each
step's label names the table, figure or section it feeds; `summary` at the end lists any failed step.
`python reproduce_v2.py results_v2 --only <step>` reruns one step.

## 2. Side results that come from their own scripts

| result | command |
|---|---|
| Table II (per-decision certification, M=14, 15) | `python certify_sortie.py 14 1-6 3e5 2 39` and `python certify_sortie.py 15 1-6 3e5 2 39` |
| CP-SAT against Held-Karp, M=12 (Sec. VI-A) | `python milp_probe.py check 12 1-1 3e5 2 16` |
| CP-SAT per-decision probe, M=40 (Sec. VI-A) | `python milp_probe.py time 40 1-6 1.5e6 4 3 120 8` |
| Decision cost (Sec. VI-C) | `python latency.py` (timing; machine-dependent) |
| Fig. 1 | `python plot_snapshot_pair.py 100 1.5e6 4 5 1 6 fig1_reach.pdf` |
| merged planner figure of the 15-page paper | `python fig_combined.py fig_combined.pdf --m40 A/m40_sa.csv A/m40_rr.csv A/m40_cp_final.csv --sa A/sa_rerun.csv --eval A/eval_all_v2.csv --extra A/gzz_eval.csv A/asghar_eval.csv --selected A/selected.json`, with `A` = `results_v2/report/assembled` |
| eta Monte Carlo (Sec. V-E) | `python eta_mc.py 2000` (also a step of `reproduce_v2.py`); `python eta_mc.py 20000` for the 20,000-field values (`report_v22/eta_mc_20000.txt`, a few minutes) |
| Theorem 1 / Result 2 on all 912 instances and the 61 at 24 h, first-order check, buffer overflow, Fig. 3 counts | `python verify_candidates.py results_v2` (also a step of `reproduce_v2.py`) |

The simulation runs themselves are listed, with their exact commands, in `run_all_ryzen.ps1`.

Six text files of the release (`cert_M14.txt`, `cert_M15.txt`, `diag_sec5.txt`, `fig1_reach.txt`,
`milp_check_m12.txt`, `milp_time_m40.txt`) were written by PowerShell redirection and are UTF-16 encoded. On Linux
or macOS read them with `iconv -f utf-16 -t utf-8 FILE`.

## 3. The served-set rule and its four registered held-out tests (Sec. V-D, VII-E)

| item | files |
|---|---|
| rule | `theory_v3.py` (v3, v3.3), `theory_v34.py` (crowding-corrected hop), `localcheck.py` (local check) |
| test N | `heldout_v3.py` (test 1), `heldout2_v3.py`, `heldout3_v3.py`, `heldout4_v3.py`; predictions `heldout*_predictions.csv` |
| registration | `registrations/` (manifests); commits `abac195`, `93a3f6e`, `48c72ce` |
| raw runs and evaluations | `theory_v3_results/` |
| independent re-evaluation | `python verify_heldout3.py theory_v3_results/heldout3_v3.csv heldout3_predictions.csv` (and `verify_heldout4.py`) |

`python heldoutN_v3.py predict` regenerates a prediction file. On Linux the CSV writer emits CRLF line endings;
the content is identical to the committed file after line endings are normalised, and the manifests hash
LF-normalised bytes, so `manifest_sha()` reproduces the registered hashes. `python heldoutN_v3.py evaluate results_v2/heldoutN_v3.csv`
(test 1: `python heldout_v3.py evaluate results_v2/heldout_v3.csv`) prints the registered verdicts; the outputs equal
the committed files in `theory_v3_results/` after line endings are normalised.

## 4. Checks

- `python check_sim.py`: the current simulator check (legacy switches reproduce the reference values exactly).
- `python -m unittest test_events test_v22 test_reserve_contract`: unit tests.
- `verify_heldout3.py`, `verify_heldout4.py`: independent re-evaluation of tests 3 and 4 (section 3).
- `check_liu_code.py` and `verify_v22.py` are historical gates for the code of 7-10 October 2026 (before the
  v2.2.1 analysis changes and the reviews). They are expected to report FAIL at this tag: they fingerprint files that
  changed later. They are kept as a record, not as checks of the current tree.

## 5. Version

Every run file carries `sim_version = v2.2`, except `fixcheck.csv`, which also holds the legacy-mode reference runs
(`sim_version = legacy`). The paper as of the theory-v3 draft is tag `paper-v3`; the earlier
v2.2.1 paper is tag `paper-v2.2.1`.

## 6. The IEEE TVT paper (Writeup-v2): element, source, command

`R` = `report_v22/` (written by `python reproduce_v2.py results_v2` into `results_v2/report/`), `T` =
`theory_v3_results/`, `X` = release file in `results_v2/`, `C` = `checks_E/` (each script takes the repository root as
its argument and writes the `.txt` of the same name).

| element | source | command |
|---|---|---|
| 272-instance rates (56%, 80%), regime counts, field-size sweep, Table I | `R/table4.txt`, `R/criterion.txt`, `R/paper_numbers.txt`, `R/verify_candidates.txt`; `C/table1_check.txt` | `reproduce_v2.py`; `python -I checks_E/table1_check.py .` |
| Fig. 1 and its two J values (6 h warm-up, 3 h scored) | `X/fig1_reach.txt` | `python plot_snapshot_pair.py 100 1.5e6 4 5 1 6 fig1_reach.pdf` |
| Figs. 2-3 | `R/fig_JvsK_regime.txt`, `R/verify_candidates.txt` | `reproduce_v2.py` step `fig_JvsK_regime` (`make_figures.py`) |
| Fig. 4 (M = 40), CP-SAT proof shares | `R/fig_planners.txt`, `R/baseline_m40.txt`, `R/cpsat_proofs.txt` | `reproduce_v2.py` |
| Fig. 5 | `R/fig_five.txt` | `reproduce_v2.py` step `fig_five` |
| Sec. III-C/D model figures (empty sorties, overflow, episodes) | `R/paper_numbers.txt`, `R/verify_candidates.txt`, `R/reserve.txt` | `reproduce_v2.py` |
| Sec. IV-A bracket, gray-set example | `R/reach_bracket.txt`; `X/diag_sec5.txt` | `reproduce_v2.py`; `run_all_ryzen.ps1` (diag_sec5) |
| Sec. IV-B (P-bar, hop times, r_c, drift, CV, index ablation, Corollary 1) | `R/theory.txt`, `R/alpha.txt`, `R/relcost_drift.txt`, `R/regularity.txt`, `R/ablation.txt`, `R/commute_exact.txt` | `reproduce_v2.py` |
| Sec. IV-C criterion, its error parts, variants, kappa | `R/criterion.txt`, `R/paper_numbers.txt`, `R/scale_lemma.txt`, `R/verdict_changes.txt` | `reproduce_v2.py` (`criterion_variants.py`, `scale_lemma.py`) |
| Battery mass | `R/mass_static.txt` | `reproduce_v2.py` step `mass_static` |
| Theorem 1 / Result 2 counts (912, 61) | `R/verify_candidates.txt` | `python verify_candidates.py results_v2` |
| Remark 4 (1,518 of 4,019; 1 / 7 / 4 / 15 changed predictions; regrets at the fixed point and at 19 / 21 iterations) | `C/fixedpoint_check_out.csv`, `C/remark4_summary.txt` | `python checks_E/fixedpoint_check.py . checks_E/fixedpoint_check_out.csv`, then `python checks_E/remark4_summary.py .` |
| Remark 5 jump at the one-sortie switch | `C/jump_stats.txt` | `python checks_E/jump_stats.py . checks_E/jump_stats.txt` |
| Sec. IV-F eta | `R/eta_mc.txt`, `R/eta_mc_20000.txt` | `python eta_mc.py 2000`, `python eta_mc.py 20000` |
| Sec. V-A event belief (incl. 5 and 15 min), coordination factor | `R/singlecell.txt` | `reproduce_v2.py` step `singlecell` |
| Sec. V-B ex-ante inputs | `R/exante.txt`, `R/verdict_changes.txt` | `reproduce_v2.py` |
| Table II, tests 3, 4, 6 text | `T/heldout3_v3.txt`, `T/heldout4_v3.txt`, `T/heldout6_v35.txt` | `python heldoutN_*.py evaluate T/heldoutN_*.csv`; independent: `verify_heldout3.py`, `verify_heldout4.py`, `verify_heldout56.py` |
| Table III, test 5 | `T/heldout5_real.txt` | `python heldout5_real.py evaluate T/heldout5_real.csv`; `verify_heldout56.py` |
| Table IV, tests 7-8 text | `T/heldout7_v36.txt`, `T/heldout8_v37.txt` | `heldout7_v36.py evaluate`, `heldout8_v37.py evaluate`; `verify_heldout7.py`, `verify_heldout8.py` |
| Gao's plan cycle against the measured interval (3%, 17%, 66%) | `C/gao_plan_cycle.txt` | `python checks_E/gao_plan_cycle.py .` |
| Optima at gray-excluded sizes (18, 23, 9) | `C/gray_excluded.txt` | `python checks_E/gray_excluded.py .` |
| Registration of tests 2-8 (manifests, push times) | `registrations/heldout*_manifest.sha256`, `registrations/push_activity_2026-12-03/` | each runner's `manifest_sha()`; GitHub activity records exported 3 Dec 2026 |
| Table V, Table VI, Sec. V-D text | `R/planners.txt`, `R/fig_five.txt`, `R/gao_sizing.txt` | `reproduce_v2.py` |
| Registered (pre-v2.2) comparison quoted in Sec. V-D (-21.0 / -10.6 / -6.6%, -34.0%, -61.6%) | `results/stats_c4_vs_gzz.txt`, `results/stats_c4_vs_asghar_final.txt`, `registrations/baselines/freeze_2026-10-05/BASELINE_FREEZE_2026-10-05.md` | recorded at registration (older simulator) |
| Algorithm 1 end to end for one field (rule, local-check candidates, the 3-6 simulated sizes, chosen K) | -- | `python size_fleet.py --layout paper --M 100 --Emax 1.5e6 --seed 1 --planner cyc` (`--no-sim` for the rule alone); it calls the registered rule code and reproduces the registered predictions and runs |
| Discussion (overshoots, depot) | `R/paper_numbers.txt`, `R/depot.txt` | `reproduce_v2.py` |
| Appendix B | `R/estimators.txt`, `R/paper_numbers.txt`, `R/alpha.txt`, `R/theory.txt` | `reproduce_v2.py` |

Rule code: `theory_v3.py` (v3.3), `theory_v34.py`, `theory_v35.py` (territorial surrogate, fixed-point hop),
`theory_v36.py` (Gao et al., Liu et al.), `theory_v37.py` (Gao et al. from its own plan), `localcheck.py`. All are
registered files and are not edited; known defects are recorded in `THEORY_V3.md` sections 15.2 and 18.


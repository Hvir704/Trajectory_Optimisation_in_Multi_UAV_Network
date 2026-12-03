# Fleet sizing for multi-UAV data collection under a shared energy inventory

Code, recorded runs and registrations behind the paper by Harshvir Singh, Yug Savalia and Manish Kumar on how many
UAVs a continuously operating fleet should keep airborne when a fixed fleet-level energy inventory is shared among
them (age-of-information objective, reach and commute caps, served-set rule).

| what | where |
|---|---|
| simulator (version 2.2) | `dyn_env.py`, `run_grid.py` and the planner files they import |
| fleet-sizing rule and served-set rule | `theory_v3.py`, `theory_v34.py`, `localcheck.py` |
| recorded runs | release `paper-v3`, asset `results_v2.zip` (unpack in the repository root; it creates `results_v2/`) |
| older runs (pre-v2.2 simulator; the TVT paper uses only the registered comparison of Sec. V-D, `results/stats_c4_vs_*.txt`) | `results/` |
| rebuilding every report file from the runs | `python reproduce_v2.py results_v2` (see `REPRODUCE.md`) |
| registered held-out tests | `registrations/` (hash manifests), `heldout*_v3.py`, `heldout*_predictions.csv`, `theory_v3_results/` |
| registrations of the published-method ports | `registrations/baselines/` |
| long technical report | `paper_v22/main.tex` |

Start with `REPRODUCE.md`. It lists the command for each table, figure and side result, and which check scripts
are current.

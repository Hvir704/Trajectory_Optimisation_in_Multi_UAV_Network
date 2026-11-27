#!/bin/sh
# Validation grid, second pass (28 Nov). Fixes the first pass, where the planner was given the uncontended rate C1
# under the shared band (plan_rate c1: nearly every sortie truncated; kept in validate_link.csv as a control).
# Here: shared band with the planner rate Lambda / H(K) from the finite-source processor-sharing model (plan-rate ps),
# and bandwidth reserved per UAV (exact rate r(K)). Fixed-rate rows are in validate_link.csv (planner rate exact).
# Resumable: rerun until every command reports "0 runs". Output: twc/validate_link2.csv. Run from the repo root.
set -e
O=twc/validate_link2.csv
python twc/run_link.py $O --cells paper:200:3e6 --seeds 1-2 --K 6 7 8 9 10 11 --link shared_ps --C1 1e6 --plan-rate ps
python twc/run_link.py $O --cells ring:200:3e6 --seeds 1-2 --K 3 4 5 6 7 8 --link shared_ps --C1 1e6 --plan-rate ps
python twc/run_link.py $O --cells paper:100:1.5e6 --seeds 1-2 --K 2 3 4 5 6 --link shared_ps --C1 0.5e6 --plan-rate ps
python twc/run_link.py $O --cells core:100:1.5e6 --seeds 1-2 --K 3 4 5 6 7 8 9 10 11 12 --link shared_ps --C1 0.5e6 --plan-rate ps
python twc/run_link.py $O --cells paper:200:3e6 --seeds 1-2 --K 4 5 6 7 8 9 --link reserved --C1 1e6
python twc/run_link.py $O --cells ring:200:3e6 --seeds 1-2 --K 3 4 5 6 7 --link reserved --C1 1e6
python twc/run_link.py $O --cells paper:100:1.5e6 --seeds 1-2 --K 2 3 4 5 --link reserved --C1 0.5e6
python twc/run_link.py $O --cells core:100:1.5e6 --seeds 1-2 --K 2 3 4 5 6 7 --link reserved --C1 0.5e6
python twc/run_link.py $O --cells core:200:3e6 --seeds 1-2 --K 5 7 9 12 15 18 --link reserved --C1 1e6
python twc/run_link.py $O --cells core:200:3e6 --seeds 1-2 --K 15 18 20 22 25 --link shared_ps --C1 1e6 --plan-rate ps
python twc/run_link.py $O --cells core:200:3e6 --seeds 1-2 --K 15 28 --link fixed --C1 1e6 --plan-rate c1

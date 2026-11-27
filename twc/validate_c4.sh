#!/bin/sh
# Validation with C4 (territorial scheduler, run_grid planner "cyc") on the five pass-2 cells, all three links.
# Fixed rate: planner rate C1; shared band: planner rate Lambda/H(K) (ps); reserved: exact r(K).
# Resumable. Output: twc/validate_c4.csv. Run from the repo root.
set -e
O=twc/validate_c4.csv
for L in fixed shared_ps reserved; do
  PR=ps; [ $L = fixed ] && PR=c1
  python twc/run_link.py $O --planner cyc --cells core:100:1.5e6 --seeds 1-2 --K 2 3 4 5 6 7 8 9 10 11 12 --link $L --C1 0.5e6 --plan-rate $PR
  python twc/run_link.py $O --planner cyc --cells paper:100:1.5e6 --seeds 1-2 --K 2 3 4 5 6 7 --link $L --C1 0.5e6 --plan-rate $PR
  python twc/run_link.py $O --planner cyc --cells paper:200:3e6 --seeds 1-2 --K 3 4 5 6 7 8 9 10 11 12 --link $L --C1 1e6 --plan-rate $PR
  python twc/run_link.py $O --planner cyc --cells ring:200:3e6 --seeds 1-2 --K 2 3 4 5 6 7 8 9 --link $L --C1 1e6 --plan-rate $PR
  python twc/run_link.py $O --planner cyc --cells core:200:3e6 --seeds 1-2 --K 5 7 9 12 15 18 20 22 25 28 31 34 --link $L --C1 1e6 --plan-rate $PR
done

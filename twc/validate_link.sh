#!/bin/sh
# Validation grid for probe 4 (shared band vs fixed rate at the same single-upload rate C1). Resumable: rerun until
# every command reports "0 runs". Output: twc/validate_link.csv. Run from the repo root.
# The slow cell (core M=200, about 10 min per run at K >= 20) runs last.
set -e
O=twc/validate_link.csv
for L in fixed shared_ps; do
  python twc/run_link.py $O --cells paper:200:3e6 --seeds 1-2 --K 6 7 8 9 10 11 --link $L --C1 1e6
  python twc/run_link.py $O --cells ring:200:3e6 --seeds 1-2 --K 3 4 5 6 7 8 --link $L --C1 1e6
  python twc/run_link.py $O --cells paper:100:1.5e6 --seeds 1-2 --K 2 3 4 5 6 --link $L --C1 0.5e6
  python twc/run_link.py $O --cells core:100:1.5e6 --seeds 1-2 --K 3 4 5 6 7 8 9 10 11 12 --link $L --C1 0.5e6
done
for L in fixed shared_ps; do
  python twc/run_link.py $O --cells core:200:3e6 --seeds 1-2 --K 18 20 22 25 --link $L --C1 1e6
done

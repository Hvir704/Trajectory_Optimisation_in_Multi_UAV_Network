#!/bin/sh
# Probe 7b: access/backhaul band split. Total band Wt; access gets beta*Wt, C1 = beta Wt log2(1 + ga/(beta Wt)),
# ga = 1e9 Hz (30 dB over 1 MHz at 100 m); backhaul gets (1-beta) Wt, SNR at 1 km = gb / ((1-beta) Wt), gb = 1e7 / 1e8 Hz.
OUT=twc/probe7b_runs.csv
for Wt in 2e5 1e6; do for beta in 0.1 0.2 0.35 0.5 0.7 0.9; do
  ARGS=$(python - <<PY
import math
Wt=$Wt; b=$beta; ga=1e9
Wa=b*Wt; Wb=(1-b)*Wt; C1=Wa*math.log2(1+ga/Wa)
print(f"{C1:.1f} " + ",".join(f"{Wb:.1f}:{10*math.log10(gb/Wb):.3f}:fs" for gb in (1e7,1e8)))
PY
)
  C1=$(echo $ARGS | cut -d' ' -f1); BH=$(echo $ARGS | cut -d' ' -f2)
  echo "Wt $Wt beta $beta C1 $C1 BH $BH"
  python twc/probe7_sim.py $OUT --cells paper:100:1.5e6 ring:100:1.5e6 core:100:1.5e6 paper:200:3e6 ring:200:3e6 core:200:3e6 \
     --seeds 1-2 --K 2 3 4 5 6 7 8 9 10 11 12 13 14 16 18 20 24 --C1 $C1 --bh $BH --procs 2
done; done

# Related work for the TWC paper (literature pass, 2 Dec 2026; web search, not a full survey)

## Closest papers (must be cited and distinguished)
- arXiv 2611.03884 (Asilomar 2026), "Timely Ground-Station Status Delivery via UAV-Assisted Data Collection and
  Hierarchical RL": ONE rotary-wing UAV collects from sensors and forwards buffered updates to a GS; objective is
  GS-side AoI plus energy; collection and forwarding compete because the UAV is half duplex; RL policy.
  Same objective (destination age) and the same collection-vs-forwarding tension. Differences: single UAV, time
  sharing rather than a band split, no fleet sizing, no shared energy inventory, learned policy rather than closed
  forms, no held-out validation.
- arXiv 2608.00061, "Reliability- and Connectivity-Constrained AoI Optimization for UAV Swarm IoT Data Collection":
  N UAVs collect from sensor clusters and forward to a fusion centre over A2G links in the same slot, with sensing and
  forwarding durations as variables (a time split). Differences: fixed N (no fleet sizing), slot-level optimisation,
  connectivity constraints, no shared receiver bandwidth split.

## Access/backhaul band splitting (throughput, profit, energy efficiency; not age)
- Fouda et al., arXiv 1807.07230: UAV drone base stations for in-band integrated access and backhaul in 5G.
- Alavicheh, Razavizadeh, Yanikomeroglu, IEEE OJ-COMS 2024 (arXiv 2407.15463): IAB in low-altitude platforms;
  bandwidth allocation coefficient between aerial and terrestrial links, sum-rate / energy efficiency.
- NCC 2021 (IIIT-Delhi): resource partitioning between access and backhaul for disaster-recovery UAVs; the access
  share falls as backhaul requirements rise.
- arXiv 1810.12395: backhaul-aware UAV-BS placement and bandwidth allocation for profit.
- arXiv 1809.04963: multi-hop UAV backhaul; joint power and bandwidth allocation for common throughput.
- Trajectory and resource allocation under limited-bandwidth in-band backhaul (EURASIP JWCN 2020, White Rose
  160888): joint bandwidth, power and trajectory for throughput; includes a fixed half-half split benchmark.
- mmWave IAB (arXiv 1902.06300): optimal access-backhaul split for rate coverage.
- arXiv 2304.01304: power and bandwidth split between access and backhaul via satellites (throughput).

## Multi-UAV AoI data collection (age at collection or at the UAV; fleet size rarely a variable)
- arXiv 2303.01381: cooperative multi-UAV collection, AoI at the UAVs (not at a destination).
- Computer Networks 2026 (S1389128626005505): multi-UAV collection under an AoI-related delay constraint, reducing
  the number of UAVs with a PSO heuristic (no backhaul split, no closed form).
- MDPI Drones survey (10(10):771, 2026): AoI in UAV-enabled networks; relay, trajectory, multi-UAV categories.
- Earlier noted (feasibility log): Wang et al., IEEE TCOM 2023 (number of UAVs by sweeping a DRL policy); Shen et
  al., IEEE IoT-J 2022 (number of UAVs and FDMA band split, per-UAV energy, no AoI).

## Gap statement (to check again before submission)
Not found: fleet sizing under a shared energy inventory with age measured at a ground station, where the UAVs'
uplink collection and their backhaul to one receiver share a band, with a closed-form split rule and a structural
result (convexity, limits, separability). Our results that answer the IAB literature directly: throughput- and
rate-balancing splits, the usual IAB criteria, cost +38% to +128% in delivered age (baseline_splits.txt, probe 9).

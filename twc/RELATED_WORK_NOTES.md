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

## Pass 2 (5 Dec 2026): added to the paper (12 -> 28 references; each entry checked against arXiv, dblp, IEEE Xplore
## listings, the publisher or a cited reference list)
- Destination age with UAV forwarding: Long et al. (TVT 2024, arXiv 2404.19449; multi-UAV backscatter, age at a remote
  BS via access control, beamforming, trajectories); Lang et al. (arXiv 2502.09038; distributed beamforming to avoid
  flying back); Fu, Huang, Pan (Veh. Commun. 45, 100719, 2024; relaying via other UAVs vs returning to offload);
  Lin, Guenzel, Chen (arXiv 2505.14968; store-carry-forward drones, age). None shares one band between collection and
  forwarding or sizes the fleet.
- Access + backhaul for UAVs: Yuan and Gao (arXiv 2606.06954, 2026; multi-UAV access with multi-hop aerial backhaul;
  learned positions, next hop, power; throughput + coverage utility). Closest work on positioning for backhaul.
- Classics added: Yates and Kaul (TIT 2019); Mozaffari et al. tutorial (COMST 2019); Zeng, Xu, Zhang rotary-wing
  energy (TWC 2019); Liu et al. (INFOCOM WKSHPS 2018); Tong et al., Jia et al. (ICC WKSHPS 2019); Abd-Elmagid and Dhillon
  (TVT 2019); Tripathi, Talak, Modiano (INFOCOM 2019); Eldeeb, Shehab, Alves (arXiv 2309.14757); Ghdiri et al.
  (GLOBECOM 2020; minimal number of UAVs for deadlines); Abate and Whitt (Adv. Appl. Probab. 1987; transient RBM).
- Still thin for TWC (target 35-45 references): IAB standard (3GPP) refs, recent TWC/TCOM AoI multi-hop papers,
  processor-sharing/queueing refs for the transmitter count, measured A2G channel refs beyond Al-Hourani.

## Pass 3 (6 Dec 2026): 28 -> 34 references (each checked: dblp, IEEE Xplore, publisher or institutional record)
- Zeng, Zhang, Lim (Commun. Mag. 54(5) 2016); Wu, Zeng, Zhang (TWC 17(3) 2018); Samir et al. (TWC 19(1) 2020,
  deadline-constrained collection); Bedewy, Sun, Shroff (ToN 27(3) 2019, multihop age); Madapatha et al. (OJ-COMS 1,
  2020, IAB status incl. 3GPP Rel-16/17); Harchol-Balter (CUP 2013, for the count seen by a transmitter).
- Not added (could not verify volume/pages): Polese et al. IAB magazine paper (arXiv 1906.01099); Matolak and Sun
  A2G Part III (TVT 2017).

## Pass 4 (10 Dec 2026; searches: UAV AoI access/backhaul split number of UAVs; multi-UAV data collection AoI relay
backhaul fleet size, recent arXiv)
- NEW, cited: Choi and Li, arXiv 2610.30323 (Oct 2026; Univ. Michigan), "Dynamic active fleet sizing of heterogeneous
  UAV relays for post-disaster communication networks": number of active Mobile UAVs per zone and step (continuous),
  fleet-level shared energy state (drain by flight, recharge from the inactive pool), backlog + deployment cost,
  backhaul capacity per zone (fibre / microwave / gateway / satellite), no access/backhaul band split, no AoI;
  receding-horizon MPC as a convex QP. Closest prior on "fleet sizing under a shared energy state with a backhaul";
  differs in objective (backlog, not GS-side age), in the decision (active count over time, not fleet size with a
  band split) and in method (MPC, no closed-form structure). Added to the related-work paragraph.
- Not relevant: arXiv 2611.17492 (PF-Exec, relay load balancing; fleet size is a scenario scale; separate 28 GHz
  backhaul, no AoI); arXiv 2611.34818 (DRL data harvesting with variable team sizes and agent loss; team size not
  optimised).
- Criterion 4 still holds: no paper found that sizes a fleet with destination age over a shared-band backhaul.

## Gao, Zhu, Zhai, IEEE TWC 22(8):5185-5197, Aug. 2023 (full text read 13 Dec 2026; doi 10.1109/TWC.2022.3232366)
- Fleet: CHOSEN, but by endurance feasibility, not by age. Algorithm 2 (CUKK-means) starts at K = 1 and adds one UAV
  (re-clustering the collection points) until the longest cluster tour fits T_max (Sec. V-B, Alg. 2; Sec. VI "the
  number of the UAVs put into use is determined at the end of the algorithm"). Sec. II says they "jointly optimize the
  number of UAVs"; Figs. 5-6 then sweep K as a parameter (ave-AoI generally rises with K, peak-AoI falls).
- Offloading: on return to the data center, eq. (6) R_off = B log2(1 + beta P_o / (L(h) sigma^2)), LoS at distance h,
  same system bandwidth B as the uploads (eq. 4); offloading time eq. (7) = data / R_off per UAV, offloaded
  immediately, no queue or contention between UAVs, no split of B between uploading and offloading.
- Age: per SN, from the start of its collection to the end of the UAV's offloading (eqs. 8-9), per round trip;
  peak and average over SNs. Not a long-run time-average at the receiver.
- Baselines: DDPG (Wu et al., TCOM 2021), RL (Yin et al., VTC 2021), tabu search (Ghdiri et al., GLOBECOM 2020).
- Effect on our paper: related-work sentence changed in draft 10 (smallest feasible fleet, whole-band LoS offloading,
  no queueing); % VERIFY comment removed. Our claim that no prior work chooses the fleet for GS-side age still holds;
  the claim "none ... chooses the fleet size" in the destination-age paragraph refers to that paragraph's papers only.

## 19 Dec 2026: additions for reviewer items (related work, robust/two-stage design, learning baselines)
- Neetu R. R, Ghatak, Srivastava, Bohara, "Cache enabled UAV HetNets: Access-xHaul coverage analysis and optimal
  resource partitioning", IEEE TCCN 10(1):292-307, 2024, doi 10.1109/TCCN.2023.3322985. Read via arXiv 2207.06822
  (tool account of the full text, Secs. II, VI.B, VII). One band split by beta between access (beta B) and xHaul;
  objective: probability of successful content delivery (stochastic geometry); no UAV energy, fleet size or age.
  Optimal beta rises with cache size; densifying UAVs beyond a threshold does not help.
- Rahimi, Ghanbari, Mohajerzadeh, Ahmadi, "3-D UAV small cell base station positioning and resource allocation in
  cellular network: a stochastic optimization approach", IEEE IoT-J 11(6):10951-10963, 2024, doi
  10.1109/JIOT.2023.3329718. Read via the accepted manuscript (White Rose). LoS/NLoS mode uncertain; step one chooses
  the minimum number of UAVs, positions and association; step two fixes that count and assigns channels and altitudes.
  Not described as a two-stage program with recourse.
- Wang, Yi, Liu, Zhang, Wang, Bai, "Cooperative data collection with multiple UAVs for information freshness in the
  IoT", IEEE TCOM 71(5):2740-2755, 2023, doi 10.1109/TCOMM.2023.3255240. Read via arXiv 2303.01381 (preprint). QMIX
  multi-agent DRL over trajectories and sensor scheduling; number of UAVs fixed per scenario; no bandwidth split.
- From abstracts only (not read in full): Zhang et al., IEEE WCL 10(4):780-784, 2021, doi 10.1109/LWC.2020.3043365
  (robust counterpart under a parametric channel-uncertainty set, multi-UAV vehicular); Zheng, Qin, Zhang, Huo, Appl.
  Sci. 15(20):11249, 2025, doi 10.3390/app152011249 (two-stage: depots and UAV fleet sizes, then assignment and
  scheduling, SAA and robust models); Ndiaye, Bergou, El Hammouti, IEEE WCNC 2024, doi
  10.1109/WCNC57260.2024.10571111 (MAPPO for multi-UAV AoI); Wang et al., IEEE IoT-J 9(5):3899-3912, 2022, doi
  10.1109/JIOT.2021.3102185 (TD3 trajectory design with imperfect CSI; not cited in the draft).
All seven DOIs resolved (verify_dois, 19 Dec): titles, authors and years match; none retracted, no notices.

## 25 Dec 2026: is "several ground stations sharing one band and one energy inventory, GS-side age" already published?
Searched: ten web searches and about twenty Crossref queries (UAV + age with multiple base stations / cells / depots / data centers; fleet sizing; drone stations; access-backhaul split across cells; team
allocation in persistent monitoring; multi-fidelity simulation optimisation). RESULT: no paper found that chooses band share, energy share, access-backhaul split and fleet size per ground station for age. Parts exist:
- Deng, Fu, Savaglio, Fortino, "Low-AoI data collection for multi-UAVs-UGVs ... based on workload balancing", Ad Hoc Netw. 174:103844, 2025, doi 10.1016/j.adhoc.2025.103844. PREVIEW ONLY. GMM regions, one ground vehicle each,
  number of UAVs per region by its workload; DRL for age; nothing on band or energy shared between regions in the preview. CLOSEST; its rule is the kind our load-proportional baseline stands for. Must be read in full.
- Huang, Shan, Luo, "SLIM+", IEEE TMC 25(10):17210-17225, 2026, doi 10.1109/TMC.2026.3690854. ABSTRACT ONLY. Placement of ground vehicles + UAV fleet size, minimum deployment cost under deadlines; not age.
- Betti Sorbelli, Ghobadi, Pinotti, ACM TOSN 2025, doi 10.1145/3704810. ABSTRACT. Single/multi-depot, minimum number of UAV tours to collect all data; no age, no radio resources in the abstract.
- Zhan, Hu, Wang et al., IEEE TMC 23(4), 2024, doi 10.1109/TMC.2023.3267656. Read (tool account of the author PDF). ONE UAV, 7 BSs, no inter-cell interference, bandwidth fixed; age against operation time.
- Hao, Kua, Drones 10(10):741, 2026, doi 10.3390/drones10100741. First third of the page read. Multi-cell, UAVs as relays, peak age; number of UAVs an input; no band split between cells or access/backhaul described.
- Zheng et al., Appl. Sci. 2025 (already cited): depots + fleets, delivery logistics.
- Lee et al., survey on age in UAV networks, Drones 10(10):771, 2026, doi 10.3390/drones10100771. Up to character 200000 of 227366: no fleet-sizing method, no band sharing between cells or access/backhaul, energy per UAV and not
  per fleet, no depot placement optimised. Supports the gap; cite it.
- "Peak AoI-Aware Resource Allocation for Non-Uniform Multi-UAV Cooperative Computing Networks", arXiv:2612.26360 (Dec 2026). SNIPPET ONLY (fetch limited twice). Association, spectrum, power, offloading, positions. READ before writing.
- By title only, to read: Zhou, Wei, Leng, ICCT 2024, 10.1109/ICCT62411.2024.10946555 (multi-party, overlapping areas); "Co-deployment of UAV and ground base station for data collection", ICC 2020, 10.1109/ICC40277.2020.9149102;
  "Resource allocation of multiple base stations ... UAV relay networks", Electronics 2023, 10.3390/electronics12194053.
- Robotics: robots allocated to regions by region size exists (two-layer persistent monitoring framework, 2023-24; snippet only).
METHOD IS NOT NEW: ranking designs by a cheap (often queueing) model and simulating few of them is established: MO2TOS / ordinal transformation (Xu, Zhang, Huang et al.; e.g. doi 10.1109/COASE.2016.7743467), multi-fidelity
budget allocation (M/M/1 as the cheap model). The guided search must be presented as an application of it (new part at most: separable structure + dynamic programming) and compared with it. This also applies to
Algorithm 2 of the current draft, which cites none of it: add the reference.

## 25 Dec 2026 (second search, with OpenAlex, Consensus and SciSpace): the several-ground-stations problem again
Searched: 9 OpenAlex searches (6 keyword, 3 meaning-based; the free allowance ran out several times and was waited for), citation lists of Deng 2025, Zhan 2024, Gao 2023 (filtered), Roy 2025
and the MO2TOS paper, 4 Consensus searches (220 results, overlapping), 12 SciSpace searches. Titles screened by hand; abstracts read for the candidates.
Counts worth keeping (OpenAlex, title/abstract/keywords): UAV + age + any of {multi-cell, multiple base stations / ground stations / depots / data centers / sinks / gateways}: 4 works, all looked at. UAV + age + {fleet
size, number of UAVs, minimum number} + {bandwidth, spectrum, energy}: 18 works. UAV + age + {backhaul, bandwidth/spectrum allocation or split}: 34 works.
RESULT: still no paper that chooses band share, energy share, access-backhaul split and fleet size per ground station for age. The absence is from abstracts and titles, not from full texts.
NEW, IMPORTANT FOR THE CURRENT DRAFT (not only for the new problem):
- Roy, Mazumdar, Pamula, "A multi-depot provisioned UAV swarm trajectory optimization scheme ...", Ad Hoc Netw. 178:103974, 2025, doi 10.1016/j.adhoc.2025.103974. PREVIEW ONLY (tool account of the publisher page).
  Particle swarm chooses the number of UAVs, their depots and the hover-point association; ant colony builds routes that lower average age; the abstract says data freshness is preserved at the UAV depots. No bandwidth
  or channel model beyond a range threshold, no energy shared between depots, on the visible page. The count is described as something to REDUCE (cost against coverage), not as the minimiser of age.
  -> Section II of draft 34 says that apart from Gao 2023 fleet size is a parameter, swept, or minimised for deadlines "rather than age". This paper is an exception and must be cited. The note of 13 Dec ("no prior work
  chooses the fleet for GS-side age") is no longer safe as worded; safe wording: no paper found that chooses the fleet to minimise GS-side age when access and backhaul share a band. FULL TEXT NEEDED before submission.
- Geng, Wei, Zhao, Shen, Joung, Sun, "Joint deployment and resource allocation for service provision in multi-UAV-assisted wireless networks", IEEE IoT-J 2024, doi 10.1109/JIOT.2024.3443125. ABSTRACT ONLY. One ground
  BS, in-band wireless backhaul; chooses which UAVs to deploy (deployment cost), locations, association, radio resources; system cost or utility, not age. Closest to "fleet + in-band backhaul"; add to the
  access/backhaul paragraph.
- Huang, Cui, Zhang et al., IEEE Access 2020, doi 10.1109/ACCESS.2020.2986075. ABSTRACT ONLY. One UAV-BS, backhaul and access share the spectrum, bandwidths + power + trajectory, max-min rate. Same paragraph.
- Xu, Zhang, Huang, Chen, Lee, Celik, "MO2TOS", Asia-Pac. J. Oper. Res. 33(3):1650017, 2016, doi 10.1142/S0217595916500172. ABSTRACT ONLY. The journal reference for "rank designs with a cheap model, simulate a few".
  Cite with Algorithm 2.
FOR THE NEW PROBLEM (if taken up):
- Lee, Friderikos, IEEE IoT-J 2023, doi 10.1109/JIOT.2023.3233984. ABSTRACT ONLY. Flying base stations from several macro-BS depots, adjustable cell boundaries, total travel time.
- Chiaraviglio et al., IEEE TMC 2021 (multi-area throughput and energy). Tool account: macro cells divide bandwidth over areas; ground sites with their own energy; fleet given; throughput revenue and energy cost.
- Asghar, Sundaram, Smith, IEEE T-RO 41:236-252, 2025, doi 10.1109/TRO.2024.3502497. ABSTRACT ONLY. Minimum number of robots under revisit-latency limits with one recharging depot; also min-max weighted latency for a fixed
  number. The robotics counterpart of our collection side.
- Chen, Fang, Tian et al., IEEE TVT 2023, doi 10.1109/TVT.2022.3221452. ABSTRACT ONLY. Bandwidth division between devices for age (OFDM). Prior art for any "divide the band for age" rule: a sharing rule between stations must
  be compared with this line of work.
- Lei, Xu, Zhou et al., IEEE TMC 2026, doi 10.1109/TMC.2026.3765591 (= arXiv 2612.26360). ABSTRACT ONLY (full text blocked twice more by the fetch limit). Peak age; topology, spectrum, power, offloading, trajectories. The
  abstract mentions no choice of the number of UAVs and no access/backhaul split.
- Sabzehali et al., IEEE IoT-J 2022, doi 10.1109/JIOT.2022.3184323. ABSTRACT ONLY. Minimum number of UAVs with backhaul connectivity; coverage.
- Badel, M.Sc./thesis, UiT 2026 (NVA). ABSTRACT. Sweeps fleet size for age; diminishing returns beyond 8-10 UAVs.
CLEARED from the earlier to-read list (abstracts now read, none matches): Zhou/Wei/Leng ICCT 2024 (institutions cooperate, trajectories only); Hu et al. ICC 2020 (one aerial + one ground BS, bandwidth split, sensor
energy, not age); Han, Electronics 2023 (several BSs send to one UAV relay, throughput); BigDIA 2026 (charging-aware task allocation); Betti Sorbelli 2025 (minimum number of tours, no age).
STILL UNREAD IN FULL AND NEEDED: Roy 2025, Deng 2025, Geng 2024. DOIs of all papers above checked on Crossref (25 Dec); none retracted. Chiaraviglio 2021 and Badel 2026: DOI not checked.

## SLIM+ read in full (25 Dec 2026; PDF supplied by Harshvir; replaces the "ABSTRACT ONLY" entries above)
Huang, Shan, Luo, "SLIM+: jointly optimizing EIV placement and UAV fleet sizing for deadline-driven tasks", IEEE TMC 25(10):17210-17225, Oct. 2026, doi 10.1109/TMC.2026.3690854.
- Problem: n tasks on a straight route, each served once, all present at time 0 (proof of Lemma 1), each with a hard deadline. Choose the locations of ground vehicles (EIVs, a subset of the task locations), and per route
  segment the number of UAVs and one common speed. Minimise EIV cost + UAV cost (w_u per UAV). Age appears only in their related work; no repeated visits, no age objective.
- Radio: data are acquired by an onboard sensor and offloaded to the nearest EIV at B log2(1 + SNR) (eq. 1), B a fixed 10 MHz per EIV. No access link from ground sensors, so no access/backhaul split. The rate does not
  depend on how many UAVs offload at once, although an EIV may support up to 20 UAVs (eq. 8, Sec. VI-A): no contention. No bandwidth shared between EIVs, no interference.
- Energy: a budget per UAV (eq. 11), not one inventory for the fleet or for several stations.
- Method: outer dynamic program over segment boundaries, F_i = min_j {F_(j-1) + C_(j,i)} (eq. 24); inner fleet-size solver per segment (exact DP, or a 2(2 alpha + 1)-approximation, Theorem 3). The outer recursion
  works because the segments are independent and their costs add. O(n^4) times the number of speeds (Theorem 4).
- Results: total cost, simulation; route case study from Shenzhen bus stops and traffic lights. Do not quote "21.9%" without care: the abstract says "an average of", Sec. VI-B.3 and the conclusion say "up to".
- Inconsistency noticed: hover energy counts acquisition time only in eq. (9), but the whole service time (acquisition + offloading + processing) in eq. (12). Conservative, not our concern.
CONSEQUENCES
1. Not a match for the several-stations problem and no threat to draft 34: no age, no shared band, no shared energy. It supports Section II's sentence that fleets are minimised for deadlines: add it there next to ghdiri2020, xu2022.
2. Its structure (outer DP over ground stations, inner solver per station) is the same as that of our guided search: "a two-layer dynamic programme" cannot be claimed as new. What differs in our problem: the shares of one
   band and one energy inventory tie the stations together, so the DP must carry the remaining band and energy as state; with interference between stations the costs no longer add even given the shares.
3. If station LOCATIONS become a decision, this paper is the main comparison (it claims the first joint optimisation of vehicle placement and fleet size); keep locations given unless that is wanted.
4. Its cost model (linear price per UAV) agrees with the price chi of prop:buy.
Found through its reference list: Zhao, Xiao, Yao, Wang, Lee, Quek, "Up-downlink AoI-driven multi-source data collection in UAV-assisted WSNs", IEEE TWC 24(2):1178-1192, 2025, doi 10.1109/TWC.2024.3506121. ABSTRACT ONLY. One UAV
carries sensor data to a data center, which sends results to users; age at the users. Not in draft 34; belongs in the destination-age paragraph (same journal as our target).

## Geng et al. read in full (25 Dec 2026; PDF supplied by Harshvir; replaces the "ABSTRACT ONLY" entry above)
Geng, Wei, Zhao, Shen, Joung, Sun, "Joint deployment and resource allocation for service provision in multi-UAV-assisted wireless networks", IEEE IoT-J 11(22):37269-37286, Nov. 2024, doi 10.1109/JIOT.2024.3443125.
- Problem: one ground BS with 64 antennas, downlink to users through hovering UAVs. Chooses which of at most J UAVs are switched on, their 3-D positions, user association, transmit powers and each user's bandwidth fraction.
  Two objectives: transmit power + lambda_1 x number of UAVs under rate requirements (eq. 5), or sum rate - lambda_4 x number of UAVs (eq. 32). No age, no moving UAVs, no propulsion energy or battery.
- THE SPLIT IS NOT OPTIMISED. One band B, share beta to backhaul and 1 - beta to access (Sec. II-A; the opposite of our convention), but beta is not among the variables of (5) or (32) and is fixed at 0.5 (Table II).
- Backhaul: zero-forcing to all active UAVs over the whole share beta B, gain (N_T + 1)/(number of active UAVs) - 1 (eqs. 1-2), so it falls with the fleet; a capacity constraint, no queue, no delay. Access: all UAVs reuse the
  access band, with interference between them at the users (eq. 3).
- Method: block coordinate descent + successive convex approximation, stationary point only. Their claim: no earlier solution of the joint deployment and resource problem with fleet cost and backhaul limits.
CONSEQUENCES
1. No threat to draft 34. It supports the claim: fleet size and in-band backhaul are chosen together there, but with the split fixed at one half and without age. Safe sentence for Section II: "Geng et al. choose the number,
   positions and powers of hovering UAVs under an in-band backhaul with a fixed equal split, for cost or sum rate."
2. Not a match for the several-stations problem: one BS, no shared energy. Its access reuse with interference is a precedent for the interference model, so reuse with interference is not new by itself.
Found through its reference list (ABSTRACT start only / as described by Geng): Hu, Wang, Chen, Cui, Chen, IEEE IoT-J 9(6):4291-4302, 2022, doi 10.1109/JIOT.2021.3103892: ONE UAV, UPLINK relaying, altitude, power and the bandwidth between
backhaul and access, throughput. Same link direction as ours: add to the access/backhaul paragraph. Qiu, Wei, Yuan, Feng, Zhang, IEEE TCOM 68(9):5864-5877, 2020, doi 10.1109/TCOMM.2020.3001136: several UAV base stations,
limited backhaul, throughput with fairness: optional.

## Prior art of the log-priced design method (25 Dec 2026; abstracts only unless stated; must be cited)
- Queue price = infinitesimal perturbation analysis. Xiao, Wu, Lun, "Dynamic bandwidth allocation using infinitesimal perturbation analysis", INFOCOM 1994, doi 10.1109/infcom.1994.337596: derivatives from one sample path used to share bandwidth.
  Cassandras, Lin, Ding, "An optimal control approach to the multi-agent persistent monitoring problem", IEEE TAC 2013 (online 2012), doi 10.1109/tac.2012.2225539: the same tool for agents that revisit places.
- Using each station's own output instead of the sum: grey-box Bayesian optimisation; Astudillo, Frazier, "Thinking inside the box: a tutorial on grey-box Bayesian optimization", WSC 2021, doi 10.1109/wsc52266.2021.9715343. Closest general family; needed
  as an experimental competitor, not only as a citation.
- Ranking many designs with a cheap model, then simulating few: MO2TOS, Xu et al. 2016, doi 10.1142/S0217595916500172.
- Reuse of the band by access or backhaul with interference: Nikooroo 2023, Fouda 2019, Nguyen 2022/2024, Geng 2024 (above). Reuse is not a claim.
WHAT NO SEARCH HAS FOUND (abstract-level, so absence is not proven): (1) energy and access prices of the age read from the shares of touring, hovering and commuting time; (2) the value of EVERY change of a reused access/backhaul map from one log with
interference; (3) combining station settings from different logs in this way for UAV fleets that share band and energy.
Searches added today on OpenAlex: "perturbation analysis / sensitivity analysis / gradient estimation" AND "age of information": 9 hits, none on UAV design from a log. Semantic search on prices of age from a flight log: nothing on the method. A third
(several stations, reuse, shared energy, surrogate per cell) did not run: the daily budget was used up. New to look at: Yu, Lee, "Optimized multi-UAV data collection method for IoT considering age of information and energy constraints", Computer Networks 2026,
doi 10.1016/j.comnet.2026.112538 (title only); Zhan et al., IEEE TMC 2023, doi 10.1109/tmc.2023.3267656 (one sensing UAV over a multi-cell network, age against operation time; abstract start only).

## Roy et al. and Deng et al. read in full (25 Dec 2026; PDFs supplied by Harshvir; replace the two "PREVIEW ONLY" entries above)
Roy, Mazumdar, Pamula, "A multi-depot provisioned UAV swarm trajectory optimization scheme for collaborative data acquisition in a large-scale IoT environment", Ad Hoc Netw. 178:103974, 2025, doi 10.1016/j.adhoc.2025.103974.
- Objective: P2 (eq. 12a) minimises total flight distance; the swarm's fitness (eqs. 15, 17, 18) weighs the number of UAVs, residual energy, collected data and unserved hover points. AGE IS NOT IN THE OBJECTIVE. It is computed afterwards (Lemma 1, Fig. 8):
  mean age of one round's data at the moment each UAV returns, not a time average over repeated rounds.
- Exactly one UAV per depot (eq. 12b): the number of UAVs IS the number of depots. No fleet per station. Depot places are chosen (ours are given).
- Energy: capacity per UAV (12g), nothing shared between depots. Radio: fixed 200 kbit/s per sensor, orthogonal FDMA; no band shared, no interference, no backhaul; data are offloaded at the depot (constant time).
- Method: distributed choice of hover points, variable-dimensional particle swarm, ant colony. 400 sensors, 1.5 x 1.5 km.
CORRECTION of our earlier note: the paper is NOT an exception to "fleet size is ... minimised ... rather than age"; it minimises the count for cost and coverage. Draft 34's sentence stays true if "deadlines" becomes "deadlines or coverage", with this citation.
Their claim that no earlier study optimises the number of UAVs is wrong (Ghdiri 2020, Xu 2022, Gao 2023); do not repeat it.
Deng, Fu, Savaglio, Fortino, "Low-AoI data collection for multi-UAVs-UGVs assisted large-scale IoT systems based on workload balancing", Ad Hoc Netw. 174:103844, 2025, doi 10.1016/j.adhoc.2025.103844.
- P1 (eq. 8) minimises average age over the TRAJECTORIES of ground vehicles and UAVs. The totals N and M are given (swept in Fig. 10). The N UAVs are divided over the M regions by Algorithm 2 so that each UAV has about ceil(sensors/N) sensors: a
  workload rule, not an age optimisation.
- Age at the ground vehicle (upload when the UAV lands on it): a base-side age. The vehicle's own link to the user is not modelled. The bases move; ours are fixed.
- Radio: B = 1 MHz for every link, no sharing between links, no interference, no relaying in flight, so no access/backhaul split. Energy: threshold per UAV, nothing shared between regions. Each subnet is collected once.
- Method: Gaussian mixture regions, workload rule, multi-agent reinforcement learning (MADDPG). 240 sensors, 10 x 10 km, up to 4 vehicles and 6 UAVs.
CONSEQUENCES FOR THE SEVERAL-STATIONS PROBLEM
1. Neither is a match: no reused band, no split, no interference, no common energy inventory, no fleet per station chosen for age. The two closest unread papers are now cleared.
2. NOT claimable: several bases with age at the base; dividing UAVs over several bases (Deng does both). Claimable, as far as searched: band map with reuse, energy shares and fleets per station chosen together for age at the stations.
3. Deng's rule is a published counterpart of our load-proportional baselines: cite it there.
4. Tested, POST HOC (check_workload_rule.py/.txt, the 96 settings of tests 26 and 27; whole band at every station, equal energy per UAV; total fleet and split TUNED in favour of the rule; not their trajectories or moving vehicles): ours at 40 runs -21.3 mean,
   -18.1 median, better in 93 of 96, worst +0.6; where the rule serves every sensor (84 of 96) -18.0 / -17.0. The rule is weaker than our reference (better of C and C2) by 6.8 on average, but better than it in 24 of 96, so it belongs in the next
   registered reference set.
5. With the rule added to the reference (best of C, C2 and the rule, setting by setting, 96 settings, post hoc): ours -13.6 mean / -9.8 median, against -14.5 / -12.2 without it; 200 kHz -21.6 / -18.9, 1 MHz -5.5 / -2.5; worse by more than 1 in 3 of 96.
   Use this as the more careful headline until a registered test has the rule in its reference.

## Staggered band use, optimisation packages, ns-3 (26 Dec 2026)
- Sanguinetti, Moustakas, Debbah, "Interference management in 5G reverse TDD HetNets with wireless backhaul: a large system analysis", IEEE JSAC 33(6), 2015, doi 10.1109/JSAC.2015.2416991; Wang, Hossain, Bhargava, "Joint downlink cell association and bandwidth allocation for
  wireless backhauling in two-tier HetNets with large-scale antenna arrays", IEEE TWC 15(5), 2016, doi 10.1109/TWC.2016.2519401. ABSTRACTS ONLY. Reverse time-division duplexing: access of one tier while the other uses its backhaul. This is the principle of our staggered maps:
  CITE IT, NEVER CLAIM IT. Claimable, as far as searched: its worth for age, the prediction from one aligned run, and what a design gains beyond it.
- Competitors and tools cited: BoTorch (Balandat 2020), Optuna (Akiba 2019), SMAC3 (Lindauer 2022), ns-3 (Riley and Henderson 2010), shadowing correlation (Gudmundson 1991), measured sensors of Los Angeles (Li 2018).
- SLIM+ (doi 10.1109/TMC.2026.3690854): authors Jianping Huang, Feng Shan, Junzhou Luo (record looked up 26 Dec).

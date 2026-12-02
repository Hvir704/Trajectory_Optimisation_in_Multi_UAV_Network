# Communication-model assumptions for the TWC paper, with the evidence that bounds each (2 Dec 2026)

Draft paragraphs for the system-model and discussion sections. Each states the assumption, why it is reasonable, and
the probe or test that measures what it costs. File names are on branch twc-explore, folder twc/.

1. Access link at a fixed rate per UAV, no contention between UAVs. During a hover the UAV receives from one sensor
at C1(beta) = beta W_t log2(1 + g_a / (beta W_t)), the whole access share, with full frequency reuse across UAVs. At
kilometre UAV spacing co-channel interference arrives about 30 dB below the wanted signal: simulated age with full
reuse is within 0.4% of the interference-free value at 20 dB and 10% at 40 dB, and every orthogonal sharing scheme is
worse (J ratio 1.45-2.10; probe 6, analyse_probe6.txt). Interference binds only above 200 m altitude with SNR >= 30 dB.

2. Average path loss, no fading on either link. Small-scale fading at the hover geometry changes the rate level, not
the optimum: ergodic/AWGN capacity 0.98-0.99 for Rician K >= 10 dB, at most 1% beyond the level effect on hover load
(probe 5a, probe_fading.txt). Log-normal shadowing on the backhaul (Gudmundson, 50 m decorrelation, sigma 4-8 dB)
moves the delivered-age optimum in 0% / 11% of instances and costs at most 1.4% if ignored (probe 8,
analyse_probe8.txt). Per-sensor shadowing on the access link matters only under orthogonal sharing (probe 5b).
Backhaul path loss: free space with a 10 m mast or Al-Hourani average excess loss (suburban, urban, dense urban);
results agree across environments to 0.1-0.5 points (tests 5-8).

3. Equal-share FDMA on the backhaul with full power per share. All UAVs with queued data share W_b equally at one
receiver. Giving the whole band to one UAV (max-age or best-channel) is 4-17% worse (power pooling; analyse_sched.txt);
age-weighted or sum-rate-maximising share allocation is not better than equal share (+0.1% to +5.7%;
sched_concurrent_probe.txt; 6 traces only).

4. Frequency-division between access and backhaul at the UAV. A UAV can receive from a sensor on the access share and
transmit to the GS on the backhaul share at the same time (two disjoint sub-bands). A half-duplex radio would add a
time-sharing constraint; not modelled, to be stated as a limit.

5. Communication energy is not charged to the inventory. Backhaul transmit power of the order of 1 W against 300-400 W
propulsion: below 0.5% of the energy budget. The split therefore does not change endurance, only hover time (through
C1) and delivery delay.

6. Backhaul-unaware planners. C4, cluster patrol and SA plan with the access rate only; the backhaul is
post-processed from the flight trace (delivery.py). The planners' flight is therefore unchanged by the split except
through the access rate. A backhaul-aware planner (e.g. hovering closer to the GS before transmitting) could do
better; not studied.

7. No MAC or protocol overhead; data in chunks equal to a visit's backlog; FIFO per UAV; whatever is queued at landing
is delivered at landing. Overheads would scale both links' rates and enter as a level change of g_a and g_b, which
probe 9 and tests 7-8 span over three decades.

8. Model accuracy of the delay used by the rule (finite-horizon RBM, delay_rbm.py): log-correlation 0.85 with the
simulated delivery penalty, median model/simulation 1.11 (test 4 data, figs/F4_delay_model). Where the penalty is
small the model often overpredicts it by up to about 30x (it expects a territory to saturate that the simulation does
not); there the penalty barely affects the choice of split.

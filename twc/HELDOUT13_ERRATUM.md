# Erratum to HELDOUT13_DELIVERY.md (written 6 Dec 2026, after the run; the protocol itself is left unchanged)

The protocol's Design section says "1440 instance-configs per planner". The registered design (heldout13_delivery.py,
unchanged) gives 3 inventories x 5 seeds x 3 g_a x 2 W_t x 4 g_b x 2 backhaul models = 720 per planner, which is what
the score file and the independent recompute report. The count in the text was a miscount when the protocol was
written; the design, the code, the seeds and the verdict bars are as registered. No edge extension was triggered
(22230 simulations, the base count).

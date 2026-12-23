# Test 24: erratum (23 Dec 2026, during the runs, before any scoring)
The cloud machine stopped after 60 minutes with 2052 of 14364 jobs of part u1 done. On restart the registered runner's resume step (heldout22_effrate.repair, written for
one seed per file) identified jobs without the seed, took the two seeds of u1 for duplicate rows and dropped all 2052. The jobs are deterministic (their
random streams are seeded from the job), so they are run again; nothing had been scored or looked at. heldout24_upper.py is registered and stays unchanged. The runs are launched
by heldout24_launch.py, which identifies jobs with the seed and calls the same job list and run_all. Verdicts, bars, seeds and grids are unchanged.

Second change to the launcher, same day: the cloud machine had become about half as fast (7.6 s per job against 3.5 s before), so the launcher replaces the C4 planner's scalar surrogate loop
(cyclic_sched.Ctx.uav_J) in its own process by a C version with the same IEEE operations in the same order (fast_uavj.c/.py). Test (fast_uavj.txt): 72934 surrogate evaluations
and 60 whole jobs of tests 23 and 24, compared bit for bit with the Python code and the stored rows, no difference. cyclic_sched.py is unchanged. The first jobs of the file ran with the Python loop.
Third change, same day: the time loop of channel_params.relay_fade likewise runs in C (fast_relay.c/.py; test fast_relay.txt: 344 backhaul runs with 419000 deliveries and 100 whole jobs
of test 23, no difference). channel_params.py is unchanged.

# Test 24: erratum (23 Dec 2026, during the runs, before any scoring)
The cloud machine stopped after 60 minutes with 2052 of 14364 jobs of part u1 done. On restart the registered runner's resume step (heldout22_effrate.repair, written for
one seed per file) identified jobs without the seed, took the two seeds of u1 for duplicate rows and dropped all 2052. The jobs are deterministic (their
random streams are seeded from the job), so they are run again; nothing had been scored or looked at. heldout24_upper.py is registered and stays unchanged. The runs are launched
by heldout24_launch.py, which identifies jobs with the seed and calls the same job list and run_all. Verdicts, bars, seeds and grids are unchanged.

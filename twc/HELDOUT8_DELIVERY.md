# TWC held-out test 8: split rule v2 on a measured layout (Chicago Array of Things)

Registered 2026-12-02 (IST) on branch twc-explore before any simulation on these seeds. Exploratory (TWC/TCOM work),
not part of the TVT paper. To be run on the Ryzen (22 processes; jobs take 1-3 s; about 30-45 min).

## Question
Tests 3-7 used three synthetic layout families on a 12.6 km field. Does test 7's result hold on the measured layout
the TVT paper uses (93 Array of Things nodes, Chicago; field side 41.1 km, depot at the centre, r_max 20.1 km,
median depot distance 7.9 km)? No delivery-age development was done on this layout: this is a pure transfer test of
the frozen split rule v2 (twc/split_rule_v2.py) with test 7's verdicts and bars.

## Code changes needed for the layout (no behaviour change elsewhere)
- dyn_env.py: the main chat's real-layout loader (layout "real:<name>", positions from layouts/<name>.csv; commit
  347c38f on branch tvt) merged with the TWC trace code (three-way merge, no conflict). check_sim.py passes; two
  registered test-7 jobs (cyc paper M100 K4 s181; cluster patrol ring M200 K6 s183) re-run bit-identical on all 10
  output rows each.
- layouts/chicago_aot.csv/.json: copied unchanged from branch tvt.
- twc/delivery_runner_real.py: delivery_runner.py with the field side read from the layout's JSON (delivery_runner.py
  itself unchanged).

## Design
- Inventories: the TVT test's rule E_k = (k + 0.5)(2 Pf r_max + v Ph B/R)/(v (1 - rho)), k = 4, 8, 16: 3.46, 6.53,
  12.67 MJ (collection-age optimum at 2 Mb/s in the TVT test: about 4, 8, 16 UAVs).
- K grids: 1-9; 2-13; 6-20, 22, 24, 26. Registered edge extension as tests 4-7 (at most twice).
- Planners C4 (cyc), cluster patrol; W_t {200 kHz, 1 MHz}; beta {0.1, 0.2, 0.35, 0.5, 0.7, 0.9}; g_a {1e7, 1e8, 1e9};
  g_b at 1 km {1e7, 1e8, 1e9, 1e10}; backhaul free space and urban. 12870 simulations (33 access rates).
- Seeds 186-190: in no CSV blob of any branch (scan 2 Dec); the main chat used 100-107 on this layout.
- Instance-configs per planner: 3 inventories x 5 seeds x 3 g_a x 2 W_t x 4 g_b x 2 environments = 720.

## Primary verdicts (as test 7; per planner, pooled)
V1 rule mean regret <= 3%; V2 mean(fixed 0.5 - rule) >= 2.0 points; V3 mean(fixed 0.7 - rule) >= 0.5 points; V4 rule
maximum below both fixed maxima; V5 TVT-style (beta = 0.9) mean regret >= 10%; V6 separability <= 2%. 12 verdicts.

## Pilot before registration (stated so the outcome is not read as a surprise)
Smoke test of the pipeline on seed 100 (used by the main chat on this layout), cluster patrol, E = 3.46 MJ, K 2-6,
g_a 1e9, W_t 1 MHz, g_b {1e8, 1e10}, both environments (4 instance-configs): rule +0.2%, fixed 0.5 +0.3%, fixed 0.7
+0.2%, TVT-style +6.3%. The layout is sparse (93 sensors over 41 km; offered load 465 kb/s), so the split may matter
less than on the synthetic fields and V2-V5 may fail. The bars are kept at test 7's values; a failure would mark a
scope limit of the result, which the paper would have to state.

## Manifest (sha256, LF as committed)
| file | sha256 |
|---|---|
| twc/heldout8_delivery.py | 373f5c0e262b3e02530a6339a2bf2f76cd3cc4e16f8462dffcb72e664f3315e4 |
| twc/delivery_runner_real.py | 9c04f4132633a4dd7327e6490b12c49a2949c4fd372a47dfb64936ebbc1a5fde |
| twc/split_rule_v2.py | f954f04ca6e159dcc33d3bf22ac01b3b6a46a9a179949b6357267d7dccd3a622 |
| twc/delay_rbm.py | 4c3d2298ee30b7dd35564925cd4c8e168c6e32be3755cd073cce138165e03e7a |
| twc/delivery_runner.py | 8f291918c46eedec02058125f0e49544f4570d529f08578eaff5d3ce819f7d2d |
| twc/delivery.py | 98f0b66e18a662476c4cbb8f06d0ee171267d9e6f49700e40be8e7faf315a7e3 |
| twc/theory_v35.py | f4afa8023fff8f2600c21367a1ee46b824fbb57035f6e44938c3339bd4b0c2a5 |
| theory_v3.py | 4d566cf640297d6eb1a4990ecfb6a8ebc20a42e00005c0bb99e5108de99bb907 |
| dyn_env.py | a84434d250b60642b053c68e02090b540914bc781e24ae6458738013bb6512e2 |
| run_grid.py | 6d6b9c0b378150418bff33a058105174d21f9349d16c7b07cbccb8624191d62d |
| cyclic_sched.py | c398c660333c654835165a4ee11b098ac61b2cd6d9fe4b979ded9c3f91e6e6f4 |
| rr_planner.py | 4ab4272c7216a5a078c27cf2e55da5b6d874a4dccbbeeadcc76d238ce975c0eb |
| layouts/chicago_aot.csv | b81e121e3bea977d0331da1fb09731c2fea52c25f4b55107b6ab99a390547c75 |
| layouts/chicago_aot.json | 0df2760b8264f9406dcdb04e3ec109e130451c8da2c1167e672d2fe22f2a968b |

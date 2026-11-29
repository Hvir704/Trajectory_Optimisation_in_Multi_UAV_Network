# Raw results of the registered held-out tests of theory v3

| file | test | registered with |
|---|---|---|
| `heldout_v3.csv` | test 1 (seeds 13-20; SA, tour, C4) | predictions sha256 4c77e53e... (project log only) |
| `heldout_v3_h24.csv` | test 1, H5 (24 h horizon) | predictions sha256 eb955eb0... (project log only) |
| `heldout2_v3.csv` | test 2 (seeds 21-40; SA, tour, C4, cluster patrol) | manifest 9497b1f4..., commit abac195 |
| `heldout3_v3.csv` | test 3 (seeds 41, 43-49; SA, tour) | manifest 275e503a..., commit 93a3f6e |
| `heldout4_v3.csv` | test 4 (seeds 50-57; SA, tour, C4, cluster patrol) | manifest 4c09326f..., commit 48c72ce |
| `heldout5_real.csv` | test 5 (measured layout chicago_aot, seeds 100-107; SA, tour, C4, cluster patrol) | manifest 71754ee5..., commit 592743f |
| `heldout6_v35.csv` | test 6 (theory v3.5; seeds 130-137; SA, tour, C4, cluster patrol) | manifest 5e79a15c..., commit 592743f |

The `.txt` files are each test's evaluation output as produced on the Ryzen (test 1: the registered evaluation and the
post-registration analyses; tests 2-4: `heldoutN_v3.py evaluate`). Every number was recomputed independently
(`verify_heldout3.py`, `verify_heldout4.py`, `verify_heldout56.py`, and two external reviews: THEORY_V3.md header).
Tests 5 and 6: THEORY_V3.md sections 15.6-15.8.

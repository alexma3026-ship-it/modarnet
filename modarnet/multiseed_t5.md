# Table 5 BarBeR 4-Fold Multi-Seed On-Board INT8 Summary (n = 3, seeds 0, 1, 2)

| Model | Fold A (1,988) | Fold B (1,925) | Fold C (2,121) | Fold D (2,128) | 4-Fold Total (8,162) | NPU med / P90 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| ECBSR-M4C16 | 926.7 ± 20.8 | 896.7 ± 6.8 | 959.7 ± 15.5 | 933.0 ± 19.9 | 3716.0 ± 22.1 | 3.10--3.15 / 3.14--3.18 |
| ModARNet (ours) | 963.3 ± 5.5 | 925.0 ± 12.8 | 990.3 ± 14.1 | 969.7 ± 4.7 | 3848.3 ± 22.0 | 7.18--7.78 / 7.22--7.82 |

## Per-Seed 4-Fold Totals & Paired Comparisons (ModARNet - ECBSR-M4C16)
- ModARNet totals (seeds 0, 1, 2): `[3859, 3863, 3823]`
- ECBSR-M4C16 totals (seeds 0, 1, 2): `[3741, 3708, 3699]`
- Paired total diffs (seeds 0, 1, 2): `[118, 155, 124]` (mean ± std = **132.3 ± 19.9**)
- Fold-by-seed paired wins: **11 / 12** positive

| Fold | Seed 0 (ours / ecbsr / diff) | Seed 1 (ours / ecbsr / diff) | Seed 2 (ours / ecbsr / diff) |
| --- | --- | --- | --- |
| Fold A | 966 / 950 (+16) | 967 / 920 (+47) | 957 / 910 (+47) |
| Fold B | 922 / 899 (+23) | 939 / 889 (+50) | 914 / 902 (+12) |
| Fold C | 1005 / 947 (+58) | 989 / 955 (+34) | 977 / 977 (+0) |
| Fold D | 966 / 945 (+21) | 968 / 944 (+24) | 975 / 910 (+65) |

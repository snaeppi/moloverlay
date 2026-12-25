# Stage 3 idle-GPU audit and Track B throughput, Apple M4 Pro, 2026-12-19

Idle-GPU regression audit, Stage 2 and Stage 3 kernel A/B comparisons, Track B and `screen` throughput baselines, multi-query chunk-size tuning, and Metal startup profiling on Apple M4 Pro (macOS 27.3, Python 3.13.12, NumPy 2.5.5, RDKit 2026.09.2). [Track B and screen JSON](2026-12-19-track-b-m4pro.json)

## Regression audit against pre-Track B `f707217`

Seven alternating rounds over prepared NCI inputs compare four Release builds installed in separate target directories (`539,640` pairs for batch modes, `44,970` pairs for single-query overlay, `0` errors across all runs).

| Workload | `f707217` (pre-Track B) | `fdd89e4` (pre-Stage 2) | `872447f` (Stage 2) | `7ae5299` (Stage 3) | `7ae5299` vs `f707217` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-query overlay (`44,970` pairs) | 82.58 ms [80.87, 83.45] | 94.34 ms [91.85, 94.64] | 82.76 ms [81.94, 83.73] | 81.45 ms [80.90, 83.10] | -1.36% |
| Batch with transforms (`539,640` pairs) | 930.25 ms [927.96, 935.01] | 1050.79 ms [1049.23, 1052.70] | 934.91 ms [932.24, 936.68] | 916.96 ms [913.33, 919.64] | -1.43% |
| Batch scores only (`539,640` pairs) | 924.94 ms [919.94, 990.66] | 1043.28 ms [1041.33, 1112.36] | 929.37 ms [925.16, 955.80] | 913.93 ms [909.80, 936.66] | -1.19% |
| Joint `opt_param=0.5` (`539,640` pairs) | 943.65 ms [941.93, 945.47] | 1110.18 ms [1109.16, 1112.04] | 951.72 ms [950.66, 953.01] | 941.65 ms [937.75, 942.73] | -0.21% |
| Fixed-pose batch (`539,640` pairs) | 5.44 ms [5.40, 7.69] | 7.19 ms [7.11, 9.68] | 5.46 ms [5.38, 5.54] | 5.40 ms [5.30, 5.48] | -0.77% |

Track B runtime checks regressed default batch overlay by 12.8% to 17.6% and fixed-pose scoring by 32.2% in `fdd89e4`. Stage 2's six Metal function constants recovered nearly all of that cost in `872447f`, leaving a 0.48% gap on `scores-only` and a 0.86% gap on `joint`. Adding `kCustomStarts` and `kJointColor` function constants plus direct `a.w == b.w` default color matching in `7ae5299` closed both gaps and beat `f707217` on every default workload.

## Isolated kernel optimization A/B tests

Each Stage 2 and Stage 3 kernel change was isolated in seven alternating rounds with zero errors.

| Optimization | Control (ms, median [min, max]) | Treatment (ms, median [min, max]) | Change | Decision |
| --- | ---: | ---: | ---: | --- |
| Stage 2 function constants (`scores-only`, 539,640 pairs) | 1101.33 [1099.21, 1105.70] | 927.70 [925.70, 929.75] | -15.8% (1.19x) | Keep |
| Stage 2 function constants (`joint`, 539,640 pairs) | 1151.41 [1147.25, 1152.68] | 952.97 [952.79, 954.93] | -17.2% (1.21x) | Keep |
| Stage 2 function constants (`fixed`, 539,640 pairs) | 6.17 [6.09, 8.64] | 5.38 [5.15, 5.65] | -12.9% (1.15x) | Keep |
| Stage 2 function constants (`weighted-color`, 539,640 pairs) | 1493.18 [1490.83, 1495.20] | 1250.69 [1247.89, 1251.86] | -16.2% (1.19x) | Keep |
| Stage 2 function constants (`color-grad`, 539,640 pairs) | 1714.14 [1711.09, 1716.84] | 1326.10 [1323.94, 1400.66] | -22.6% (1.29x) | Keep |
| Stage 2 function constants (`exclusions`, 179,880 pairs) | 1268.63 [1266.28, 1274.00] | 1149.38 [1148.36, 1152.34] | -9.4% (1.10x) | Keep |
| Stage 2 function constants (`exact`, 539,640 pairs) | 1107.69 [1106.18, 1112.57] | 867.36 [863.17, 967.44] | -21.7% (1.28x) | Keep |
| Stage 2 exclusion lane splitting (`exclusions`, 179,880 pairs) | 1824.41 [1822.86, 1825.94] | 1149.38 [1148.36, 1152.34] | -37.0% (1.59x) | Keep |
| Stage 2 partial start dispatch (`starts-atoms`, 2,000 pairs) | 61.70 [60.52, 66.39] | 57.21 [54.94, 58.43] | -7.3% (1.08x) | Keep |
| Stage 2 GPU ESP transforms (`esp`, 5,000 fits) | 11.72 [11.04, 14.69] | 3.41 [3.03, 5.44] | -70.9% (3.44x) | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`scores-only`) | 927.70 [925.70, 929.75] | 908.93 [908.22, 913.60] | -2.0% | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`color-grad`) | 1326.10 [1323.94, 1400.66] | 1270.26 [1265.64, 1296.19] | -4.2% | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`weighted-color`) | 1250.69 [1247.89, 1251.86] | 1227.83 [1225.95, 1231.38] | -1.8% | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`exact`) | 867.36 [863.17, 967.44] | 852.94 [851.57, 857.90] | -1.7% | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`exclusions`) | 1149.38 [1148.36, 1152.34] | 1141.10 [1139.25, 1141.77] | -0.7% | Keep |
| Stage 3 `kCustomStarts` + `kJointColor` + `a.w == b.w` (`starts-atoms`) | 56.86 [55.94, 62.87] | 55.50 [53.36, 57.40] | -2.4% | Keep |

Every Stage 3 specialization run matched `872447f` score checksums bit for bit (`0.00e+00` maximum relative difference across all seven modes). Removing the duplicated unit-weight pair helper (`accumulate_gradient_unit`) matched the full prototype within run-to-run noise (`908.3 ms` vs `909.7 ms` on `scores-only`, `916.7 ms` vs `915.7 ms` on `joint`), so the shipped commit `7ae5299` omits that duplication.

## Track B and `screen` baselines on `7ae5299`

Seven rounds on `7ae5299` (`benchmarks/results/2026-12-19-track-b-m4pro.json`, 0 errors).

| Case | Work items | Median time (ms) | Range (ms) | Median throughput |
| --- | ---: | ---: | ---: | ---: |
| `scores-only` (default PubChem batch) | 539,640 pairs | 908.03 | 906.13 to 1005.95 | 594,299 pairs/s |
| `joint` (`opt_param=0.5`) | 539,640 pairs | 938.67 | 936.83 to 942.22 | 574,897 pairs/s |
| `weighted-color` (Mills-Dean, `opt_param=0.5`) | 539,640 pairs | 1225.45 | 1223.37 to 1227.10 | 440,361 pairs/s |
| `color-grad` (`opt_param=0.5`, `color_gradient=True`) | 539,640 pairs | 1267.12 | 1264.85 to 1269.83 | 425,878 pairs/s |
| `exclusions` (128 receptor Gaussians, `clash_weight=0.5`) | 179,880 pairs | 1138.64 | 1137.32 to 1140.01 | 157,978 pairs/s |
| `starts-atoms` (fragment starts on query atoms) | 2,000 pairs | 55.82 | 53.82 to 61.65 | 35,830 pairs/s |
| `starts-features` (fragment starts on query features) | 2,000 pairs | 28.07 | 26.46 to 28.96 | 71,249 pairs/s |
| `exact` (`gaussian="exact"`) | 539,640 pairs | 849.89 | 848.72 to 850.83 | 634,954 pairs/s |
| `esp` (`electrostatic_score` with GPU transforms) | 5,000 fits | 3.22 | 3.11 to 4.30 | 1,553,297 fits/s |
| `screen-64k` (`chunk_size=65,536`, 1 query, 1.06M confs) | 1,064,290 pairs | 1307.53 | 1303.02 to 1313.62 | 813,970 pairs/s |
| `screen-256k` (`chunk_size=262,144`, default) | 1,064,290 pairs | 1296.62 | 1292.68 to 1352.65 | 820,819 pairs/s |
| `screen-1m` (`chunk_size=1,048,576`) | 1,064,290 pairs | 1335.14 | 1301.14 to 1364.90 | 797,139 pairs/s |

Exact Gaussian mode runs 6.8% faster than default PubChem mode because `exp(-gamma * d2)` avoids the four-term `pubchem_exp` polynomial and distance cutoff select.

## Multi-query `screen` chunk-size tuning

An interleaved sweep varied `chunk_size` from `65,536` to `2,097,152` pairs across single-query (`Q=1`) and multi-query (`Q=3`, `Q=10`, `Q=32`) workloads with `fusion="max"` and `fusion="rrf"` (all hit lists matched `chunk_size=262,144` identically).

| Workload | `65,536` | `131,072` | `262,144` (default) | `524,288` | `1,048,576` | `2,097,152` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q=1`, 1.06M confs (`max`, 5 rounds) | 1337.9 ms | 1332.7 ms | 1328.0 ms | 1328.2 ms | 1368.6 ms | 1346.5 ms |
| `Q=3`, 1.06M confs (`max`, 5 rounds) | 5536.4 ms | 5598.6 ms | 5556.6 ms | 5702.4 ms | 5567.2 ms | 5578.8 ms |
| `Q=10`, 180k confs (`max`, 5 rounds) | 3538.5 ms | 3535.9 ms | 3517.0 ms | 3512.1 ms | 3512.6 ms | 3515.6 ms |
| `Q=10`, 180k confs (`rrf`, 5 rounds) | 3612.9 ms | 3548.4 ms | 3535.5 ms | 3546.9 ms | 3545.8 ms | 3545.8 ms |
| `Q=32`, 180k confs (`max`, 3 rounds) | 10479.8 ms | 10501.2 ms | 10442.8 ms | 10690.9 ms | 10381.0 ms | 10353.4 ms |

GPU overlay ALU throughput bounds every workload once `chunk_size` reaches `262,144`. Keeping `_DEFAULT_CHUNK_SIZE = 262_144` beats `65,536` on `Q=1` (`-0.7%`), `Q=10 max` (`-0.6%`), `Q=10 rrf` (`-2.1%`), and `Q=32 max` (`-0.4%`) (while `65,536` was `0.4%` faster on `Q=3 max` and `1M`/`2M` were `0.6%` to `0.9%` faster on `Q=32 max`), avoids the `Q=1` regression at `1M` (`+3.1%`) and `2M` (`+1.4%`) where a single dispatch loses CPU/GPU double-buffering overlap, and bounds per-chunk score output buffers to `4 MiB` (`5 MiB` with exclusions, two chunks in flight when double-buffered).

## Metal startup profiling and `MTLBinaryArchive` decision

Seven fresh Python launches on Apple M4 Pro spent 100.7 ms total (`import numpy` 27.2 ms, `import moloverlay` 15.1 ms, `device_name()` Metal init 33.9 ms, `import rdkit` 26.1 ms). A standalone Objective-C++ probe timed each `make_gpu()` step across one archive-creation compile, seven fresh launches without an archive, and seven fresh launches with `MTLBinaryArchive`. The first launch without an archive populated macOS's non-archive pipeline cache (`192.89 ms`: `dev=37.58 ms`, `lib=0.64 ms`, `plain4+spec2=154.66 ms`); the table reports the remaining six warm launches without an archive and all seven warm launches with `MTLBinaryArchive`:

| Startup step | First-ever cold compile | Warm launches, no archive (n=6) | Warm launches, `MTLBinaryArchive` (n=7) |
| --- | ---: | ---: | ---: |
| `MTLCreateSystemDefaultDevice()` | 54.43 ms | 28.72 ms [27.25, 31.72] | 27.72 ms [27.51, 32.03] |
| `newLibraryWithSource:` | 132.11 ms | 0.59 ms [0.55, 0.68] | 0.58 ms [0.55, 0.64] |
| `newBinaryArchiveWithDescriptor:` | - | - | 0.36 ms [0.36, 0.38] |
| Four base pipelines + two default specialized pipelines | 179.77 ms | 0.97 ms [0.88, 1.00] | 0.45 ms [0.42, 0.49] |
| Total Metal init | 381.68 ms | 30.36 ms [28.71, 33.32] | 29.14 ms [28.90, 33.51] |

macOS's built-in Metal compiler cache already persists both the AIR library and compiled GPU pipelines across processes after the first build, cutting shader and pipeline creation from 311.9 ms cold to 1.56 ms warm (1.6% of CLI and server startup). `MTLBinaryArchive` cuts combined library, archive open, and pipeline creation from `1.56 ms` to `1.39 ms` (`~0.17 ms` net), which is well inside the `4.6 ms` run-to-run spread of `MTLCreateSystemDefaultDevice()`, so moloverlay does not add on-disk `MTLBinaryArchive` management.

## Reproduce

```sh
uv run --locked python benchmarks/track_d.py \
	--cases scores-only joint weighted-color color-grad exclusions starts-atoms starts-features exact esp screen-64k screen-256k screen-1m \
	--rounds 7 > benchmarks/results/2026-12-19-track-b-m4pro.json
```

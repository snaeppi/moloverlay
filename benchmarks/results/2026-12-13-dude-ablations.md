# DUD-E virtual screening validation and ablations, 2026-12-13

moloverlay `b9304f2-dirty` with RDKit 2026.09.2 on 8 DUD-E targets.
Each target embeds all molecules with zero subsampling (10 ETKDGv3 conformers/mol, seed `0xF00D`).
This report evaluates deterministic virtual screening enrichment only. Host throughput timings are omitted.

## Dataset coverage

| Target | Templates | Query charge | Exclusion atoms | Molecules | Actives | Inactives | Conformers | ESP skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| akt1 | 1 | +0 | 107 | 16,738 | 293 | 16,445 | 166,291 | 0 |
| ampc | 1 | -1 | 104 | 2,898 | 48 | 2,850 | 28,972 | 0 |
| cp3a4 | 1 | +0 | 215 | 11,968 | 170 | 11,798 | 117,925 | 0 |
| cxcr4 | 1 | +2 | 102 | 3,445 | 40 | 3,405 | 34,365 | 0 |
| gcr | 1 | +1 | 169 | 15,252 | 257 | 14,995 | 152,083 | 0 |
| hivpr | 1 | +1 | 149 | 36,279 | 536 | 35,743 | 357,852 | 0 |
| hivrt | 1 | +0 | 152 | 19,214 | 338 | 18,876 | 191,575 | 0 |
| kif11 | 1 | +1 | 132 | 6,966 | 116 | 6,850 | 69,388 | 0 |

## Mean enrichment across targets

Deltas are relative to `pubchem_opt1` (default shape-only optimization, ranked by best TanimotoCombo per molecule).

| Method | Targets | Mean ROC-AUC | Delta ROC-AUC | Mean BEDROC(20) | Delta BEDROC(20) | Mean EF1% | Delta EF1% | Mean EF5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pubchem_opt1` | 8 | 0.6302 | +0.0000 | 0.2287 | +0.0000 | 11.82 | +0.00 | 4.25 |
| `pubchem_opt05` | 8 | 0.6325 | +0.0023 | 0.2279 | -0.0008 | 11.57 | -0.25 | 4.35 |
| `pubchem_color_grad` | 8 | 0.6214 | -0.0088 | 0.2254 | -0.0033 | 10.49 | -1.33 | 4.26 |
| `mills_dean_opt1` | 8 | 0.6515 | +0.0213 | 0.2370 | +0.0083 | 11.79 | -0.02 | 4.45 |
| `mills_dean_opt05` | 8 | 0.6533 | +0.0232 | 0.2373 | +0.0086 | 11.83 | +0.01 | 4.43 |
| `mills_dean_color_grad` | 8 | 0.6472 | +0.0170 | 0.2327 | +0.0040 | 11.22 | -0.60 | 4.38 |
| `exclusions` | 8 | 0.6291 | -0.0010 | 0.2255 | -0.0032 | 11.24 | -0.58 | 4.24 |
| `esp_rescore` | 8 | 0.4691 | -0.1611 | 0.0672 | -0.1615 | 2.67 | -9.15 | 0.98 |

## Per-target ROC-AUC

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| akt1 | 0.3205 | 0.3171 | 0.3124 | 0.3831 | 0.3790 | 0.3595 | 0.3280 | 0.4026 |
| ampc | 0.6881 | 0.6945 | 0.7114 | 0.7492 | 0.7568 | 0.7633 | 0.6934 | 0.3656 |
| cp3a4 | 0.5594 | 0.5616 | 0.5231 | 0.5772 | 0.5740 | 0.5672 | 0.5609 | 0.6291 |
| cxcr4 | 0.7432 | 0.7457 | 0.6972 | 0.7723 | 0.7778 | 0.7572 | 0.7451 | 0.0558 |
| gcr | 0.5739 | 0.5836 | 0.6053 | 0.6051 | 0.6102 | 0.5895 | 0.5675 | 0.5283 |
| hivpr | 0.7219 | 0.7217 | 0.6961 | 0.7324 | 0.7309 | 0.7212 | 0.7083 | 0.7480 |
| hivrt | 0.6390 | 0.6378 | 0.6522 | 0.5912 | 0.5942 | 0.6017 | 0.6324 | 0.5939 |
| kif11 | 0.7953 | 0.7979 | 0.7734 | 0.8014 | 0.8036 | 0.8176 | 0.7975 | 0.4292 |

## Per-target BEDROC(20)

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| akt1 | 0.0601 | 0.0594 | 0.0610 | 0.0354 | 0.0351 | 0.0348 | 0.0561 | 0.0800 |
| ampc | 0.3396 | 0.3394 | 0.3753 | 0.3745 | 0.3748 | 0.3907 | 0.3367 | 0.1265 |
| cp3a4 | 0.0524 | 0.0576 | 0.0340 | 0.0730 | 0.0767 | 0.0700 | 0.0589 | 0.1207 |
| cxcr4 | 0.3968 | 0.3797 | 0.3179 | 0.4218 | 0.4111 | 0.3760 | 0.3753 | 0.0000 |
| gcr | 0.1995 | 0.2033 | 0.2248 | 0.1954 | 0.1944 | 0.1814 | 0.2023 | 0.0134 |
| hivpr | 0.2105 | 0.2101 | 0.1843 | 0.2586 | 0.2618 | 0.2540 | 0.2029 | 0.0421 |
| hivrt | 0.1622 | 0.1667 | 0.2113 | 0.1207 | 0.1204 | 0.1225 | 0.1668 | 0.1545 |
| kif11 | 0.4083 | 0.4068 | 0.3944 | 0.4166 | 0.4242 | 0.4320 | 0.4048 | 0.0006 |

## Per-target EF1%

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| akt1 | 3.06 | 3.06 | 3.40 | 1.70 | 1.70 | 1.70 | 2.72 | 5.10 |
| ampc | 22.90 | 22.90 | 24.98 | 18.74 | 18.74 | 16.66 | 22.90 | 6.25 |
| cp3a4 | 1.17 | 1.17 | 0.59 | 1.17 | 1.76 | 1.17 | 1.76 | 1.76 |
| cxcr4 | 24.61 | 22.15 | 12.30 | 22.15 | 22.15 | 22.15 | 19.69 | 0.00 |
| gcr | 11.64 | 12.02 | 13.19 | 12.02 | 12.02 | 10.86 | 11.64 | 0.00 |
| hivpr | 7.46 | 7.27 | 4.85 | 8.95 | 8.95 | 9.32 | 6.90 | 0.00 |
| hivrt | 8.25 | 8.54 | 9.13 | 5.60 | 5.30 | 4.71 | 8.84 | 8.25 |
| kif11 | 15.44 | 15.44 | 15.44 | 24.02 | 24.02 | 23.16 | 15.44 | 0.00 |

## Methodology notes

- **Receptor exclusions (`exclusions`):** built with `ShapeQuery.with_receptor(..., cutoff=6)` (falling back to heavy-atom MOL2 parsing when RDKit rejects a protein file), optimized with `opt_param=0.5, clash_weight=0.25`, and ranked by `combo - 0.25 * clash_overlap / query_self_overlap`.
- **Electrostatic rescoring (`esp_rescore`):** evaluates GPU-transformed `electrostatic_score` (Gasteiger charges, verified against `espsim` within `4e-6`) on each molecule's best `pubchem_opt05` pose and ranks by `combo + 0.5 * esp_tanimoto`. Because unscreened Coulomb-Gaussian ESP includes the net monopole term, formal-charge differences between input queries, actives, and inactives can strongly shift scores without uniform pH protonation standardization; on neutral queries, ESP rescoring varies by target.

## Input formal-charge alignment (raw input protonation)

Share of input molecules whose formal charge matches the query's charge sign (`0` for neutral queries, same sign for charged queries) or exact formal charge.

| Target | Query charge | Actives same sign | Actives exact | Inactives same sign | Inactives exact |
| --- | --- | --- | --- | --- | --- |
| akt1 | +0 | 100.0% | 100.0% | 16.3% | 16.3% |
| ampc | -1 | 39.6% | 37.5% | 100.0% | 55.7% |
| cp3a4 | +0 | 99.4% | 99.4% | 53.7% | 53.7% |
| cxcr4 | +2 | 0.0% | 0.0% | 94.1% | 59.3% |
| gcr | +1 | 0.0% | 0.0% | 14.5% | 14.1% |
| hivpr | +1 | 0.2% | 0.2% | 9.7% | 9.2% |
| hivrt | +0 | 99.7% | 99.7% | 83.2% | 83.2% |
| kif11 | +1 | 0.0% | 0.0% | 49.4% | 49.1% |

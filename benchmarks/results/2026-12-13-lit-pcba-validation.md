# LIT-PCBA virtual screening validation and ablations, 2026-12-13

metal-rocs `b9304f2-dirty` with RDKit 2026.09.2 on 6 LIT-PCBA targets.
Each target embeds all molecules with zero subsampling (10 ETKDGv3 conformers/mol, seed `0xF00D`). Covers 6 of 15 LIT-PCBA targets (ESR1_ago, ESR1_ant, PPARG, TP53, MTORC1, MAPK1) with zero molecule subsampling per target; pass `--lit-pcba-targets all` for all 15 targets.
This report evaluates deterministic virtual screening enrichment only. Host throughput timings are omitted.

## Dataset coverage

| Target | Templates | Query charge | Exclusion atoms | Molecules | Actives | Inactives | Conformers | ESP skipped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ESR1_ago | 15 | +0 | 128 | 5,595 | 13 | 5,582 | 55,871 | 0 |
| ESR1_ant | 13 | +1 | 164 | 5,049 | 102 | 4,947 | 50,429 | 0 |
| PPARG | 12 | -1 | 122 | 5,237 | 27 | 5,210 | 52,316 | 0 |
| TP53 | 5 | +1 | 90 | 4,247 | 79 | 4,168 | 42,429 | 0 |
| MTORC1 | 10 | +0 | 209 | 33,069 | 97 | 32,972 | 330,519 | 0 |
| MAPK1 | 10 | +0 | 118 | 62,804 | 308 | 62,496 | 627,084 | 0 |

## Mean enrichment across targets

Deltas are relative to `pubchem_opt1` (default shape-only optimization, ranked by best TanimotoCombo per molecule).

| Method | Targets | Mean ROC-AUC | Delta ROC-AUC | Mean BEDROC(20) | Delta BEDROC(20) | Mean EF1% | Delta EF1% | Mean EF5% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pubchem_opt1` | 6 | 0.5958 | +0.0000 | 0.1484 | +0.0000 | 4.98 | +0.00 | 3.00 |
| `pubchem_opt05` | 6 | 0.5923 | -0.0035 | 0.1397 | -0.0087 | 4.77 | -0.21 | 2.87 |
| `pubchem_color_grad` | 6 | 0.5854 | -0.0104 | 0.1360 | -0.0124 | 6.85 | +1.87 | 2.59 |
| `mills_dean_opt1` | 6 | 0.6150 | +0.0192 | 0.1476 | -0.0008 | 7.55 | +2.56 | 2.73 |
| `mills_dean_opt05` | 6 | 0.6100 | +0.0142 | 0.1435 | -0.0049 | 6.16 | +1.18 | 2.65 |
| `mills_dean_color_grad` | 6 | 0.6087 | +0.0129 | 0.1406 | -0.0078 | 6.11 | +1.13 | 2.68 |
| `exclusions` | 6 | 0.5884 | -0.0075 | 0.1389 | -0.0095 | 4.60 | -0.38 | 2.88 |
| `consensus` | 6 | 0.5763 | -0.0195 | 0.1255 | -0.0229 | 4.01 | -0.97 | 2.58 |
| `multiquery_rrf` | 6 | 0.6421 | +0.0463 | 0.1480 | -0.0004 | 5.13 | +0.14 | 2.82 |
| `esp_rescore` | 6 | 0.6109 | +0.0151 | 0.1235 | -0.0249 | 6.00 | +1.02 | 2.74 |

## Per-target ROC-AUC

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `consensus` | `multiquery_rrf` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ESR1_ago | 0.5938 | 0.5895 | 0.5902 | 0.6838 | 0.6875 | 0.6815 | 0.5793 | 0.5499 | 0.6765 | 0.6150 |
| ESR1_ant | 0.6470 | 0.6518 | 0.6287 | 0.6806 | 0.6858 | 0.6974 | 0.6495 | 0.6453 | 0.6690 | 0.6696 |
| PPARG | 0.6738 | 0.6638 | 0.6679 | 0.6192 | 0.5934 | 0.5874 | 0.6488 | 0.6707 | 0.7861 | 0.8310 |
| TP53 | 0.6500 | 0.6485 | 0.6359 | 0.6171 | 0.6205 | 0.6242 | 0.6471 | 0.6441 | 0.6535 | 0.5739 |
| MTORC1 | 0.4881 | 0.4824 | 0.4801 | 0.4957 | 0.4797 | 0.4714 | 0.4910 | 0.4771 | 0.4894 | 0.4626 |
| MAPK1 | 0.5222 | 0.5177 | 0.5098 | 0.5938 | 0.5933 | 0.5903 | 0.5145 | 0.4707 | 0.5783 | 0.5131 |

## Per-target BEDROC(20)

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `consensus` | `multiquery_rrf` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ESR1_ago | 0.1795 | 0.1685 | 0.1915 | 0.2030 | 0.2028 | 0.2028 | 0.1628 | 0.1597 | 0.2161 | 0.1527 |
| ESR1_ant | 0.1601 | 0.1517 | 0.1447 | 0.1774 | 0.1777 | 0.1767 | 0.1562 | 0.1399 | 0.1332 | 0.0435 |
| PPARG | 0.2331 | 0.2201 | 0.2089 | 0.1988 | 0.1876 | 0.1730 | 0.2148 | 0.1645 | 0.2604 | 0.4167 |
| TP53 | 0.1743 | 0.1604 | 0.1468 | 0.1907 | 0.1854 | 0.1833 | 0.1608 | 0.1531 | 0.1018 | 0.0168 |
| MTORC1 | 0.0869 | 0.0826 | 0.0728 | 0.0373 | 0.0293 | 0.0305 | 0.0827 | 0.0683 | 0.0657 | 0.0506 |
| MAPK1 | 0.0565 | 0.0548 | 0.0513 | 0.0786 | 0.0783 | 0.0771 | 0.0562 | 0.0677 | 0.1107 | 0.0605 |

## Per-target EF1%

| Target | `pubchem_opt1` | `pubchem_opt05` | `pubchem_color_grad` | `mills_dean_opt1` | `mills_dean_opt05` | `mills_dean_color_grad` | `exclusions` | `consensus` | `multiquery_rrf` | `esp_rescore` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ESR1_ago | 7.69 | 7.69 | 15.37 | 15.37 | 15.37 | 15.37 | 7.69 | 7.69 | 7.69 | 7.69 |
| ESR1_ant | 1.94 | 1.94 | 3.88 | 6.79 | 5.82 | 5.82 | 1.94 | 4.85 | 2.91 | 0.00 |
| PPARG | 10.98 | 10.98 | 10.98 | 14.64 | 7.32 | 7.32 | 10.98 | 7.32 | 14.64 | 25.62 |
| TP53 | 6.25 | 5.00 | 7.50 | 7.50 | 7.50 | 7.50 | 5.00 | 1.25 | 1.25 | 0.00 |
| MTORC1 | 2.06 | 2.06 | 2.06 | 0.00 | 0.00 | 0.00 | 1.03 | 1.03 | 1.03 | 2.06 |
| MAPK1 | 0.97 | 0.97 | 1.30 | 0.97 | 0.97 | 0.65 | 0.97 | 1.95 | 3.24 | 0.65 |

## Methodology notes

- **Receptor exclusions (`exclusions`):** built with `ShapeQuery.with_receptor(..., cutoff=6)` (falling back to heavy-atom MOL2 parsing when RDKit rejects a protein file), optimized with `opt_param=0.5, clash_weight=0.25`, and ranked by `combo - 0.25 * clash_overlap / query_self_overlap`.
- **Electrostatic rescoring (`esp_rescore`):** evaluates GPU-transformed `electrostatic_score` (Gasteiger charges) on each molecule's best `pubchem_opt05` pose and ranks by `combo + 0.5 * esp_tanimoto`. Because unscreened Coulomb-Gaussian ESP includes the net monopole charge, targets whose input libraries carry mismatched formal protonation states relative to the crystal ligand (`Query charge != 0`, notably DUD-E `ampc`, `cxcr4`, and `kif11`) exhibit charge-mismatch artifacts, whereas neutral or charge-matched pockets (`akt1`, `cp3a4`, `PPARG`) gain substantially.
- **Multi-template queries (`consensus` vs `multiquery_rrf`):** `consensus` aligns all valid co-crystal templates onto template 0 with `overlay(..., opt_param=0.5)` and combines them into one `ShapeQuery.from_consensus` (single-query screening cost), while `multiquery_rrf` screens all templates independently and fuses ranks with `k=60`.

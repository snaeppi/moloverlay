# External exact Gaussian and ESP engine comparison, 2026-12-13

metal-rocs `b9304f2` compared against CDPKit `1.3.0` (`CDPL.Shape`) and `espsim` `0.0.1` on prepared NCI conformers.
This report checks numerical agreement where model settings match and documents structural differences where they differ. Host timing numbers are omitted.

## Exact Gaussian shape comparison (`gaussian="exact"` vs `CDPL.Shape`)

| Comparison | Pairs | Max abs diff | Mean abs diff | Within 1e-5 | Within 0.01 | Spearman |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed pose, matched first-order (`maxOrder=1`, `hardness=2.7`) | 600 | 2.30e-07 | 3.93e-08 | 100.00% | 100.00% | 1.000000 |
| Fixed pose, first-order vs CDPL higher-order (`ExactGaussianShapeOverlapFunction`) | 600 | 0.1014 | 0.0345 | 0.00% | 14.00% | 0.960415 |
| Aligned overlay (`opt_param=1.0`, `maxOrder=1`, `hardness=2.7`) | 150 | 0.1362 | 0.0072 | 8.00% | 80.67% | 0.993806 |

Matched first-order raw overlap relative error across 600 pairs: max `3.82e-07`, mean `1.75e-07`.

## Electrostatic similarity comparison (`electrostatic_score_rdkit` vs `espsim`)

Both engines evaluate the same aligned poses (`metal-rocs` applies `transform` on the GPU inside `esp_score`).

| Charge model | Pairs | Skipped | Max abs diff | Mean abs diff | Within 1e-5 | Spearman |
| --- | --- | --- | --- | --- | --- | --- |
| gasteiger | 200 | 0 | 3.92e-06 | 6.34e-07 | 100.00% | 1.000000 |
| mmff | 200 | 0 | 3.64e-06 | 7.11e-07 | 100.00% | 1.000000 |

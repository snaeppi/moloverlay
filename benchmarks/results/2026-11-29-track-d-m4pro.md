# Track D performance on Apple M4 Pro

Compared `7e8882c` with `f707217` on macOS 27.3 with RDKit 2026.09.2 and NumPy 2.5.5. Each row shows wall time in milliseconds over seven alternating runs after warmup. Both Release builds used the same prepared NCI library. Zero invalid results were observed. [Raw timing samples](2026-11-29-track-d-m4pro.json)

| Operation | Work per run | Baseline median [min, max] | Tuned median [min, max] | Time saved |
| --- | --- | --- | --- | --- |
| Single-query overlay | 44,970 pairs across 3 dispatches | 88.73 [88.63, 107.32] | 80.60 [79.83, 81.63] | 9.2% |
| Batched overlay with transforms | 539,640 pairs | 1,006.01 [1,004.27, 1,006.73] | 909.00 [908.35, 910.33] | 9.6% |
| Batched overlay with `scores_only=True` | 539,640 pairs | 998.54 [997.92, 999.69] | 901.78 [901.21, 902.77] | 9.7% |
| Joint shape/color overlay with `opt_param=0.5` | 539,640 pairs | 1,017.96 [1,017.68, 1,021.79] | 923.52 [922.31, 931.31] | 9.3% |
| Batched fixed-pose scoring | 539,640 pairs | 6.02 [5.99, 6.32] | 5.35 [5.31, 5.57] | 11.0% |
| Best conformer by RefTversky combo | 539,640 input scores | 3.49 [3.41, 3.59] | 3.46 [3.39, 3.88] | Within noise |
| Archive load | 82.1 MB | 15.26 [14.91, 17.68] | 14.04 [13.57, 14.99] | 8.0% |
| Mapped archive load | 82.1 MB | 14.52 [14.20, 18.06] | 13.37 [13.17, 13.83] | 7.9% |
| Archive save | 82.1 MB | 51.76 [9.02, 63.60] | 57.52 [9.03, 65.63] | Within noise |
| Aligned SDF export | 2,998 records | 185.67 [183.02, 198.32] | 178.52 [176.77, 188.06] | 3.9% |

The batch with transforms rose from 536,415 to 593,666 overlays per second. A separate instrumented baseline attributed 995.6 ms of 1,003.1 ms to GPU execution. The device reported 5% utilization before search and 95% during search. The arithmetic changes share the reciprocal alpha sum and Gaussian exponent coefficient, then replace the pose-matrix round-trip with quaternion composition. Early cutoff branching raised batch wall time by 3.1%. Sorting the resident library by start count and atom count gave results within timing noise, before accounting for the sort.

Fixed-pose scores now view completed shared Metal buffers. Archive load validates feature types as it builds the resident masks. SDF export copies the selected conformer, and the isolated export change gave byte-identical output. Fixed scoring, both archive load modes, and SDF export also improved with the variant order reversed.

## Accuracy

All 64 tests passed. The standard NCI benchmark returned zero invalid scores and identical tiled and untiled scores. Of 44,970 pairs, 99.68% of shape and 98.49% of color Tanimotos fell within `1e-4` of RDKit. One shape score and nine color scores differed by more than 0.02. [Full NCI benchmark](2026-11-29-m4pro.md)

Across 1,127,568 conformers on eight DUD-E targets, TanimotoCombo EF1% matched RDKit on every target. The largest absolute ROC-AUC difference was 0.00054 on CXCR4, up from 0.00048 on `7e8882c`. CXCR4 rank Spearman against RDKit rose from 0.999814 to 0.999984. The lowest Spearman across all eight targets was 0.999875. [Full DUD-E benchmark](2026-11-29-track-d-dude-enrichment.md)

## Reproduce

Install each checkout into a separate directory and pass both directories to the benchmark. Run from the tuned checkout with the same Python and dependencies for both packages.

```sh
uv pip install --target /tmp/moloverlay-baseline --no-deps /path/to/baseline/checkout
uv pip install --target /tmp/moloverlay-tuned --no-deps .
uv run python benchmarks/track_d.py /tmp/moloverlay-baseline /tmp/moloverlay-tuned
```

The benchmark verifies the loaded package and extension paths in each worker, reuses the same archive, and prints sample details as JSON. The batched cases use 12 copies of the 14,990-conformer NCI library. Timing starts after the library is resident, except for the archive load and save rows. Run `uv run python benchmarks/run.py` for the standard RDKit comparison.

# Track D follow-up on Apple M4 Pro

The follow-up kept four-way unrolling in the float32 search and added double-buffered sharded overlay. The half-precision experiments did not meet the release criteria. [Raw measurements](2026-11-29-track-d-roadmap.json)

## Resident overlay

The Release builds use the same RDKit 2026.09.2, NumPy 2.5.5, and prepared NCI data on macOS 27.3. Each run covers 539,640 pairs. Package and extension paths are checked in each worker. The two discovery passes ran five samples per variant, with the second pass reversing the order for the unroll and picker variants. The release comparison uses seven alternating runs.

| Change from `ce66d32` | Batch wall time in ms, median [min, max] | Baseline in the same pass | Wall time change |
| --- | ---: | ---: | ---: |
| Two-way float32 unroll | 902.15 [901.10, 904.73] | 907.71 [907.59, 908.33] | -0.61% |
| Four-way float32 unroll | 900.17 [899.24, 900.30] | 907.71 [907.59, 908.33] | -0.83% |
| Four-way float32 unroll, reversed | 900.23 [899.90, 902.10] | 909.75 [908.83, 910.17] | -1.05% |
| Scalar `half` start picker, reversed | 905.51 [905.19, 905.81] | 909.75 [908.83, 910.17] | -0.47% |
| Packed `half2` start picker, reversed | 905.39 [904.98, 905.76] | 909.75 [908.83, 910.17] | -0.48% |
| Packed Cycle 0 with a float32 fallback and polish | 969.19 [968.74, 970.48] | 909.75 [908.83, 910.17] | +6.53% |
| Half-precision gradient products and float32 overlap | 941.75 [941.13, 947.91] | 908.97 [908.39, 909.23] | +3.61% |
| Packed `half2` in both cycles with float32 rescoring | 879.10 [878.05, 879.42] | 909.75 [908.83, 910.17] | -3.37% |
| Packed `half2` in Cycle 1 with float32 rescoring | 892.03 [890.92, 900.26] | 908.97 [908.39, 909.23] | -1.86% |
| Packed `half2` in both cycles with an extra float32 climb | 920.67 [920.10, 921.92] | 908.97 [908.39, 909.23] | +1.29% |

The four-way unroll preserves the order of float32 additions. Its score checksums and 9,320,000 objective evaluations match the baseline. The preceding [instrumented comparison](2026-11-29-track-d-m4pro.md) attributed 99% of batched overlay wall time to GPU execution. The candidate set changes only the Metal kernel. The fastest packed search uses 2.3% fewer evaluations than float32, so its wall time improvement includes changes in when the search stops.

| Release workload | Baseline in ms, median [min, max] | Release in ms, median [min, max] |
| --- | ---: | ---: |
| Batch with transforms | 907.84 [906.83, 909.93] | 899.41 [898.57, 900.11] |
| Batch with scores only | 901.29 [900.49, 901.96] | 892.83 [892.49, 894.14] |
| Joint shape and color batch | 922.06 [921.39, 923.51] | 915.66 [914.62, 920.75] |
| Mapped archive load | 12.70 [12.52, 18.33] | 12.88 [12.58, 14.12] |
| Buffered archive load | 13.08 [12.93, 13.34] | 13.30 [13.06, 15.34] |
| Fixed-pose batch scoring | 5.43 [5.19, 11.05] | 5.39 [5.32, 8.76] |

The resident batch with transforms rose from 594,423 to 599,991 overlays per second. All three batch score checksums match. The archive load and fixed-pose scoring ranges overlap.

### Accuracy decisions

- The start picker saved less than 0.5%. On 44,970 NCI pairs, scalar `half` reduced the share of color scores within `1e-4` of RDKit from 98.49% to 98.41%. Packed `half2` gave 98.43%. The release keeps the float32 picker.
- The guarded mixed-precision search recomputes close trials in float32 and refreshes gradients before Cycle 1. This adds 6.5% more evaluations. Shape and color agreement within `1e-4` fell to 89.33% and 67.34%. Keeping the objective in float32 and rounding only the gradient products still lost accuracy and time.
- The packed search used float32 pose composition, reductions, and final rescoring. The opt-in gate required equal TanimotoCombo EF1% on all eight DUD-E targets, a maximum absolute ROC-AUC gap of 0.001, and a maximum absolute BEDROC(20) gap of 0.01 against RDKit. Packing both cycles changed EF1% on HIVPR and HIVRT. Packing Cycle 1 alone changed EF1% on GCR and HIVPR. Both exceeded the ROC-AUC tolerance on AMPC. Adding a final float32 climb made the search slower than the full-precision baseline.

All 69 tests passed on the release build. Across 44,970 NCI pairs, all four score arrays and the transform arrays matched `ce66d32` byte for byte for both default and joint search. The DUD-E run covered 1,127,568 conformers across eight targets. TanimotoCombo EF1% matched RDKit on all eight, and the largest absolute ROC-AUC gap was 0.00054. Both workloads returned zero invalid scores.

## Sharded overlay

The warm-cache benchmark compares serial load and search with `overlay_shards` on twelve mapped archives totaling 82,968,576 bytes. Each run consumes 539,640 query and conformer pairs in shard order. Both paths produced identical full-output checksums, including the transforms when requested, and returned zero invalid results.

| Warm-cache workload | Serial in ms, median [min, max] | Double-buffered in ms, median [min, max] |
| --- | ---: | ---: |
| With transforms | 951.38 [945.46, 966.76] | 956.02 [912.65, 976.30] |
| Scores only | 955.27 [945.84, 959.33] | 925.69 [910.62, 960.33] |

The transform timings overlap. Scores-only was faster in six of seven paired rounds, with overlapping ranges. The warm-cache runs do not establish a general throughput gain.

A separate probe compares `GPUStartTime` and `GPUEndTime` with the host's monotonic clock. It uses buffered reads with `F_NOCACHE` instead of mapping the archives and records per-process disk bytes with `proc_pid_rusage`. Each of six loads read 6,885,376 bytes from disk. All five look-ahead loads overlapped the preceding Metal command by 2.7 to 5.8 ms. Four loads ran entirely inside the preceding GPU interval.

In a 180-shard soak that discarded each result, process RSS reached 341 MiB before the autorelease fix and 184 MiB with it, using seven sampled checkpoints. The growth also occurred with serial load and overlay. Draining the pool around native shape construction removed it. Pools around command submission, waits, or individual buffer allocation left the growth in place.

## Reproduce

Install the baseline and this revision into distinct target directories, using the same Python and dependencies. Run these commands from the tuned checkout.

```sh
uv pip install --target /tmp/moloverlay-baseline --no-deps /path/to/ce66d32/checkout
uv pip install --target /tmp/moloverlay-final --no-deps .
uv run python benchmarks/track_d.py /tmp/moloverlay-baseline /tmp/moloverlay-final --cases batch scores-only joint mmap load fixed --rounds 7
uv run python benchmarks/track_d_shards.py
uv run python benchmarks/run.py
uv run python benchmarks/enrichment.py --no-write
```

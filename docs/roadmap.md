# moloverlay roadmap

moloverlay aims to be a full-featured, open-source alternative to OpenEye FastROCS on Apple Silicon.

Work is organized into five tracks and executed in stages separated by whether work requires an idle GPU. Hardware micro-optimization, regression checks, and published performance plots need an idle machine and repeatable thermals, so they are decoupled from feature, integration, scientific validation, tooling, and packaging work. New kernels and kernel refactors can land at baseline performance with oracle parity tests while the GPU is busy, then be A/B timed and tuned later on a quiet machine.

| Track | Focus | Needs quiet GPU? | Main dependencies |
| --- | --- | --- | --- |
| [Track A](#track-a-data-format-metadata-and-scoring-metrics) | 16 KB-aligned `.shapes` + `mmap`, molecule metadata, Tversky & `ScaledColor` | No | Complete; provides schema fields for Track B and Track C `mmap` |
| [Track B](#track-b-search-algorithms-and-scientific-features) | `ShapeQuery`, color force fields, exclusion volumes, subshape, custom starts, electrostatics | No (baseline perf) | Complete (including GPU electrostatic transforms and opt-in color-gradient climb in Stage 2) |
| [Track C](#track-c-large-scale-screening-cli-and-http-server) | Chunked `top_k`, `all_vs_all`, sharded `mmap`, CLI, persistent HTTP server | No | Complete |
| [Track D](#track-d-kernel-optimization-and-precision-modes) | Idle-GPU baselines, float32 kernel tuning, function constants, precision decisions, async streaming | **Yes** (timing & tuning) | Complete on M4 Pro; Stage 5 covers M1–M3 and Max/Ultra |
| [Track E](#track-e-documentation-benchmarks-visuals-and-distribution) | `benchmarks/README.md`, plots, user docs, validation studies, PyPI/conda-forge, CPU CI | Mixed (**Yes** for final timing runs & perf plots; No for validation & packaging) | Advances continuously alongside other tracks |

## Planned order of work

| Stage | Focus | Needs idle GPU? | Main deliverables |
| --- | --- | --- | --- |
| [Stage 1](#stage-1-track-b-and-track-c-integration-and-screening-ergonomics) (Complete) | Track B and Track C integration & ergonomics | No | Wire `ShapeQuery`/Track B into `screen`, CLI, and `serve`; multi-conformer SDF grouping; `O(K log K)` aligned-SDF export; lift chunk clamp & speed up RRF |
| [Stage 2](#stage-2-scientific-validation-kernel-prototypes-and-benchmark-tooling) (Complete) | Scientific validation, new kernels & plot tooling | No | LIT-PCBA, Mills-Dean/exclusions/consensus/ESP ablations; correctness-tested kernel refactors & optional color-gradient climb; extended benchmark/plot scripts |
| [Stage 3](#stage-3-idle-gpu-performance-audit-kernel-tuning-and-final-plots) (Complete) | Idle-GPU perf audit, tuning & final docs plots | **Yes** | Post-Track B regression audit, 8-constant Metal specialization, isolated Stage 2/3 A/B timing, `serve.py` 100k–5M scaling, clean `7ae5299` headline reports & regenerated SVGs |
| [Stage 4](#stage-4-packaging-hardening-pypi-conda-forge-and-cpu-ci) | Packaging portability, PyPI, conda-forge & CPU CI | No | Replace `#embed` via CMake, CPU-only GitHub Actions CI, publish wheels/sdist to PyPI, update repo install docs, submit conda-forge feedstock |
| [Stage 5](#stage-5-multi-chip-profiling-and-architecture-tuning) | Multi-chip profiling & `kSimdGroups` tuning | **Yes** (+ M1–M3 hardware) | Collect M1/M2/M3 and M4 Max/Ultra `run.py` reports; parameterize `kSimdGroups` if profiling warrants it |

### Stage 1: Track B and Track C integration and screening ergonomics

*Complete.* Track B (`PR #22`) and Track C (`PR #21`) landed in parallel, so unifying them first makes the Python, CLI, and server surfaces coherent before scientific validation and PyPI publication.

- [x] Wire `ShapeQuery`, `starts`, `clash_weight`, `max_preiters`, `max_postiters`, and `clash_overlap` into `screen`, `ScreenHit`, and `_core.Shapes._submit_overlay_range`.
- [x] Expose Track B options in `moloverlay` (`prepare` `--force-field`, `--gaussian`, `--group-by`; `screen` `.sq` query loading, automatic matching of database `force_field`/`gaussian` for SDF/CXSMILES queries, `--starts`, `--clash-weight`, `--w-shape`/`--w-color`, `--rrf-k`, iteration limits) and `serve` (multi-shard libraries, Track B query parameters, threaded HTTP handling with a GPU lock so `/health` does not block).
- [x] Add multi-conformer SDF grouping (`group_by="_Name"` or an SD property) in `ShapeSet.from_sdf`, `ShapeSet.iter_sdf`, and `moloverlay prepare` so `from_sdf` and single-archive `prepare` keep all matching records under one `mol_index` while streaming `iter_sdf` and `prepare --shard-size` coalesce consecutive matching records under one `mol_index` within the same shard and reject nonconsecutive repeated keys.
- [x] Add RDKit-boundary workflow helpers: `ShapeQuery.with_receptor`, an RDKit partial-charge wrapper for `electrostatic_score`, and public `ColorForceField` JSON serialization.
- [x] Remove large-library CPU/dispatch bottlenecks: lift the 65,536-pair `_PAIR_BUDGET` clamp in `screen`, use `np.argpartition` in `_rank_scores`, `_rank_rrf`, and `knn`, double-buffer `all_vs_all`, replace the linear `--source` scan on aligned-SDF export by looking up the selected hits in an embedded per-conformer byte-offset index and sorting those hits by source offset in `O(K log K)` (`1` seek per hit up to 64 KiB, `2` seeks when stream-verifying larger spans) for indexed binary `.shapes` archives backed by regular uncompressed inputs (falling back to scanning span-less archives, compressed streams, or FIFOs), and accelerate exact RRF with spooled binary merges instead of per-row Python/SQLite inserts.

### Stage 2: Scientific validation, kernel prototypes, and benchmark tooling

*Complete* (`PR #28`, `PR #29`, `PR #30`). Enrichment metrics and oracle parity checks are deterministic and do not depend on quiet GPU timings.

- [x] Run deterministic virtual screening studies (Track E): LIT-PCBA (`6` multi-template targets, `116,001` molecules, zero subsampling), Mills-Dean and receptor exclusion-volume ablations on DUD-E (`8` diverse targets, `112,760` molecules) and LIT-PCBA, consensus query vs multi-template RRF and electrostatic rescoring validation on aligned hits, and `gaussian="exact"` / ESP comparisons against `CDPKit 1.3.0` (`CDPL.Shape`) and `espsim 0.0.1`.
- [x] Implement and oracle-test kernel work at baseline performance (Track B / Track D): split receptor exclusions across `lanes.groups` in `overlap_gradient` and `clash_sum`, add Metal `MTLFunctionConstantValues` pipeline specialization for `overlay`, `overlay_partial`, `overlay_reduce`, and `score_pair`, move per-fit transforms into `esp_score`, chunk and parallelize large `starts="atoms"|"features"|"rings"` and `initial_poses` dispatches for GPU watchdog safety, and add opt-in joint shape+color gradient climb (`color_gradient=True`, `--color-gradient`, `"color_gradient"`).
- [x] Prepare measurement and plotting scripts for Stage 3: add Track B and `screen` chunk-size cases to `benchmarks/track_d.py`, and extend `benchmarks/reports.py`, `benchmarks/index.py`, and `benchmarks/plot.py` to index and render resident HTTP scaling, Track B mode throughput, and LIT-PCBA/ablation figures (with Stage 2 `lit-pcba` and `ablations` light/dark SVGs rendered).

### Stage 3: Idle-GPU performance audit, kernel tuning, and final plots

*Complete* (`PR #31`, `PR #32`, clean reports on `7ae5299`).

- [x] Compare `main` against pre-Track B `f707217` and pre-Stage 2 `fdd89e4` via `benchmarks/track_d.py` to check default-search regressions and record baselines for weighted color, color-gradient climb, fragment starts, receptor exclusions, exact Gaussian, `electrostatic_score`, and `screen` chunk sizes. [Stage 3 audit and Track B report](../benchmarks/results/2026-12-19-track-b-m4pro.md)
- [x] A/B test Stage 2 and Stage 3 kernel optimizations (Metal function constants `-9.4%` to `-22.6%`, exclusion lane splitting `-37.0%` / `1.59x`, multi-batch partial dispatch `-7.3%`, GPU ESP transforms `-70.9%` / `3.44x`, Stage 3 `kCustomStarts` + `kJointColor` + direct `a.w == b.w` adding `-0.7%` to `-4.2%` so `7ae5299` beats `f707217` on all five default workloads), tune multi-query `screen` chunk sizes (keeping `_DEFAULT_CHUNK_SIZE = 262_144`), and reject `MTLBinaryArchive` because macOS's built-in cache already reduces warm shader and pipeline creation to 1.6 ms.
- [x] Run `benchmarks/serve.py` across 100k, 1M, and 5M conformers to record mapped startup (160–465 ms), resident memory, and cold/warm HTTP screening latency (180 ms, 1.75 s, and 8.67 s; 555k–576k confs/s). [Resident HTTP report](../benchmarks/results/2026-12-19-resident-http.md)
- [x] Run clean post-Track B/C/Stage-3 `benchmarks/run.py` and 8-target `benchmarks/enrichment.py` on `7ae5299` so `README.md` no longer cites pre-Track B `f707217` or `-dirty`, then regenerate `benchmarks/README.md` and all light/dark SVG figures. [M4 Pro throughput](../benchmarks/results/2026-12-19-m4pro.md) · [DUD-E parity](../benchmarks/results/2026-12-19-dude-enrichment.md)

### Stage 4: Packaging hardening, PyPI, conda-forge, and CPU CI

*In progress.* `moloverlay 0.1.0` is published on PyPI (`PR #34`, `v0.1.0`) with legacy `.npz` removed, CMake header embedding, third-party license notices, and `macos-15` CPU CI; only the `conda-forge/staged-recipes` submission remains.

- [x] Replace C23 `#embed "kernels.metal"` in `_core.mm` with a CMake-generated header (`cmake/embed_metal.cmake`) to remove the Clang 19+ / Xcode 16.3+ build floor for source distributions and conda-forge `osx-arm64`.
- [x] Extend `scripts/build-wheels.sh` to verify `docs/pypi.md` and `cmake/embed_metal.cmake` in the sdist and run `twine check --strict`, and add a CPU-only GitHub Actions workflow (`.github/workflows/ci.yml`: `benchmarks/index.py --check`, `benchmarks/enrichment.py --self-test`, `validation.py --self-test`, `external_exact.py --self-test`, `benchmarks/plot.py` determinism, and `_core.pyi` `mypy` / `stubtest` checks).
- [x] Build Python 3.11–3.14 wheels and the source distribution, publish `moloverlay 0.1.0` to PyPI following [docs/releasing.md](releasing.md), verify a clean `--only-binary=:all:` install, and update install commands in `README.md`, `docs/getting-started.md`, and `docs/screening.md` from GitHub URLs to PyPI.
- [ ] Submit the conda-forge staged-recipes pull request targeting the published PyPI source distribution.

### Stage 5: Multi-chip profiling and architecture tuning

*Blocked on an idle GPU and additional Apple Silicon hardware.*

- Collect `benchmarks/run.py` reports across M1, M2, M3, and M4 Max/Ultra machines.
- Parameterize `kSimdGroups` via a Metal function constant if M1–M3 (`Apple7`/`Apple8`) profiling shows a different optimum from M4 Pro (`Apple9`).

## Completed milestones

Items 1 to 7 are the pre-track milestones complete on `main` (`PR #1` to `PR #9`, `PR #13` to `PR #15`); later completed work through Stage 2 (`PR #24` to `PR #30`) is checked below in Tracks A through E.

1. **Setup slice** (`PR #1`): shape-only Metal overlay, RDKit parity tests, and the initial benchmark harness against RDKit.
2. **Color features and TanimotoCombo** (`PR #2`): five pharmacophore feature families matching RDKit `PubChemShape.cpp` defaults and color Tanimoto scoring at the best shape pose (`opt_param = 1.0`; joint `opt_param` search completed in item 7).
3. **Throughput, first pass** (`PR #3`, `PR #4`, `PR #5`):
   - Split-query lane occupancy (`PR #3`): raised useful lane slots from 52% to 88% (`1.27x` faster on the benchmark database).
   - Two-cycle start pruning with 2-SIMD-group threadgroups (`PR #4`): cut evaluations per overlay from 213 to 207 (`1.08x` faster, matching RDKit's start schedule).
   - 2D query batching (`PR #5`): added `overlay_batch` and `score_batch` in a single 2D Metal dispatch.
   - Initial `half` precision prototypes ran on the 576 test pairs and 44,970 NCI pairs and established the accuracy constraints for Track D.
4. **Wheels** (`PR #6`): `macosx_13_0_arm64` wheels for Python 3.11 to 3.14 and a source distribution, built and verified locally by `scripts/build-wheels.sh` (no bundled `.mm`/`.metal` sources, `py.typed` included, system-only links, tested in clean virtual environments with and without RDKit).
5. **Virtual screening enrichment and edge-case coverage** (`PR #7`, `PR #8`):
   - Five-target DUD-E enrichment validation in `benchmarks/enrichment.py` (`PR #7`, 40,534 molecules, 405,285 conformers): `TanimotoCombo` ROC-AUC within `0.00049`, identical EF1%, Spearman `0.999825` to `0.999995`, `0` bad scores.
   - Fast diverse edge-case suite in `tests/test_diverse_molecules.py` (`PR #8`, 31 edge-case molecules, 915 search pairs) as the primary accuracy gate across molecular classes, including clamping `float32` self-overlay overshoot.
6. **Database persistence, C++ preprocessing, and Python API ergonomics** (`PR #9`, `PR #13`):
   - Atomic `ShapeSet.save` and `ShapeSet.load` plus `ShapeSet.from_arrays` so prepared conformer libraries persist and reload without RDKit (`PR #9`).
   - Moved `eigen_sym3`, `prepare_conformers`, `gather_rows`, and `argmax_by_group` into GIL-free C++ in `_core.mm`, keeping RDKit strictly in `_rdkit_io.py` and `apply_transform` (`PR #9`, `PR #13`).
   - Added bounded-memory `spawn` multiprocessing and `.sdf`/`.sdf.gz` streaming (`from_sdf`, `iter_sdf`, `iter_rdkit`, `workers`, `skip_invalid`), `ShapeSet` indexing and `concat`, `Scores.combo`, `Scores.best_per_molecule`, and `apply_transform` (`PR #13`).
7. **Joint shape and color optimization and Metal post-processing** (`PR #14`, `PR #15`):
   - Supported `opt_param` across `[0.0, 1.0]` matching RDKit `AlignShapes` across the 7-pose nudged start picker, Cycle 0 pruning, and Cycle 1 winner selection, skipping color work when `opt_param == 1.0` or feature masks are disjoint (`PR #14`).
   - Fused Tanimoto clamping, color evaluation, `relative_pose`, and 64-byte resident `ConformerMeta` lookups into `score_pair` and `overlay`, paired with GIL-free `compose_transforms_double` in C++ and `scores_only=True` to skip allocating `(Q, N, 4, 4)` transform buffers (`PR #15`).

## Track A: Data format, metadata, and scoring metrics

Extend the `ShapeSet` storage format and scoring surface so large persisted databases are self-contained, zero-copy capable on Apple Silicon, and ready for richer color models.

- [x] **Versioned, 16 KB-aligned `.shapes` files.** Save aligned arrays and load read-only mapped host views. The directory implements required sections `1` through `10`, optional sections `11` through `17`, and skippable sections `0x80000001` through `0x80000004`. [ShapeSet file format](design.md#shapeset-file-format)
- [x] **Molecule metadata in `ShapeSet`.** Save optional names and identifiers in `molecule_names`, keyed by `mol_index`, and retain them when selecting or reindexing conformers.
- [x] **Extended metrics and SDF export.** Expose `color_overlap`, the shape, color, and combo variants of RefTversky and FitTversky, ScaledColor, and weighted Tanimoto combos on both score result types. Export aligned conformers and score properties with `write_aligned_sdf`.

## Track B: Search algorithms and scientific features

Expand from RDKit `rdShapeAlign` parity to a full ROCS feature set. Implement each feature at baseline performance and verify against RDKit or analytical oracles before Track D kernel tuning.

- [x] **Optimizer controls.** `max_preiters` and `max_postiters` match `rdShapeAlign.AlignShapes` and work in resident and sharded overlay.
- [x] **General pharmacophore force fields.** `ColorForceField` supports a symmetric interaction matrix, per-type radii, user SMARTS, and a Mills-Dean-style preset with hydrophobes. `ShapeSet` persists the field and per-feature weights and radii. RDKit input accepts `atomSubset`, `notColorAtoms`, `customFeatures`, and `atomRadii`.
- [x] **Serializable `ShapeQuery`.** Build weighted consensus queries from pre-aligned ligands, set or disable existing feature weights, and add features. Receptor Gaussians contribute `clash_overlap` and can penalize the search.
- [x] **Custom and fragment starts.** Refine the input pose or user-supplied transforms. Seed additional starts at query atoms, features, or ring centers.
- [x] **Exact Gaussian mode.** `gaussian="exact"` uses the full-range exponential for shape and color. The default uses the RDKit-compatible PubChem approximation and cutoff.
- [x] **3D electrostatic rescoring.** `electrostatic_score` computes the signed ESP-Sim Gaussian Tanimoto for fixed poses using supplied partial charges.
- [x] **Workflow helpers (Stage 1).** `ShapeQuery.with_receptor` extracts pocket exclusions at the RDKit boundary, `electrostatic_score_rdkit` computes or reads partial charges and rescores aligned poses, and `ColorForceField` exposes public JSON serialization.
- [x] **GPU-side electrostatic pose transforms (Stage 2).** Move per-fit coordinate transforms into `esp_score` (skipping transforming fit coordinates when computing the fit self-overlap for rigid transforms).
- [x] **Joint shape and color gradient climb (Stage 2).** Opt-in `color_gradient=True` (`--color-gradient` in CLI, `"color_gradient"` in HTTP `POST /screen`) adds the analytic color Gaussian gradient inside the line search when `opt_param < 1.0`.

[Track B recipes](cookbook.md#refine-a-pose-or-align-a-fragment) · [Scoring and search design](design.md#scoring-model)

## Track C: Large-scale screening, CLI, and HTTP server

Turn `moloverlay` into a practical end-to-end virtual screening engine that takes advantage of Apple Silicon unified memory (36 to 512 GB).

- [x] **Chunked top-K screening and multi-query fusion.** `screen` ranks a resident or sharded library using bounded score blocks and keeps up to K hits between blocks. It supports max, mean, and exact reciprocal rank fusion.
- [x] **All-vs-all and k-NN 3D similarity.** `all_vs_all` streams directed conformer similarity blocks, and `knn` streams the best neighbors per conformer. Both omit transforms.
- [x] **Zero-copy `mmap` and sharded out-of-core libraries.** Bind the aligned atom, feature, and offset sections as Metal buffers when supported. Sharded screening overlaps submission and result collection using the same pipeline as `overlay_shards`.
- [x] **CLI (`moloverlay`).** `prepare` converts 3D SDF and CXSMILES inputs into archives. `screen` writes CSV or Parquet score tables and aligned SDF hits.
- [x] **HTTP server (`moloverlay serve`).** Serve one resident library in memory or multiple shards on disk for local or LAN queries. Desktop viewer macros (`scripts/moloverlay_viewer.py` for PyMOL and ChimeraX), the Jupyter notebook recipe, and 100k–5M conformer latency measurements are complete. [Screening guide](screening.md) · [Resident HTTP report](../benchmarks/results/2026-12-19-resident-http.md)
- [x] **Track B integration in `screen`, CLI, and `serve` (Stage 1).** `screen` and `_submit_overlay_range` support `ShapeQuery`, `starts`, `clash_weight`, `max_preiters`, `max_postiters`, and `clash_overlap`; `moloverlay` supports `--force-field`, `--gaussian`, `.sq` queries, auto-matched query preparation, and Track B search flags; `moloverlay serve` supports multi-shard serving, Track B query parameters, and non-blocking `/health` (`ThreadingHTTPServer` with a GPU lock).
- [x] **Multi-conformer SDF grouping (Stage 1).** `ShapeSet.from_sdf`, `ShapeSet.iter_sdf`, and `moloverlay prepare` support `group_by` (`_Name` or an SD property): full loads keep all matching records under one `mol_index`, while streaming `iter_sdf` and `prepare --shard-size` coalesce consecutive matching records under one `mol_index` within the same shard and reject nonconsecutive repeated keys.
- [x] **Large-library screening and export scalability (Stage 1).** `screen` lifts the 65,536-pair clamp via `_DEFAULT_CHUNK_SIZE`, `_rank_scores`, `_rank_rrf`, and `knn` use `np.argpartition`, `all_vs_all` shares double-buffered GPU submission, exact RRF uses spooled binary merges instead of SQLite inserts, and `--source` aligned-SDF export looks up selected hits in an embedded per-conformer byte-offset index and sorts those hits by source offset in `O(K log K)` (`1` seek per hit up to 64 KiB, `2` seeks when stream-verifying larger spans) for indexed binary `.shapes` archives backed by regular uncompressed inputs.

## Track D: Kernel optimization and precision modes

Run timing comparisons and tuning on an idle GPU with repeatable thermals (Stage 3 / Stage 5); kernel implementations and oracle parity tests can be drafted beforehand (Stage 2). Keep kernel micro-tuning behind clean A/B measurements against `benchmarks/run.py` and the accuracy gates in [design.md](design.md#verification).

- **Float32 kernel and GPU optimization.**
  - [x] Record an idle-GPU baseline for single-query and batched overlay with transforms, `scores_only=True`, and joint shape/color search. [M4 Pro Track D benchmark](../benchmarks/results/2026-11-29-track-d-m4pro.md)
  - [x] Reuse the reciprocal alpha sum and Gaussian exponent coefficient in the overlap and gradient. Early cutoff branching increased batched wall time by 3.1%.
  - [x] Compose the search step directly in quaternion space. Throughput rose 3.3% after the pair arithmetic change.
  - [x] Benchmark sorting conformers by `(degenerate_axes, n_atoms)`. The resident sorted library showed no measurable throughput gain.
  - [x] Benchmark inner-loop unrolling. Four-way unrolling cut resident batch wall time by 0.9% with identical scores.
  - [x] Time the `half` 7-pose nudged start picker. The prototype saved less than 0.5% and increased the number of NCI score differences. The picker uses `float32`.
  - [x] Overlap shard loading and upload with GPU execution. `overlay_shards` uses two pending Metal command buffers and returns the same scores and transforms as resident overlay.
  - [x] Measure default search after the Track B kernel changes against `f707217` and record baselines for weighted color, color-gradient climb, fragment starts, receptor exclusions, exact Gaussian, and `electrostatic_score` (Stage 3 idle-GPU run complete). [Stage 3 audit](../benchmarks/results/2026-12-19-track-b-m4pro.md)
  - [x] Specialize `overlay`, `overlay_partial`, `overlay_reduce`, and `score_pair` with Metal function constants (`MTLFunctionConstantValues`) so the default inertial `opt_param=1.0` path skips Track B, custom-start, and joint-color inner-loop branches (Stage 3 A/B verified: `-9.4%` to `-22.6%` from Stage 2's six constants, plus `-0.7%` to `-4.2%` from Stage 3's `kCustomStarts`, `kJointColor`, and direct `a.w == b.w`).
  - [x] Split receptor exclusions across `lanes.groups` in `overlap_gradient` and `clash_sum` (Stage 3 A/B verified: `-37.0%` / `1.59x` faster on 128 exclusions, zero non-exclusion overhead) and parallelize/chunk large `starts="atoms"|"features"` dispatches for GPU watchdog safety (`-7.3%` on `starts-atoms`).
  - [x] Tune `screen` chunk sizing on single- and multi-query workloads (keeping `_DEFAULT_CHUNK_SIZE = 262_144` as the Pareto optimum across `Q=1..32` and `max`/`rrf`) and evaluate `MTLBinaryArchive` shader caching (rejected because macOS's built-in cache already cuts warm shader and pipeline creation to 1.6 ms).
- **Precision mode experiments.**
  - [x] Evaluate mixed precision for Cycle 0 with `float32` polishing, and half-precision gradient products with a `float32` objective. Both prototypes slowed the search and missed the RDKit accuracy bars. Search uses `float32`.
  - [x] Evaluate packed `half2` search on a quiet GPU and against DUD-E enrichment. The faster prototypes changed EF1% on two targets each, so the release keeps a single precision mode.

[Follow-up measurements and precision decisions](../benchmarks/results/2026-11-29-track-d-roadmap.md)

## Track E: Documentation, benchmarks, visuals, and distribution

Make `moloverlay` easy to understand, verify, reproduce, and install.

- [x] **Benchmark guide and results index.** The [guide](../benchmarks/README.md) covers the scripts, measurement methodology, commit and chip provenance, and how to contribute results from another Apple Silicon Mac.
- [x] **Reproducible benchmark figures.** The [figure generator](../benchmarks/plot.py) uses JSON reports to render throughput, DUD-E enrichment and residuals, GPU size scaling and evaluation cost, progression by commit and chip, resident HTTP scaling, Track B mode throughput, LIT-PCBA enrichment, and DUD-E/LIT-PCBA ablations in light and dark SVG or PNG.
- [x] **README.** The [project overview](../README.md) shows an aligned molecular overlay, benchmark plots, installation, and the public Python API.
- [x] **User documentation.** See [Getting started](getting-started.md), the [Cookbook](cookbook.md), [Coordinates and transforms](coordinates.md), and the [Comparison and FAQ](comparison.md).
- [x] **Track B recipes.** Document pose refinement, fragment starts, custom force fields, consensus queries, exclusions, and fixed-pose electrostatic rescoring. [Cookbook](cookbook.md#refine-a-pose-or-align-a-fragment)
- [x] **Large-library screening guide.** Document sharded preparation, ranking and fusion, similarity blocks, CLI exports, and the resident HTTP API. [Screening guide](screening.md)
- [x] **Desktop viewer macros.** Send 3D SDF queries from PyMOL and ChimeraX and open the aligned hits returned by the resident server. [Viewer commands](screening.md#inspect-aligned-hits)
- [x] **Large-library measurements and new plots (Stage 3 complete).** Recorded idle-GPU mapped startup, resident memory, and loopback HTTP screening latency across 100k, 1M, and 5M conformers plus Track B and `screen` throughput on `7ae5299`, and rendered `resident-http` and `track-b` light/dark SVGs. [Resident HTTP report](../benchmarks/results/2026-12-19-resident-http.md) · [Stage 3 audit](../benchmarks/results/2026-12-19-track-b-m4pro.md)
- [x] **Clean post-Track B/C headline reports (Stage 3 complete).** Re-ran `benchmarks/run.py` and 8-target `benchmarks/enrichment.py` on clean commit `7ae5299`, updated `README.md`, `benchmarks/README.md`, `docs/design.md`, and `docs/comparison.md`, and regenerated all light/dark SVG figures. [M4 Pro throughput](../benchmarks/results/2026-12-19-m4pro.md) · [DUD-E parity](../benchmarks/results/2026-12-19-dude-enrichment.md)
- **Expanded virtual screening validation (Stage 2; complete)**
  - [x] Run all eight DUD-E diverse targets with zero subsampling and ablate `opt_param` against default RDKit. [Eight-target report](../benchmarks/results/2026-11-29-dude-enrichment.md)
  - [x] Benchmark LIT-PCBA. [Six-target multi-template LIT-PCBA report](../benchmarks/results/2026-12-13-lit-pcba-validation.md)
  - [x] Ablate Mills-Dean color features, color-gradient climb, and receptor exclusion volumes in virtual screening across DUD-E and LIT-PCBA. [DUD-E ablations](../benchmarks/results/2026-12-13-dude-ablations.md) · [LIT-PCBA ablations](../benchmarks/results/2026-12-13-lit-pcba-validation.md)
  - [x] Validate consensus queries vs multi-template RRF and electrostatic rescoring on aligned screening hits, and compare `gaussian="exact"` and ESP scoring with `CDPKit 1.3.0` (`CDPL.Shape`) and `espsim 0.0.1`. [External engine comparison](../benchmarks/results/2026-12-13-external-exact-comparison.md)
- **Packaging and ecosystem (Stage 4; no idle GPU needed)**
  - [x] Generate `_core.pyi` using nanobind and verify that wheels include it (PR #17).
  - [x] Replace C23 `#embed` with a CMake-generated header for broader macOS/conda-forge Clang compatibility, verify `docs/pypi.md` and `twine check --strict` in `scripts/build-wheels.sh`, and add a CPU-only GitHub Actions workflow (`index.py --check`, `enrichment.py --self-test`, `plot.py` determinism, `_core.pyi` type checks).
  - [x] Publish wheels and source distributions to PyPI and update repo install docs from GitHub URLs to PyPI. [Release guide](releasing.md#publish-to-pypi)
  - [ ] Add a conda-forge feedstock. [Recipe requirements](releasing.md#submit-to-conda-forge)

## Deferred

- **Hosted GPU CI:** deferred because running the Metal test and benchmark suites requires an Apple Silicon GPU runner; GPU verification runs locally via `uv run pytest` and `scripts/build-wheels.sh`, while non-GPU checks are tracked under Track E (Stage 4).
- **Per-family `kSimdGroups` tuning (`Apple7`/`Apple8` vs. `Apple9`, Stage 5):** current kernels use baseline `Apple7` Metal with no M4-only features; parameterizing `kSimdGroups` via a Metal function constant waits until M1 to M3 profiling data is available.

## Scope boundaries

- **No conformer generation.** Porting RDKit `ETKDGv3` and force-field minimization is an order of magnitude larger than `moloverlay` and would turn a focused 3D shape-overlay engine into a general cheminformatics library. Conformer generation stays offline (RDKit, OMEGA, or external tools) and feeds `moloverlay` via `ShapeSet.save` and `ShapeSet.load`.
- **RDKit stays at the Python boundary.** The C++ extension (`_core.mm`) never links `libRDKit*.dylib`, keeping wheels portable across RDKit versions and Python environments.
- **Minimal core dependencies.** Core installation requires only `numpy`. RDKit and Parquet (`pyarrow`) stay optional extras; plotting and notebook 3D visualization stay outside core package dependencies.
- **No M5/M6 tensor-core rewrite for Gaussian overlay.** Metal 4 Neural Accelerators target dense matrix multiplication tiles, which fit `K = 3` nonlinear `exp(-gamma * d^2)` pair loops with a 4.5 Å cutoff and sequential line searches poorly. Future Apple Silicon gains come from regular `float32` SIMD ALU throughput and occupancy.

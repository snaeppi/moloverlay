# metal-rocs roadmap

metal-rocs aims to be a full-featured, open-source alternative to OpenEye FastROCS on Apple Silicon.

Work is organized into five parallel tracks rather than a strictly linear sequence. Hardware micro-optimization requires an idle GPU and repeatable thermals, so performance tuning (Track D) is decoupled from feature, algorithm, tooling, and documentation work (Tracks A, B, C, and E). New algorithms can land at baseline performance with oracle parity tests first and be tuned later on a quiet machine.

| Track | Focus | Needs quiet GPU? | Main dependencies |
| --- | --- | --- | --- |
| [Track A](#track-a-data-format-metadata-and-scoring-metrics) | 16 KB-aligned `.mrocs` + `mmap`, molecule metadata, Tversky & `ScaledColor` | No | Reserve optional schema fields for Track B weights/color models and Track C `mmap` |
| [Track B](#track-b-search-algorithms-and-scientific-features) | `ShapeQuery`, color force fields, exclusion volumes, subshape, custom starts, electrostatics | No (baseline perf) | Complete major kernel-level changes before final Track D tuning |
| [Track C](#track-c-large-scale-screening-cli-and-fastrocs-server) | Chunked `top_k`, `all_vs_all`, sharded `mmap`, CLI, persistent HTTP server | No | Builds on `scores_only` and Track A `.mrocs` format |
| [Track D](#track-d-kernel-optimization-and-precision-modes) | Idle-GPU baselines, float32 kernel tuning, mixed precision, `half2`, async streaming | **Yes** | Runs opportunistically on an idle machine |
| [Track E](#track-e-documentation-benchmarks-visuals-and-distribution) | `benchmarks/README.md`, plots, user docs, validation studies, PyPI/conda-forge | No | None; advances continuously alongside other tracks |

## Completed milestones

Items 1 to 7 are complete on `main` (`PR #1` to `PR #9`, `PR #13` to `PR #15`).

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

- [x] **Versioned, 16 KB-aligned `.mrocs` files.** Save aligned arrays, load read-only mapped host views, and read legacy `.npz` archives. The directory reserves section IDs for color force-field descriptors and per-atom and per-feature weights and radii. [ShapeSet file format](design.md#shapeset-file-format)
- [x] **Molecule metadata in `ShapeSet`.** Save optional names and identifiers in `molecule_names`, keyed by `mol_index`, and retain them when selecting or reindexing conformers.
- [x] **Extended metrics and SDF export.** Expose `color_overlap`, the shape, color, and combo variants of RefTversky and FitTversky, ScaledColor, and weighted Tanimoto combos on both score result types. Export aligned conformers and score properties with `write_aligned_sdf`.

## Track B: Search algorithms and scientific features

Expand from RDKit `rdShapeAlign` parity to a full ROCS feature set. Implement each feature at baseline performance and verify against RDKit or analytical oracles before Track D kernel tuning.

- **Optimizer controls.** Expose `max_preiters` and `max_postiters` on `overlay` and `overlay_batch` to match `rdShapeAlign.AlignShapes`.
- **General pharmacophore (color) force fields.** Move beyond hardcoded 5-type equality (`a.w == b.w`) and a single radius (`1.08265 Å`) to a small symmetric `T x T` type-interaction/weight matrix, per-type radii, and per-feature weights:
  - Keep RDKit's 5 Gobbi-Poppinger families as the default.
  - Add an Implicit Mills-Dean-style preset (including hydrophobes and richer type interactions).
  - Support user-supplied SMARTS definitions and RDKit `ShapeInputOptions` parity (`atomSubset`, `notColorAtoms`, `customFeatures`, custom `atomRadii`).
- **First-class `ShapeQuery` abstraction (OpenEye `.sq` equivalent).** A serializable query representation generalizing a single-conformer `ShapeSet`:
  - **Multi-ligand consensus queries** merged from several pre-aligned crystal ligands with optional per-ligand weights.
  - **Editable pharmacophores** (enable/disable individual features, upweight critical interactions, add synthetic features).
  - **Receptor exclusion volumes** modeled as negative-weight pocket-atom Gaussians, providing both post-alignment `clash_overlap` scoring and optional clash penalties during optimization.
- **Additional search and parameterization modes.**
  - **Custom start poses (`initial_poses` / `starts="current"`).** Refine docked or MCS-aligned poses locally without inertial re-centering.
  - **Subshape / fragment starts.** Seed start translations on query rings, pharmacophore features, or heavy atoms so small fragments align into subpockets of larger ligands instead of trapping at the query centroid.
  - **Exact `exp` / Grant-Pickup mode.** Optional exact exponential evaluation (alongside the default RDKit-exact `pubchem_exp`) for direct benchmarking against commercial FastROCS and ROSHAMBO2.
- **3D electrostatic rescoring (ESP-Sim / EON-style, long-term).** Add a fixed-pose GPU kernel that evaluates 3D electrostatic Tanimoto similarity (Gaussian/Coulomb overlap of per-atom partial charges) at the aligned overlay pose.

## Track C: Large-scale screening, CLI, and FastROCS server

Turn `metal-rocs` into a practical end-to-end virtual screening engine that takes advantage of Apple Silicon unified memory (36 to 512 GB).

- [x] **Chunked top-K screening and multi-query fusion.** `screen` ranks a resident or sharded library using bounded score blocks and keeps up to K hits between blocks. It supports max, mean, and exact reciprocal rank fusion.
- [x] **All-vs-all and k-NN 3D similarity.** `all_vs_all` streams directed conformer similarity blocks, and `knn` streams the best neighbors per conformer. Both omit transforms.
- [x] **Zero-copy `mmap` and sharded out-of-core libraries.** Bind the aligned atom, feature, and offset sections as Metal buffers when supported. Sharded screening overlaps submission and result collection using the same pipeline as `overlay_shards`.
- [x] **CLI (`metalrocs`).** `prepare` converts 3D SDF and CXSMILES inputs into archives. `screen` writes CSV or Parquet score tables and aligned SDF hits.
- [x] **Persistent HTTP server (`metalrocs serve`).** Keep one prepared library resident for local or LAN queries. View aligned hits in Jupyter with the cookbook recipe. Viewer macros and latency measurements are tracked in Track E. [Screening guide](screening.md)

## Track D: Kernel optimization and precision modes

Run on an idle GPU with repeatable thermals. Keep kernel micro-tuning behind clean A/B measurements against `benchmarks/run.py` and the accuracy gates in [design.md](design.md#verification).

- **Float32 kernel and GPU optimization.**
  - [x] Record an idle-GPU baseline for single-query and batched overlay with transforms, `scores_only=True`, and joint shape/color search. [M4 Pro Track D benchmark](../benchmarks/results/2026-11-29-track-d-m4pro.md)
  - [x] Reuse the reciprocal alpha sum and Gaussian exponent coefficient in the overlap and gradient. Early cutoff branching increased batched wall time by 3.1%.
  - [x] Compose the search step directly in quaternion space. Throughput rose 3.3% after the pair arithmetic change.
  - [x] Benchmark sorting conformers by `(degenerate_axes, n_atoms)`. The resident sorted library showed no measurable throughput gain.
  - [x] Benchmark inner-loop unrolling. Four-way unrolling cut resident batch wall time by 0.9% with identical scores.
  - [x] Time the `half` 7-pose nudged start picker. The prototype saved less than 0.5% and increased the number of NCI score differences. The picker uses `float32`.
  - [x] Overlap shard loading and upload with GPU execution. `overlay_shards` uses two pending Metal command buffers and returns the same scores and transforms as resident overlay.
- **Precision mode experiments.**
  - [x] Evaluate mixed precision for Cycle 0 with `float32` polishing, and half-precision gradient products with a `float32` objective. Both prototypes slowed the search and missed the RDKit accuracy bars. Search uses `float32`.
  - [x] Evaluate packed `half2` search on a quiet GPU and against DUD-E enrichment. The faster prototypes changed EF1% on two targets each, so the release keeps a single precision mode.

[Follow-up measurements and precision decisions](../benchmarks/results/2026-11-29-track-d-roadmap.md)

## Track E: Documentation, benchmarks, visuals, and distribution

Make `metal-rocs` easy to understand, verify, reproduce, and install.

- [x] **Benchmark guide and results index.** The [guide](../benchmarks/README.md) covers the scripts, measurement methodology, commit and chip provenance, and how to contribute results from another Apple Silicon Mac.
- [x] **Reproducible benchmark figures.** The [figure generator](../benchmarks/plot.py) uses JSON reports to render throughput, DUD-E enrichment and residuals, GPU size scaling and evaluation cost, and progression by commit and chip in light and dark SVG or PNG.
- [x] **README.** The [project overview](../README.md) shows an aligned molecular overlay, benchmark plots, installation, and the public Python API.
- [x] **User documentation.** See [Getting started](getting-started.md), the [Cookbook](cookbook.md), [Coordinates and transforms](coordinates.md), and the [Comparison and FAQ](comparison.md).
- [x] **Large-library screening guide.** Document sharded preparation, ranking and fusion, similarity blocks, CLI exports, and the resident HTTP API. [Screening guide](screening.md)
- [ ] **Desktop viewer macros.** Add PyMOL and ChimeraX clients for sending 3D queries to the resident server and loading aligned hits.
- [ ] **Large-library measurements.** Record mapped startup, resident memory, and HTTP screening latency at several library sizes on an idle GPU.
- **Expanded virtual screening validation**
  - [x] Run all eight DUD-E diverse targets with zero subsampling and ablate `opt_param` against default RDKit. [Eight-target report](../benchmarks/results/2026-11-29-dude-enrichment.md)
  - [ ] Benchmark LIT-PCBA.
  - [ ] Ablate Mills-Dean color features and exclusion volumes after Track B lands them.
- **Packaging and ecosystem**
  - [x] Generate `_core.pyi` using nanobind and verify that wheels include it (PR #17).
  - [ ] Publish wheels and source distributions to PyPI.
  - [ ] Add a conda-forge feedstock.

## Deferred

- **Hosted CI:** deferred because running the test and benchmark suites requires a Metal GPU runner; verification runs locally via `uv run pytest` and `scripts/build-wheels.sh`.
- **Per-family `kSimdGroups` tuning (`Apple7`/`Apple8` vs. `Apple9`):** current kernels use baseline `Apple7` Metal with no M4-only features; parameterizing `kSimdGroups` via a Metal function constant waits until M1 to M3 profiling data is available.

## Scope boundaries

- **No conformer generation.** Porting RDKit `ETKDGv3` and force-field minimization is an order of magnitude larger than `metal-rocs` and would turn a focused FastROCS engine into a general cheminformatics library. Conformer generation stays offline (RDKit, OMEGA, or external tools) and feeds `metal-rocs` via `ShapeSet.save` and `ShapeSet.load`.
- **RDKit stays at the Python boundary.** The C++ extension (`_core.mm`) never links `libRDKit*.dylib`, keeping wheels portable across RDKit versions and Python environments.
- **Minimal core dependencies.** Core installation requires only `numpy`. RDKit, CLI/server dependencies, plotting, and 3D visualization helpers stay optional extras.
- **No M5/M6 tensor-core rewrite for Gaussian overlay.** Metal 4 Neural Accelerators target dense matrix multiplication tiles, which fit `K = 3` nonlinear `exp(-gamma * d^2)` pair loops with a 4.5 Å cutoff and sequential line searches poorly. Future Apple Silicon gains come from regular SIMD ALU throughput, occupancy, and `half2` packing.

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

- **Versioned, 16 KB-aligned `.mrocs` binary format.** Evolve beyond the initial `.npz` archive to a versioned binary format whose array payloads align to 16 KB (Apple Silicon ARM64 page size), enabling Track C zero-copy `mmap` directly into Metal (`newBufferWithBytesNoCopy`). Reserve optional sections for molecule metadata, color force-field descriptors, and per-atom or per-feature weights and radii.
- **Molecule metadata in `ShapeSet`.** Persist optional molecule identifiers/names (such as SDF `_Name`, ZINC, or ChEMBL IDs) alongside `mol_index` and `conf_id` so reloaded databases do not rely on an external sidecar mapping.
- **Extended similarity metrics and export helpers.**
  - Expose `color_overlap` on `Scores` and `MoleculeScores`.
  - Add `RefTversky` and `FitTversky` (shape, color, and combo variants), `ScaledColor` (query-scaled color overlap for queries with few features), and customizable combo weights (`w_shape * shape + w_color * color`).
  - Add an aligned SDF export helper that applies transforms and attaches score SD properties (`shape_tanimoto`, `color_tanimoto`, `tanimoto_combo`, etc.).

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

- **Chunked top-K screening and multi-query fusion.** Add a high-level `screen(queries, database, top_k=..., by=..., per_molecule=True)` API that chunks GPU dispatches beneath `maxBufferLength`, reduces conformers to best-per-molecule on the fly, keeps peak host memory `O(K)`, and supports multi-query fusion (`max`, `mean`, reciprocal rank fusion).
- **All-vs-all and k-NN 3D similarity.** Chunked `all_vs_all` / sparse k-NN search for 3D clustering, MaxMin diversity selection, and SAR-cliff matrices without materializing full `(N, N, 4, 4)` transform tensors.
- **Zero-copy `mmap` and sharded out-of-core libraries.** Bind 16 KB-aligned `.mrocs` files directly as Metal buffers (`newBufferWithBytesNoCopy`) for instant startup on large resident libraries, and stream sharded libraries when databases exceed RAM.
- **CLI (`metalrocs`).** Thin command-line interface built on optional dependencies:
  - `metalrocs prepare` to convert SDF/SMILES-3D libraries into persisted databases.
  - `metalrocs screen` to query databases and write aligned top-K hits to SDF (with score SD properties) plus CSV/Parquet score tables.
- **Persistent FastROCS server (`metalrocs serve`) and viewer integrations.** Keep multi-million conformer databases resident in unified GPU memory behind a lightweight local/LAN HTTP API for sub-second interactive screening, paired with optional PyMOL / ChimeraX client macros and Jupyter (`py3Dmol`) visualization helpers.

## Track D: Kernel optimization and precision modes

Run on an idle GPU with repeatable thermals. Keep kernel micro-tuning behind clean A/B measurements against `benchmarks/run.py` and the accuracy gates in [design.md](design.md#verification).

- **Float32 kernel and GPU optimization.**
  - [ ] Establish an idle-GPU baseline for `overlay_batch`, fused Metal post-processing, `scores_only=True`, and `opt_param < 1.0` against the single-query baseline (`benchmarks/results/2026-11-26-m4pro.md`).
  - [ ] Simplify inner-loop pair arithmetic: compute `inv_s = 1 / (a.w + b.w)` and `rsqrt(s)` once, reuse `gamma = a.w * b.w * inv_s` in `overlap_gradient`, and benchmark early `d2 >= kCutoff2` skipping and inner-loop unrolling.
  - [ ] Replace `pose_of`, `after`, and `rigid_of` inside `climb` with direct quaternion composition to cut the 3.5 ns fixed overhead per evaluation (44% of small-conformer time).
  - [ ] Benchmark sorting conformers by `(degenerate_axes, n_atoms)` to improve SIMD-group load balance across threadgroups.
  - [ ] Time the `half` 7-pose nudged start picker on a quiet GPU (already parity-verified in prototypes).
  - [ ] Overlap disk/shard I/O with GPU execution using async double-buffered Metal command buffers for sharded Track C screening.
- **Precision modes (`full`, mixed precision, and fast `half2`).**
  - [ ] **Mixed precision (primary):** speed up search with minimal accuracy loss, for example by decoupling Cycle 0 early stopping from `binary16` noise while polishing Cycle 1 in `float32`, while keeping a strict full-precision `float32` mode available if any tradeoff remains.
  - [ ] **Fast `half2` mode (secondary):** evaluate an opt-in low-precision mode using packed `half2` arithmetic, gated on quiet-GPU speedup and DUD-E enrichment parity rather than strict `1e-4` per-pair parity.

## Track E: Documentation, benchmarks, visuals, and distribution

Make `metal-rocs` easy to understand, verify, reproduce, and install.

- **Benchmarks guide (`benchmarks/README.md`).** Document every script (`run.py`, `enrichment.py`, `conformers.py`, `peak_fp32.swift`, `data/select_nci.py`), fairness and methodology choices (interleaved runs, `PrepareConformer` accounting, quiet-GPU requirements, caching, tie-safe enrichment), a results changelog/index mapping `benchmarks/results/*` to commits and chips, and a copy-paste workflow for contributing benchmarks from other Apple Silicon chips (M1 to M4/M5 Base/Pro/Max/Ultra).
- **Reproducible benchmark plots (`benchmarks/plot.py`).** Generate SVG/PNG figures directly from the JSON reports (supporting GitHub light and dark themes):
  - Throughput comparison (RDKit 1-core, RDKit multi-core end-to-end and align-only estimate, `metal-rocs` standard and 1M tiled, with min-max range markers).
  - DUD-E enrichment parity (paired ROC-AUC, BEDROC(20), and EF1% against RDKit) and pairwise score parity / residual histogram.
  - GPU size-scaling and bottleneck breakdown (`overlays/s` and lane utilization by heavy-atom bucket; `ns/evaluation` vs `pair steps/evaluation` linear fit).
  - Optimization progression across commits and Apple Silicon tiers.
- **README polish.** Add a 3D molecular overlay hero graphic (crystal query + aligned hit with pharmacophore spheres), embed the throughput and DUD-E parity plots, and add an Install section, API-at-a-glance table, and a concise `apply_transform` snippet.
- **User-facing documentation (`docs/`).** Keep [design.md](design.md) as the architecture and algorithm engineering reference, and add user guides:
  - Getting Started and Cookbook (SDF screening, per-molecule aggregation, multi-query batching, scoring docked poses, aligned SDF export, Jupyter `py3Dmol` visualization).
  - Coordinate and `4x4` transform convention reference (including `SO(3)` proper-rotation chirality preservation and how `frame` relates to `transform`).
  - Comparison and FAQ covering RDKit `rdShapeAlign`, OpenEye FastROCS, ROSHAMBO / ROSHAMBO2, and Shape-It.
- **Expanded virtual screening validation.** All 8 DUD-E diverse targets now run with zero subsampling, and `benchmarks/enrichment.py --opt-params` ablates `opt_param` against default RDKit. See the [8-target report](../benchmarks/results/2026-11-29-dude-enrichment.md). Remaining:
  - [ ] LIT-PCBA benchmarks.
  - [ ] Ablate Mills-Dean color features and exclusion volumes once Track B lands them.
- **Packaging and ecosystem.** Generate `_core.pyi` type stubs via nanobind, publish wheels and sdists to PyPI, and add a `conda-forge` feedstock for conda/mamba/pixi users.

## Deferred

- **Hosted CI:** deferred because running the test and benchmark suites requires a Metal GPU runner; verification runs locally via `uv run pytest` and `scripts/build-wheels.sh`.
- **Per-family `kSimdGroups` tuning (`Apple7`/`Apple8` vs. `Apple9`):** current kernels use baseline `Apple7` Metal with no M4-only features; parameterizing `kSimdGroups` via a Metal function constant waits until M1 to M3 profiling data is available.

## Scope boundaries

- **No conformer generation.** Porting RDKit `ETKDGv3` and force-field minimization is an order of magnitude larger than `metal-rocs` and would turn a focused FastROCS engine into a general cheminformatics library. Conformer generation stays offline (RDKit, OMEGA, or external tools) and feeds `metal-rocs` via `ShapeSet.save` and `ShapeSet.load`.
- **RDKit stays at the Python boundary.** The C++ extension (`_core.mm`) never links `libRDKit*.dylib`, keeping wheels portable across RDKit versions and Python environments.
- **Minimal core dependencies.** Core installation requires only `numpy`. RDKit, CLI/server dependencies, plotting, and 3D visualization helpers stay optional extras.
- **No M5/M6 tensor-core rewrite for Gaussian overlay.** Metal 4 Neural Accelerators target dense matrix multiplication tiles, which fit `K = 3` nonlinear `exp(-gamma * d^2)` pair loops with a 4.5 Å cutoff and sequential line searches poorly. Future Apple Silicon gains come from regular SIMD ALU throughput, occupancy, and `half2` packing.

# metal-rocs design

metal-rocs is an open source shape overlay engine for the Apple Silicon GPU, in the style of OpenEye FastROCS, with Python bindings. Its speed and accuracy are benchmarked against RDKit.

This page explains the scoring model, the search, the data shape, and how the work maps onto the GPU. It records the decisions behind them so you can change one without breaking the others.

## Scoring model

The scoring model matches RDKit `rdShapeAlign`, so an accuracy comparison measures the search and nothing else. `rdShapeAlign` wraps NCBI [pubchem-align3d](https://github.com/ncbi/pubchem-align3d), which is public domain. You can read its source and port its algorithm.

- Each heavy atom is a Gaussian with weight `p = 2.7` and `alpha = kappa / r**2`, with `kappa = pi / (4 * pi / (3 * p)) ** (2 / 3)`.
- The radius `r` comes from the Bondi table in RDKit `External/pubchem_shape/PubChemShape.cpp`. Hydrogens are left out.
- The overlap of two shapes is the first-order sum over atom pairs, `V_AB = sum_ij p**2 * (pi / (a_i + a_j)) ** 1.5 * E(-a_i * a_j / (a_i + a_j) * d_ij**2)`.
- `E(x)` is not `exp(x)`. pubchem-align3d `shape_math_functions.hpp` defines its own `Align3D::exp` as `expApproxDouble`, which returns `(1 + x / 1024) ** 1024` by ten squarings in double. Every overlap in RDKit goes through it. metal-rocs uses the same `E`, because `exp` instead costs 6e-4 relative on `V_AA` and up to 3.6e-4 on the shape Tanimoto, which fails the `1e-4` parity gate on its own. The GPU evaluates `E` as `exp(x - x**2 / 2048 + x**3 / 3145728 - x**4 / 4294967296)`, the series for `1024 * log1p(x / 1024)`, which holds the identity to 3e-11 over the `x > -12` that the 4.5 Å cutoff allows and avoids amplifying rounding by the 2**10 of repeated squaring.
- RDKit skips pairs farther apart than 4.5 Å. metal-rocs uses the same cutoff.
- The shape Tanimoto is `V_AB / (V_AA + V_BB - V_AB)`.

Color features, also called pharmacophore features, follow RDKit `PubChemShape.cpp` with its default options.

- There are five families, typed 1 to 5: donor, acceptor, ring, basic, and acidic. Each family is a list of SMARTS from `PubChemShape.cpp`. The ring family has five patterns, for rings of 3 to 7 atoms. Every match of every pattern is one feature.
- A feature sits at the mean of its matched atoms, in the same inertial frame as the atoms.
- Every feature is a Gaussian with radius 1.08265, so `alpha = kappa / 1.08265**2`, about 2.0.
- The color overlap sums the same pair term as the shape overlap, with the same `E` and the same 4.5 Å cutoff, over pairs of features of equal type only.
- The color Tanimoto is `C_AB / (C_AA + C_BB - C_AB)`, where `C_AA` is a conformer's color self overlap. It is 0 when that denominator is not positive, which happens when the two conformers share no feature type. RDKit `ScoreMol` returns NaN there instead, and `AlignShapes` returns 0.
- TanimotoCombo, as in FastROCS, is the shape Tanimoto plus the color Tanimoto, from 0 to 2.

RDKit's `AlignShapes` keeps the shape gradient inside its line-search climb and uses `opt_param` across `[0.0, 1.0]` to rank poses by `opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto`. metal-rocs applies that same ranking across the 7-pose nudged start picker, Cycle 0 pruning, and Cycle 1 winner selection, skipping color evaluations during search when `opt_param == 1.0` or when a pair shares no feature type.

## Search

The search follows pubchem-align3d. Each conformer moves into its inertial frame. The optimizer tries the same quaternion start poses and climbs the overlap gradient over a quaternion and a translation with the same step rules.

The climb runs in two cycles, as in pubchem-align3d. The first cycle runs up to 10 iterations from every start pose. The second runs up to 30 more from where the first stopped, keeping only starts whose combined `opt_param` score after the first cycle exceeds 0.7 times the best score reached across all starts. A start carries its pose, overlap, last gradient, and step sizes from one cycle into the next. The best pose comes from the second cycle. So metal-rocs runs the starts and iterations that RDKit runs, and a speed gap comes from the hardware and the parallel work, not from a cheaper search.

metal-rocs makes one change. When a step fails, pubchem-align3d restores only `7 * sizeof(float)` bytes of the previous pose, which is stored as doubles. Its pose can then disagree with its score. metal-rocs restores the whole pose. RDKit 2026.09.2 behaves as if it restores the whole pose too. A float64 replay of the search that restores the whole pose matches RDKit's color on all 576 test pairs, and one that restores 28 bytes disagrees on 0.7% of them.

When no start pose overlaps the query at all, every start scores 0 after the first cycle (`prelim <= 0.0f`). pubchem-align3d then drops every start and returns a score of 0 with a pose it never computed. The same happens when `opt_param == 0.0` and no Cycle 0 start achieves positive color overlap. metal-rocs runs every start through the second cycle instead (`prelim > 0.0f` gates Cycle 1 pruning), keeps the first winner on positive-score ties to match RDKit `AlignShapes`, and breaks all-zero ties by shape overlap so it always returns finite scores with a valid pose it computed.

On the benchmark set, all but one of the 44,970 pairs land within 0.02 of RDKit's shape Tanimoto, and 99.98% within 0.02 of its color Tanimoto. Within 1e-4, 99.64% of pairs match for shape and 98.23% for color, up from 99.55% and 97.97% before start pruning. The mean differences are 5e-6 for shape and 3e-5 for color.

Color is more sensitive than shape to where the climb stops. The climb's last steps accept or stop on overlap changes of about 1e-4, out of an overlap near 400. The GPU computes in float32, and its rounding sometimes decides one of those steps the other way from RDKit's double arithmetic. The end pose then moves by about 0.01 Å. The shape Tanimoto barely changes, because it is flat at its optimum, but the color Tanimoto changes linearly with the pose. On the 576 test pairs, a float64 replay of the metal-rocs search matches RDKit on every pair, with color within 2e-6. Without start pruning, as metal-rocs ran before, the replay matches 99.7% of pairs. With its pose and overlap rounded to float32, as on the GPU, the replay matches 98.1%, and the GPU matches 97.4%, up from 97.0% before start pruning. The GPU's share moves by a few pairs with the order of the float32 sums. A compensated sum for the overlap cut its rounding error by 40% but did not reduce the misses, and it cost 11% of throughput, so the kernels keep plain float32 sums.

## Data shape

A `ShapeSet` holds many conformers packed into flat arrays. A query is a `ShapeSet` with one conformer for `overlay` and `score`, or multiple conformers for `overlay_batch` and `score_batch`.

| Field | Type | Meaning |
| --- | --- | --- |
| `atoms` | `float32[N, 4]` | `x, y, z, alpha` of each heavy atom, in its conformer's inertial frame |
| `offsets` | `uint32[n + 1]` | Conformer `k` owns `atoms[offsets[k]:offsets[k + 1]]` |
| `self_overlap` | `float32[n]` | `V_AA` of each conformer |
| `features` | `float32[F, 4]` | `x, y, z, type` of each color feature, in its conformer's inertial frame. `type` is 1 to 5. |
| `feature_offsets` | `uint32[n + 1]` | Conformer `k` owns `features[feature_offsets[k]:feature_offsets[k + 1]]` |
| `self_color` | `float32[n]` | Color self overlap `C_AA` of each conformer |
| `frame` | `float32[n, 4, 4]` | Maps inertial-frame coordinates back to the input coordinates |
| `mol_index` | `int32[n]` | Index of the input molecule |
| `conf_id` | `int32[n]` | RDKit conformer id |
| `degenerate_axes` | `bool[n]` | True when the shape is near spherical or near cylindrical, by pubchem-align3d's `CalculateQrat` test |

`ShapeSet.from_rdkit(mols, conf_ids=None, color=True, *, workers=1, skip_invalid=False)` reads molecules with optional spawn multiprocessing, `ShapeSet.from_sdf` loads an SDF file into one `ShapeSet`, and `ShapeSet.iter_rdkit` and `ShapeSet.iter_sdf` stream bounded conformer batches from iterators or disk. `ShapeSet.from_arrays` accepts raw NumPy coordinates and features directly, and `ShapeSet.save` and `ShapeSet.load` write and reload atomic binary `.npz` archives (verified via `zipfile`) without importing RDKit. `ShapeSet` instances expose read-only array views and support integer, slice, boolean-mask, and sequence indexing as well as `ShapeSet.concat`. With `color=False`, `features` is empty, `feature_offsets` is all zeros, and `self_color` is zeros. A conformer with no features behaves the same way, so a pair scores color when both conformers have features of a shared type, and 0 otherwise.

`degenerate_axes` picks the number of start poses. It runs over the atoms and the feature points together, because pubchem-align3d passes every alignment point to `CalculateQrat`. pubchem-align3d compares the two ratios of the sorted principal second moments against `0.85**2`. If either shape in a pair trips that test, the search runs 16 start poses, otherwise 4. A shape whose middle second moment is not positive also counts as degenerate, because `CalculateQrat` leaves `qrat` at its 1000 sentinel there.

The GPU copy of atoms, features, offsets, `ConformerMeta` structs (including inertial `frame`, `self_overlap`, `self_color`, `feature_mask`, and `degenerate_axes`) lives in one C++ object that `ShapeSet` creates once. `overlay` never uploads the database again, matching FastROCS.

`overlay(query, database, *, opt_param=1.0, scores_only=False)` returns a `Scores` object with one row per database conformer, and `overlay_batch(queries, database, *, opt_param=1.0, scores_only=False)` returns `(Q, N)` arrays (`(Q, N, 4, 4)` for `transform`) in a single GPU dispatch. `Scores.combo` computes `shape_tanimoto + color_tanimoto`, `Scores.best_per_molecule(database, by=...)` reduces conformers to `MoleculeScores` via C++ `argmax_by_group`, and `apply_transform` moves RDKit conformers by any returned `4 x 4` matrix. Passing `scores_only=True` on `score`, `score_batch`, `overlay`, or `overlay_batch` omits allocating and computing transforms.

| Field | Type | Meaning |
| --- | --- | --- |
| `shape_tanimoto` | `float32[n]` | Shape Tanimoto at the best pose |
| `color_tanimoto` | `float32[n]` | Color Tanimoto at that pose, and 0 when the pair shares no feature type |
| `overlap` | `float32[n]` | `V_AB` at that pose |
| `transform` | `float32[n, 4, 4] \| None` | Maps the database conformer's input coordinates onto the query's input coordinates, or `None` when `scores_only=True` |

RDKit stays at the Python boundary in `_rdkit_io.py` and `apply_transform`. Canonicalization (`eigen_sym3` via Householder tridiagonalization and implicit Wilkinson QR matching Eigen3), `degenerate_axes`, `prepare_conformers`, `gather_rows`, and `argmax_by_group` run in GIL-free C++ inside `_core.mm`, while `self_overlap` and `self_color` compute on the Metal GPU when constructing `Shapes`. The C++ extension sees only NumPy arrays and never links RDKit.

## GPU mapping

One SIMD group of 32 lanes searches one `(query, database)` conformer pair over a 2D dispatch of `(N * 32, Q, 1)` threads. It climbs from each start pose in turn and keeps the best.

- Query atoms and offsets sit in `device` memory, indexed by `gid.y`. `score_pair` uses the same 2D dispatch.
- The lanes share the atom pairs of the conformer. The query splits into `G` strided chunks, so a conformer with `n` atoms makes `n * G` units, one for each database atom and chunk. Lane `l` takes units `l`, `l + 32`, and so on. A unit moves its database atom by the current pose and pairs it with each query atom in its chunk.
- `lanes_of` picks `G` for each conformer to make the fewest pair steps per lane, and counts the pose a unit applies as one more step. Against a 22-atom query, a conformer with 16 atoms takes `G = 2` and keeps all 32 lanes busy, one with 20 atoms takes `G = 3`, and one with 25 to 32 atoms takes `G = 1`, one atom per lane.
- Each lane sums the overlap and its 7-component gradient over its units. `simd_sum` reduces the sums, and every lane receives the same totals.
- Every lane applies the same optimizer step, so the kernel needs no threadgroup barriers.

Single-query kernels previously read query atoms from `constant` memory. Moving query atoms to `device` memory for 2D batching gave identical scores between `overlay_batch` and row-by-row `overlay` across all 44,970 NCI benchmark pairs (`0` differences), and matched the previously recorded `d8d418c` NCI aggregate parity against RDKit. Earlier measurements on a single query showed `constant` and `device` query reads ran at the same speed, while copying query atoms into threadgroup memory ran 2 to 4% slower.

Between the two cycles of the search, a SIMD group keeps the state of each of its up to 16 starts: pose, overlap, last gradient, and step sizes. Every lane holds the same state, so lane 0 writes it to threadgroup memory, packed into 64 bytes, and every lane reads it back for the second cycle. Each SIMD group has its own row, so a SIMD-group barrier orders the writes and the reads. A threadgroup holds two SIMD groups and 2 KB of that state.

Start pruning cuts the evaluations per overlay on the benchmark database from 212.6 to 207.2, 2.5% of them, all in the second cycle of starts that RDKit drops. Weighted by the cost of an evaluation, that predicts 1.045 times the speed for the 22-atom query and 1.028 times for the whole database. At four SIMD groups per threadgroup, with pruning switched off, the kernel with the stash ran the tiled run as fast as the kernel without it, and with pruning on it ran 1.045 times as fast, so the stash costs nothing measurable. Against the search before pruning, in threadgroups of the same size, the tiled run went 1.053 times as fast and the whole database 1.037 times, over 8 interleaved rounds. In the benchmark report, against `2026-11-26-m4pro-2`, the search before both changes rerun the same day, the tiled row runs 1.043 times as fast and the whole-database row 1.058 times. Each evaluation costs the same as before, so the gain comes from running fewer of them. That rerun ran the tiled row 2.8% slower than the report of 2026-11-25 did with the same code, so reports from different days compare poorly.

The threadgroup size matters more with the stash than without it. The search without the stash ran 1% faster on the tiled run, and 4% faster on the whole database, in threadgroups of two SIMD groups than in the default 32. The tiled run is one long dispatch, and the whole database runs short ones of 14,990 conformers each. With the stash at 96 bytes a start, against the search without pruning in the default threadgroups, the tiled run went 1.014 times as fast at 16 SIMD groups per threadgroup, 1.040 at 8, 1.051 at 4, 1.055 at 2, and 1.053 at 1. Packing the state into 64 bytes added 0.4 to 0.9%. Two other designs lost.

- Lane `s` kept the state of start `s` in its registers, and `simd_shuffle` handed it to every lane. The tiled run went 1.031 times as fast in the default threadgroups and 1.034 to 1.037 times at 8 SIMD groups.
- One loop over both cycles, with one call site for the climb instead of two, ran 1.022 times as fast where two call sites ran 1.031 times.

During the search, `color_sum`, `combined_score`, and `color_combined_score` score `opt_param`-weighted color contributions whenever `opt_param < 1.0` and the conformer pair shares at least one feature type (tested via `ConformerMeta::feature_mask`, a bitmask of feature types in `[1, 31]`). Each SIMD group loads 64-byte resident `ConformerMeta` records for its `(query, database)` pair at kernel entry and, once Cycle 1 finishes, `overlay` writes `clamped_tanimoto` shape scores, final color overlap and `color_tanimoto`, and the 48-byte canonical `Pose` governed by 16-byte `OverlayParams`, omitting `out_pose` writes when `scores_only=True`. `compose_transforms_double` then composes `M_q * M_p * M_d^{-1}` in GIL-free C++ `double` directly into the returned `(Q, N, 4, 4)` `float32` array, preserving precision even at `1e7` Å offsets without intermediate `float64` host buffers. `score` and `score_batch` run the fused `score_pair` kernel, which builds the relative pose with `relative_pose` and evaluates shape and color overlap and clamped Tanimoto scores directly in Metal in one dispatch without host-side `float64` post-processing. With 6.5 features per conformer on the benchmark database, color does not change throughput beyond the run-to-run spread, so the color kernels do not split the query.

Before the split, each lane held one database atom, so a conformer with 16 heavy atoms left half the lanes idle, and an idle lane cost as much as a busy one. The split raises the share of lane slots that do useful work on the benchmark database from 52% to 88%. Measured run by run against one atom per lane, the search runs 1.27 times as fast on the benchmark database. In the benchmark report, the tiled row runs 1.29 times as fast, and the whole-database row, which runs between RDKit runs and spreads more, runs 1.22 times as fast. Conformers with 10 to 16 heavy atoms run 1.46 times as fast against the 22-atom query. Those with 25 to 32 atoms keep `G = 1` and run 2% slower for the new loop. Three other layouts lost.

- Flattening the pairs, one unit per atom pair, filled 96% of lane slots but moved a database atom and added a cross product for every pair. It ran no faster than one atom per lane.
- Inner loops padded to the same length on every lane ran 9% slower than the split.
- Packing two conformers into one SIMD group, 16 lanes each, ran 10% slower than the split. The two searches run different numbers of evaluations, and the group waits for the longer one.

`score_pair`, which `score` and `score_batch` run, keeps one atom per lane. It runs one evaluation per conformer, and picking `G` there cost more than it saved. With the split, `score` ran at 0.62 times its speed. `self_overlap` runs once when a set is read and keeps one atom per lane too.

A scratch Metal prototype also tested IEEE `half` (`binary16`) pair arithmetic against RDKit on both the 576 test pairs and the 44,970 NCI benchmark pairs. Using `half` in the 7-pose nudged start picker alone matched the `float32` baseline on the test pairs (100.0% shape and 97.4% color within `1e-4`) and scored 99.60% shape and 98.17% color within `1e-4` on the NCI pairs. Using `half` in the `climb` pair loop broke the parity bars because `half` quantization (about `1e-3` relative) exceeds the `0.002` stopping threshold in the line search. When Cycle 0 ran in `half` and Cycle 1 ran in `float32`, shape within `1e-4` fell to 83.5% on the test pairs (84.4% on NCI) and color within `1e-4` fell to 58.9% (65.0% on NCI). Even rescoring kept starts in `float32` before Cycle 1 left shape within `1e-4` at 94.4% on the test pairs (88.7% on NCI) and color at 57.8% (60.4% on NCI). Running both cycles in `half` with a final `float32` overlap rescore gave 68.6% shape and 21.7% color within `1e-4` on the test pairs (71.7% and 41.1% on NCI), though 99.96% shape and 99.56% color on NCI stayed within `0.02`. Evaluating the full four-term `pubchem_exp` in `float32` before casting each pair overlap to `half` still failed the parity bars on the 576 test pairs (90.1% shape and 62.9% color within `1e-4` for `half` Cycle 0, and 65.6% shape and 20.7% color for both cycles), confirming `half` arithmetic in the pair loop rather than the `exp` approximation alone caused the misses. So `metal-rocs` keeps `float32` for the search, and the nudged-start change stays out until it can be timed on a quiet GPU.

After the split, an evaluation costs a fixed part plus a part for each pair step. On the M4 Pro, the benchmark fits 3.5 ns plus 0.41 ns per pair step, in wall time over the evaluations of all conformers. The search before start pruning fits the same line on the same day. The fixed part is the work outside the pair loops, such as the search step and the sums across lanes, and every lane runs it. It is 44% of an evaluation for conformers with 10 to 16 heavy atoms, so it limits small conformers. The pair loop, bound by arithmetic, limits large ones.

The Metal source is embedded in the extension and compiled at first use. Building a wheel needs no Metal toolchain.

## Verification

Each check uses a real oracle, never a value the code under test computed.

| Check | Oracle | Pass |
| --- | --- | --- |
| Color features | `PrepareConformer` with default options: `coord` rows past the heavy atoms, `atom_type_vector`, `sof` | Feature points within `1e-5`, equal types, `self_color` within `1e-4` relative. Each family's feature count equals RDKit's, so a dropped SMARTS fails. |
| Fixed-pose scores | RDKit `rdShapeAlign.ScoreMol` with default options | Shape and color Tanimoto within `1e-4` |
| GPU arithmetic | NumPy float64 overlap | Relative error under `1e-4` |
| Self overlay | A rotated, shifted copy of the query | Shape and color Tanimoto above `0.999` |
| Transform | `ScoreMol` on the database conformer moved by `transform` | Equals the reported shape and color Tanimoto within `1e-3` |
| Search quality | RDKit `rdShapeAlign.AlignShapes`, shape only | 98% of test pairs within `1e-4`, 99% no lower than RDKit minus `1e-3`. The benchmark reports the share within `0.02`. |
| Search quality with colors | `AlignShapes` with default options | Shape within `1e-4` on 98% of test pairs. Color within `1e-4` on 95% and within `3e-3` on 99%. The search reaches 100% for shape and 97.4% for color. Color misses come from float32 rounding at the end of the climb, as the Search section explains. The color bars leave room for a change in the order of the float32 sums, which flips a different handful of pairs. |
| Shapes that never overlap | A probe whose atoms sit beyond the 4.5 Å cutoff from the query at every start pose, so every overlap is 0 | Shape Tanimoto 0 and a finite transform, where pubchem-align3d drops every start |
| Query batching | Single-query `score` and `overlay`, plus `ScoreMol` and `AlignShapes`, across mixed 4-start and 16-start queries | `(Q, N)` output shape for `Q >= 1`, `score_batch` exact against `score`, `overlay_batch` within `1e-6` of `overlay` and clearing the RDKit search bars |
| Wheels | Clean `uv venv` installs with and without RDKit, plus sdist rebuild via `scripts/build-wheels.sh` | Built for `macosx_13_0_arm64` on Python 3.11 to 3.14, no bundled `.mm` or `.metal` sources, system-only `otool -L` links, full test suite passes (44 tests verified on CPython 3.13) |
| Virtual screening enrichment | `benchmarks/enrichment.py` on 5 DUD-E diverse targets (40,534 molecules, 405,285 conformers) against RDKit `AlignShapes` | Combo ROC-AUC within `0.00049`, EF1% identical on all 5 targets, molecule Spearman `0.999825` to `0.999995`, 0 bad scores |
| Diverse molecules | `PrepareConformer`, `ScoreMol`, and `AlignShapes` across 31 edge-case molecules (`1` to `68` heavy atoms, `0` to `36` features, 3 to 7 rings, zwitterions, cages, `B/Si/Ge/As/Sn/Te/Ar`, `4.49 Å` vs `4.51 Å` cutoff) | `PrepareConformer` and `ScoreMol` parity within `1e-4`, scores in `[0, 1]`, and 99.7% of 915 search pairs within `1e-4` for both shape and color |
| C++ prep, persistence, and ergonomics | `PrepareConformer`, `ShapeSet.from_rdkit`, `Chem.SDMolSupplier`, and `apply_transform` + `ScoreMol` | `eigen_sym3` and `prepare_conformers` match RDKit within `1e-4`, `save`/`load` round-trips identically without RDKit, `.sdf`/`.sdf.gz` and parallel loading match serial `from_rdkit`, slicing/`concat`/`best_per_molecule` preserve conformer order and indices |
| Joint `opt_param` search | `rdShapeAlign.AlignShapes` with `opt_param` `0.5` and `0.0` on standard and diverse test molecules | `opt_param = 0.5` and `0.0` pass shape and color parity bars (`1e-4` / `3e-3`), disjoint features fall back to `opt_param = 1.0`, invalid values raise `ValueError` |
| Metal post-processing and `scores_only` | Non-`scores_only` Metal results, `float64` composition, and `rdShapeAlign.ScoreMol` | `scores_only=True` omits `transform` while matching scores bit-for-bit, `(500, -400, 300)` Å conformers match `ScoreMol` within `1e-3`, `1e7` Å rotated copy keeps heavy-atom RMSD below `0.75` Å (within `0.15` Å of `float64`-composed `float32`), `50 x 2000` batch matches single-query `overlay`, `_search` telemetry stays finite |

## Roadmap

Items 1 to 7 are complete on `main` (`PR #1` to `PR #9`, `PR #13` to `PR #15`). Items 8 and 9 remain and are gated on quiet-GPU M4 Pro benchmarking.

### Completed

1. **Setup slice** (`PR #1`): shape-only Metal overlay, RDKit parity tests, and the initial benchmark harness against RDKit.
2. **Color features and TanimotoCombo** (`PR #2`): five pharmacophore feature families matching RDKit `PubChemShape.cpp` defaults and color Tanimoto scoring at the best shape pose (`opt_param = 1.0`; joint `opt_param` search completed in item 7).
3. **Throughput, first pass** (`PR #3`, `PR #4`, `PR #5`):
   - Split-query lane occupancy (`PR #3`): raised useful lane slots from 52% to 88% (`1.27x` faster on the benchmark database).
   - Two-cycle start pruning with 2-SIMD-group threadgroups (`PR #4`): cut evaluations per overlay from 213 to 207 (`1.08x` faster, matching RDKit's start schedule).
   - 2D query batching (`PR #5`): added `overlay_batch` and `score_batch` in a single 2D Metal dispatch.
   - Initial `half` precision prototypes ran on the 576 test pairs and 44,970 NCI pairs and established the accuracy constraints for item 9.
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

### Remaining

8. **Float32 kernel and GPU optimization** (quiet M4 Pro benchmarking):
   - [ ] Establish an idle-GPU baseline for `overlay_batch`, fused Metal post-processing, `scores_only=True`, and `opt_param < 1.0` against the single-query baseline (`benchmarks/results/2026-11-26-m4pro.md`).
   - [ ] Simplify inner-loop pair arithmetic: compute `inv_s = 1 / (a.w + b.w)` and `rsqrt(s)` once, reuse `gamma = a.w * b.w * inv_s` in `overlap_gradient`, and benchmark early `d2 >= kCutoff2` skipping and inner-loop unrolling.
   - [ ] Replace `pose_of`, `after`, and `rigid_of` inside `climb` with direct quaternion composition to cut the 3.5 ns fixed overhead per evaluation (44% of small-conformer time).
   - [ ] Benchmark sorting conformers by `(degenerate_axes, n_atoms)` to improve SIMD-group load balance across threadgroups.
   - [ ] Time the `half` 7-pose nudged start picker on a quiet GPU (already parity-verified in prototypes).
9. **Precision modes (`full`, mixed precision, and fast `half2`)**:
   - [ ] **Mixed precision (primary):** speed up search with minimal accuracy loss, for example by decoupling Cycle 0 early stopping from `binary16` noise while polishing Cycle 1 in `float32`, while keeping a strict full-precision `float32` mode available if any tradeoff remains.
   - [ ] **Fast `half2` mode (secondary):** evaluate an opt-in low-precision mode using packed `half2` arithmetic, gated on quiet-GPU speedup and DUD-E enrichment parity rather than strict `1e-4` per-pair parity.

### Deferred

- **Hosted CI:** deferred because running the test and benchmark suites requires a Metal GPU runner; verification runs locally via `uv run pytest` and `scripts/build-wheels.sh`.
- **Per-family `kSimdGroups` tuning (`Apple7`/`Apple8` vs. `Apple9`):** current kernels use baseline `Apple7` Metal with no M4-only features; parameterizing `kSimdGroups` via a Metal function constant waits until M1 to M3 profiling data is available.

### Scope boundaries

- **No conformer generation.** Porting RDKit `ETKDGv3` and force-field minimization is an order of magnitude larger than `metal-rocs` and would turn a focused FastROCS engine into a general cheminformatics library. Conformer generation stays offline (RDKit, OMEGA, or external tools) and feeds `metal-rocs` via `ShapeSet.save` and `ShapeSet.load`.
- **RDKit stays at the Python boundary.** The C++ extension (`_core.mm`) never links `libRDKit*.dylib`, keeping wheels portable across RDKit versions and Python environments.
- **No M5/M6 tensor-core rewrite for Gaussian overlay.** Metal 4 Neural Accelerators target dense matrix multiplication tiles, which fit `K = 3` nonlinear `exp(-gamma * d^2)` pair loops with a 4.5 Å cutoff and sequential line searches poorly. Future Apple Silicon gains come from regular SIMD ALU throughput, occupancy, and `half2` packing.

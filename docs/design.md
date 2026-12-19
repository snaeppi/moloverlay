# metal-rocs design

metal-rocs is an open source shape overlay engine for the Apple Silicon GPU, in the style of OpenEye FastROCS, with Python bindings. Its speed and accuracy are benchmarked against RDKit.

This page explains the scoring model, the search, the data shape, and how the work maps onto the GPU. It records the decisions behind them so you can change one without breaking the others.

## Scoring model

The default scoring model matches RDKit `rdShapeAlign`, which wraps the public-domain NCBI shape alignment engine. [pubchem-align3d](https://github.com/ncbi/pubchem-align3d)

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

RDKit's `AlignShapes` keeps the shape gradient inside its line-search climb and uses `opt_param` across `[0.0, 1.0]` to rank poses by `opt_param * shape_tanimoto + (1 - opt_param) * color_tanimoto`. metal-rocs applies that same ranking across the 7-pose nudged start picker, Cycle 0 pruning, and Cycle 1 winner selection, skipping color evaluations during search when `opt_param == 1.0` or when a pair shares no feature type. Passing `color_gradient=True` with `opt_param < 1.0` opts into adding the analytic color Gaussian gradient inside the line-search climb (`opt_param * shape_overlap + (1 - opt_param) * color_scale * color_overlap`, where `color_scale` normalizes color and shape self-overlap scales) and recomputes unblended `overlap` and `shape_tanimoto` at the winning pose.

`gaussian="exact"` evaluates `exp(x)` for shape and color over the full distance range. Both sets use the same mode so their cached self-overlaps match the cross overlap. An optional color force field assigns each feature type a radius and supplies a symmetric interaction matrix. The color pair term multiplies the Gaussian integral by the type interaction and both feature weights. Per-feature radii override the type radius. Atom weights scale the shape pair terms in the same way.

`ShapeQuery.from_consensus` represents the weighted mean of pre-aligned ligand densities. It keeps every component Gaussian and scales its weight by the ligand's fraction of the total. Receptor exclusions are separate Gaussians with positive weight magnitudes. When `clash_weight` is positive, the gradient climb uses `shape_overlap - clash_weight * clash_overlap`. Joint shape and color pose ranking also subtracts `clash_weight * clash_overlap / (query_self_overlap + fit_self_overlap)`. Returned similarities use the unpenalized shape and color overlaps at the chosen pose.

`electrostatic_score` integrates the product of two potentials that approximate each point charge's Coulomb potential with three Gaussians. The Metal `esp_score` kernel applies optional per-fit `4 x 4` transforms directly on the GPU, skips transforming fit coordinates when computing the fit self-overlap for rigid transforms, sums the six unique Gaussian products for each atom pair, and returns the signed Tanimoto from the two self-overlaps and the cross overlap. For near-neutral fields it subtracts the distance-independent part of the pair integral before summation to reduce cancellation. [ESP-Sim Gaussian integrals](https://github.com/hesther/espsim/blob/master/espsim/electrostatics.py)

## Search

The search follows pubchem-align3d. Each conformer moves into its inertial frame. The optimizer tries the same quaternion start poses and climbs the overlap gradient over a quaternion and a translation with the same step rules.

The climb runs in two cycles, as in pubchem-align3d. The first cycle runs up to 10 iterations from every start pose. The second runs up to 30 more from where the first stopped, keeping only starts whose combined `opt_param` score after the first cycle exceeds 0.7 times the best score reached across all starts. A start carries its pose, overlap, last gradient, and step sizes from one cycle into the next. The best pose comes from the second cycle. So metal-rocs runs the starts and iterations that RDKit runs, and a speed gap comes from the hardware and the parallel work, not from a cheaper search.

`max_preiters` and `max_postiters` set those limits. `starts="current"` converts the input pose to the query's inertial frame for the climb. `initial_poses` does the same conversion for caller-supplied fit-to-query transforms. Explicit starts use groups of up to 16 for pruning. Fragment modes run the standard rotation schedule at the inertial origin and at each selected query anchor, with pruning within each anchor. The search chooses the best result across the groups or anchors.

metal-rocs makes one change. When a step fails, pubchem-align3d restores only `7 * sizeof(float)` bytes of the previous pose, which is stored as doubles. Its pose can then disagree with its score. metal-rocs restores the whole pose. RDKit 2026.09.2 behaves as if it restores the whole pose too. A float64 replay of the search that restores the whole pose matches RDKit's color on all 576 test pairs, and one that restores 28 bytes disagrees on 0.7% of them.

When no start pose overlaps the query at all, every start scores 0 after the first cycle (`prelim <= 0.0f`). pubchem-align3d then drops every start and returns a score of 0 with a pose it never computed. The same happens when `opt_param == 0.0` and no Cycle 0 start achieves positive color overlap. metal-rocs runs every start through the second cycle instead (`prelim > 0.0f` gates Cycle 1 pruning), keeps the first winner on positive-score ties to match RDKit `AlignShapes`, and breaks all-zero ties by shape overlap so it always returns finite scores with a valid pose it computed.

On the M4 Pro NCI benchmark set (`2026-12-19-m4pro.md`), 44,969 of the 44,970 pairs (99.998%, with one outlier at -0.0233) land within 0.02 of RDKit's shape Tanimoto and 99.99% within 0.02 of its color Tanimoto. Within 1e-4, 99.70% of pairs match for shape and 98.52% for color, with mean absolute differences of 3.67e-6 for shape and 1.90e-5 for color.

Color is more sensitive than shape to where the climb stops. The climb's last steps accept or stop on overlap changes of about 1e-4, out of an overlap near 400. The GPU computes in float32, and its rounding sometimes decides one of those steps the other way from RDKit's double arithmetic. The end pose then moves by about 0.01 Å. The shape Tanimoto barely changes, because it is flat at its optimum, but the color Tanimoto changes linearly with the pose. On the 576 test pairs, a float64 replay of the metal-rocs search matches RDKit on every pair, with color within 2e-6. Without start pruning, as metal-rocs ran before, the replay matches 99.7% of pairs. With its pose and overlap rounded to float32, as on the GPU, the replay matches 98.1%, and the GPU matches 97.4%, up from 97.0% before start pruning. The GPU's share moves by a few pairs with the order of the float32 sums. A compensated sum for the overlap cut its rounding error by 40% but did not reduce the misses, and it cost 11% of throughput, so the kernels keep plain float32 sums.

## Data shape

A `ShapeSet` holds many conformers packed into flat arrays. A `ShapeQuery` wraps one prepared query conformer with optional pocket exclusions. `overlay_batch` and `score_batch` also accept multiple query conformers in a `ShapeSet`.

| Field | Type | Meaning |
| --- | --- | --- |
| `atoms` | `float32[N, 4]` | `x, y, z, alpha` of each heavy atom, in its conformer's inertial frame |
| `offsets` | `uint32[n + 1]` | Conformer `k` owns `atoms[offsets[k]:offsets[k + 1]]` |
| `self_overlap` | `float32[n]` | `V_AA` of each conformer |
| `features` | `float32[F, 4]` | `x, y, z, type` of each color feature, in its conformer's inertial frame. Types are in `[1, 31]`. |
| `feature_offsets` | `uint32[n + 1]` | Conformer `k` owns `features[feature_offsets[k]:feature_offsets[k + 1]]` |
| `self_color` | `float32[n]` | Color self overlap `C_AA` of each conformer |
| `frame` | `float32[n, 4, 4]` | Maps inertial-frame coordinates back to the input coordinates |
| `mol_index` | `int32[n]` | Index of the input molecule |
| `conf_id` | `int32[n]` | RDKit conformer id |
| `degenerate_axes` | `bool[n]` | True when the shape is near spherical or near cylindrical, by pubchem-align3d's `CalculateQrat` test |
| `molecule_names` | `Mapping[int, str]` | Optional names or identifiers keyed by `mol_index` |
| `force_field` | `ColorForceField \| None` | Optional color type definitions, radii, and interaction matrix |
| `atom_weights` | `float32[N] \| None` | Optional weights for the shape Gaussians |
| `feature_weights` | `float32[F] \| None` | Optional weights for the color Gaussians |
| `feature_radii` | `float32[F] \| None` | Optional per-feature color radii |
| `gaussian` | `"pubchem" \| "exact"` | Gaussian evaluation mode used for self-overlap and scoring |

`ShapeSet.from_rdkit` and `ShapeSet.from_sdf` read nonempty RDKit `_Name` values into `molecule_names` (when `group_by` is set and `_Name` is empty, `molecule_names` falls back to the first nonempty line of the `group_by` property). With `group_by="_Name"` or an SD property name, group membership matches the full `group_by` property value: `from_sdf` and single-archive `prepare` coalesce all matching records under a shared `mol_index` with sequential `conf_id`s and record each conformer's original flat SDF index in `_record_index`, while streaming `iter_sdf` and `prepare --shard-size` coalesce consecutive matching records within the same batch or shard and reject nonconsecutive repeated keys (raising `ValueError` in Python and exiting with status `2` in the CLI). `ShapeSet.from_arrays` accepts a mapping of names or identifiers alongside the coordinates and features. Subsets retain names for their selected molecules. `ShapeSet.concat` shifts the name keys with the molecule indices when reindexing, rejects conflicting names when keeping the original indices, preserves `_record_index` across matching SDF `source_id`s, and writes `-1` when mixing separate grouped sources.

`ShapeSet` exposes read-only arrays and supports integer, slice, boolean-mask, and sequence indexing. With `color=False`, `features` is empty, `feature_offsets` is all zeros, and `self_color` is zeros. A conformer with no features behaves the same way, so a pair scores color when both conformers have features of a shared type, and 0 otherwise.

`degenerate_axes` picks the number of start poses. It runs over the atoms and the feature points together, because pubchem-align3d passes every alignment point to `CalculateQrat`. pubchem-align3d compares the two ratios of the sorted principal second moments against `0.85**2`. If either shape in a pair trips that test, the search runs 16 start poses, otherwise 4. A shape whose middle second moment is not positive also counts as degenerate, because `CalculateQrat` leaves `qrat` at its 1000 sentinel there.

The GPU copy of atoms, features, offsets, `ConformerMeta` structs (including inertial `frame`, `self_overlap`, `self_color`, `feature_mask`, and `degenerate_axes`) lives in one C++ object that `ShapeSet` creates once. `overlay` never uploads the database again, matching FastROCS.

`overlay(query, database, *, opt_param=1.0, max_preiters=10, max_postiters=30, starts="inertial", initial_poses=None, clash_weight=0.0, color_gradient=False, scores_only=False)` returns a `Scores` object with one row per database conformer, and `overlay_batch(queries, database, *, opt_param=1.0, max_preiters=10, max_postiters=30, starts="inertial", initial_poses=None, clash_weight=0.0, color_gradient=False, scores_only=False)` returns `(Q, N)` arrays (`(Q, N, 4, 4)` for `transform`) in a single GPU dispatch. Both functions and `score`, `score_batch`, and `overlay_shards` accept either a `ShapeSet` or a `ShapeQuery` on the query side. `Scores.combo` computes `shape_tanimoto + color_tanimoto`, `Scores.best_per_molecule(database, by=...)` reduces conformers to `MoleculeScores` via C++ `argmax_by_group`, and `apply_transform` moves RDKit conformers by any returned `4 x 4` matrix. Passing `scores_only=True` on `score`, `score_batch`, `overlay`, `overlay_batch`, or `overlay_shards` omits allocating and computing transforms.

Each score array views a shared Metal output buffer after the dispatch completes. A NumPy owner retains the buffer for as long as the array is in use.

| Field | Type | Meaning |
| --- | --- | --- |
| `shape_tanimoto` | `float32[n]` | Shape Tanimoto at the best pose |
| `color_tanimoto` | `float32[n]` | Color Tanimoto at that pose, and 0 when no feature types interact |
| `overlap` | `float32[n]` | `V_AB` at that pose |
| `color_overlap` | `float32[n]` | Raw color overlap `C_AB` at that pose |
| `clash_overlap` | `float32[n] \| None` | Raw overlap with the query's receptor exclusions, when present |
| `transform` | `float32[n, 4, 4] \| None` | Maps the database conformer's input coordinates onto the query's input coordinates, or `None` when `scores_only=True` |

`ref_tversky` divides shape overlap by `0.95 * reference_self + 0.05 * fit_self`. `fit_tversky` swaps the weights. The reference is the query, and the fit is the database conformer. `ref_color_tversky` and `fit_color_tversky` use color overlaps in the same formulas. `ref_tversky_combo` and `fit_tversky_combo` add their respective shape and color scores. [ROCS similarity measures](https://docs.eyesopen.com/applications/rocs/theory/measure_similarity.html#tversky)

`scaled_color` divides color overlap by the query's self-color. A zero denominator gives a score of zero for all color ratios. Tversky and ScaledColor can exceed 1. `weighted_combo(w_shape, w_color)` weights the shape and color Tanimoto scores, and `best_per_molecule` accepts those weights when `by="combo"`. It also accepts the Tversky and ScaledColor property names as ranking metrics.

`write_aligned_sdf(path, molecules, database, scores)` writes transformed copies of the source conformers. It uses `_record_index` (or `mol_index` and `conf_id` when ungrouped) to look up molecules in `molecules`, rejects mixed `-1` grouped sources, checks heavy-atom counts against the database, and exports `mol_index`, `conf_id`, Tanimoto, overlap, `clash_overlap` (when present), Tversky, and ScaledColor values as SD properties.

RDKit stays at the Python boundary for molecule input, receptor pocket extraction (`ShapeQuery.with_receptor`), partial-charge electrostatic rescoring (`electrostatic_score_rdkit`), transforms, and SDF export. Canonicalization (`eigen_sym3` via Householder tridiagonalization and implicit Wilkinson QR matching Eigen3), `degenerate_axes`, `prepare_conformers`, `gather_rows`, and `argmax_by_group` run in GIL-free C++ inside `_core.mm`, while `self_overlap` and `self_color` compute on the Metal GPU when constructing `Shapes`. The C++ extension sees only NumPy arrays and never links RDKit.

## ShapeSet file format

`ShapeSet.save` replaces the destination atomically. A `.npz` suffix selects the legacy ZIP archive. `ShapeSet.load` detects the format by file signature. Both formats save and load without RDKit. `ShapeSet.load(path, mmap=True)` maps the binary format into read-only NumPy arrays. Metal binds the mapped atom, feature, and offset sections as shared buffers when the device accepts the mappings. Other inputs use copied buffers. Conformer metadata is validated and packed into a separate Metal buffer. Use atomic replacement when updating a mapped database.

Version 1 of the binary format uses little-endian fields and C-order array payloads. The first 16 KiB page starts with the 8-byte ASCII magic `MROCSBIN`, a `uint32` version, and a `uint32` section count. Each directory entry holds a `uint32` section ID, a zero `uint32` reserved field, a `uint64` file offset, and a `uint64` payload size in bytes. Entries are in offset order. The file size and all payload offsets are multiples of 16 KiB. A zero-length payload can share its offset with the next payload.

Required section IDs 1 through 10 follow the array order in the ShapeSet table. Each array's row count follows from the payload size and the dtype and row dimensions in that table. Each boolean occupies one byte.

Readers skip unknown section IDs with the high bit set. ID `0x80000001` holds molecule names as UTF-8 JSON `[mol_index, name]` pairs. When `metalrocs prepare` reads a regular seekable uncompressed SDF or CXSMILES input into a binary `.mrocs` file, it also writes skippable sections `0x80000010` (`uint64[n, 3]` `(start, end, blake2b64)` per conformer in the source file) and `0x80000011` (UTF-8 JSON `{"size", "head", "mid", "tail"}` source fingerprint) so aligned-SDF export can fetch selected hit records in sorted `O(K log K)` file order (`1` seek per hit for spans up to 64 KiB, or `2` seeks when an oversized span is stream-verified before reading) whenever the archive carries matching spans and source fingerprint; span-less `.mrocs` archives, legacy `.npz` archives, stale spans, compressed streams, and FIFOs fall back to scanning the source file. SDF inputs also store a `uint8[16]` source SDF identity digest (skippable section `0x80000013` in `.mrocs` archives and the `source_id` key in `.npz` archives) so same-source slices and shards can be concatenated safely.

Optional required sections use IDs 11, 12, and 14 through 18. A reader must understand every required section that is present. Section 13 is reserved for atom radii. The packed atom alphas already encode those radii.

| ID | Payload |
| --- | --- |
| 11 | Force field as UTF-8 JSON with four fields in order: type names, SMARTS lists, radii, and the interaction matrix |
| 12 | `float32[N]` atom weights |
| 14 | `float32[F]` feature weights |
| 15 | `float32[F]` per-feature radii |
| 16 | One byte with value `1` for the exact Gaussian mode |
| 17 | `float64[E, 5]` input-frame exclusion rows with `x, y, z, radius, weight`. A `ShapeQuery` writes this section even when `E` is zero. |
| 18 | `int64[n]` original source SDF record indices written by grouped inputs (`group_by`), or `-1` when mixed across separate grouped sources. |

Extended `.npz` archives use format version 2, and grouped `.npz` archives with `record_index` use format version 3. The reader accepts versions 1 through 3. A `.sq` file from `ShapeQuery.save` uses the aligned binary format and loads with `ShapeQuery.load`.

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

Each SIMD group loads the two 64-byte `ConformerMeta` records. A mask of present query types and a mask of interacting fit types tell the kernel when it can skip color overlap. It ranks starts by shape and color when `opt_param < 1.0` and the masks intersect. The fit mask uses bit zero for the degenerate-axis flag because color types start at one.

`overlay` writes final overlaps and similarities and, when requested, a 48-byte rigid pose. For inertial and fragment starts, `compose_transforms_double` composes `M_q * M_p * M_d^{-1}` in GIL-free C++ into the returned `float32` array. For local and explicit starts, the kernel returns the refinement relative to the selected start. The host composes that change with the input start, so zero refinement preserves its matrix exactly. `score_pair` evaluates fixed poses and similarities directly in Metal.

`overlay_shards` loads each archive with `ShapeSet.load` and submits the same overlay kernel as `overlay_batch`. The host loads the next shard while the current Metal command runs. It commits the next command before waiting for the current result. Each pending command owns its output buffers and the frame metadata needed to compose transforms. The iterator yields the loaded shard with its scores and retains at most one shard ahead of the result.

`screen` uses the same pipeline with bounded query and fit blocks (defaulting to a 262,144-pair target, up to Metal `maxBufferLength`), sharing the double-buffered GPU submission helper (`_finish_overlays`) with `overlay_shards` and `all_vs_all`. `screen` selects top-`K` hits with `np.argpartition`, computes exact reciprocal rank fusion in streamed binary score and metadata scratch files (sorting in memory up to 1,000,000 entities and using bounded external multi-way merge sorts beyond that), and dispatches again only for the selected poses when transforms are requested. `metalrocs serve` uses `ThreadingHTTPServer` with a GPU lock and a metadata lock so `GET /health` responds without waiting for active screens, keeps single-archive libraries resident in memory, validates and streams multi-shard libraries with live metadata refresh and HTTP 503 retry/rejection on shard changes, and shares a single-flight cached `_SourceReader` for aligned-SDF responses. [Screening guide](screening.md)

Before the split, each lane held one database atom, so a conformer with 16 heavy atoms left half the lanes idle, and an idle lane cost as much as a busy one. The split raises the share of lane slots that do useful work on the benchmark database from 52% to 88%. Measured run by run against one atom per lane, the search runs 1.27 times as fast on the benchmark database. In the benchmark report, the tiled row runs 1.29 times as fast, and the whole-database row, which runs between RDKit runs and spreads more, runs 1.22 times as fast. Conformers with 10 to 16 heavy atoms run 1.46 times as fast against the 22-atom query. Those with 25 to 32 atoms keep `G = 1` and run 2% slower for the new loop. Three other layouts lost.

- Flattening the pairs, one unit per atom pair, filled 96% of lane slots but moved a database atom and added a cross product for every pair. It ran no faster than one atom per lane.
- Inner loops padded to the same length on every lane ran 9% slower than the split.
- Packing two conformers into one SIMD group, 16 lanes each, ran 10% slower than the split. The two searches run different numbers of evaluations, and the group waits for the longer one.

`score_pair`, `overlay`, `overlay_partial`, and `overlay_reduce` compile specialized Metal pipelines via `MTLFunctionConstantValues`. `score_pair` consumes four booleans (exact Gaussian mode, atom weights, receptor exclusions, and custom color force fields/weights/radii), while `overlay`, `overlay_partial`, and `overlay_reduce` consume all eight (adding active clash penalty, `color_gradient && opt_param < 1.0`, custom/fragment starts, and joint color ranking `opt_param < 1.0`). This lets the Metal compiler dead-code-eliminate Track B, custom-start, and joint-color search branches on the default PubChem inertial path while caching specialized pipelines under a mutex. When receptor exclusions are present, `overlap_gradient` and `clash_sum` stride exclusion Gaussians across `lanes.groups` so every lane group contributes to exclusion work instead of concentrating it on group zero.

Large multi-batch start schedules (`starts="atoms"|"features"|"rings"` or large `initial_poses` stacks) split start batches across the Z dimension of `overlay_partial` and fold partial winners with `overlay_reduce` inside the same compute encoder after a memory barrier. To stay within macOS GPU watchdog time limits and bound temporary GPU memory, `_submit_overlay_range` chunks large multi-batch dispatches over query/fit tiles and start-batch slices using a 32 MiB bounded scratch buffer, an `MTLEvent` ordering chain, and an 8-command in-flight window.

`score_pair`, which `score` and `score_batch` run, keeps one atom per lane. It runs one evaluation per conformer, and picking `G` there cost more than it saved. With the split, `score` ran at 0.62 times its speed. `self_overlap` runs once when a set is read and keeps one atom per lane too.

A scratch Metal prototype also tested IEEE `half` (`binary16`) pair arithmetic against RDKit on both the 576 test pairs and the 44,970 NCI benchmark pairs. Using `half` in the 7-pose nudged start picker alone matched the `float32` baseline on the test pairs (100.0% shape and 97.4% color within `1e-4`) and scored 99.60% shape and 98.17% color within `1e-4` on the NCI pairs. Using `half` in the `climb` pair loop broke the parity bars because `half` quantization (about `1e-3` relative) exceeds the `0.002` stopping threshold in the line search. When Cycle 0 ran in `half` and Cycle 1 ran in `float32`, shape within `1e-4` fell to 83.5% on the test pairs (84.4% on NCI) and color within `1e-4` fell to 58.9% (65.0% on NCI). Even rescoring kept starts in `float32` before Cycle 1 left shape within `1e-4` at 94.4% on the test pairs (88.7% on NCI) and color at 57.8% (60.4% on NCI). Running both cycles in `half` with a final `float32` overlap rescore gave 68.6% shape and 21.7% color within `1e-4` on the test pairs (71.7% and 41.1% on NCI), though 99.96% shape and 99.56% color on NCI stayed within `0.02`. Evaluating the full four-term `pubchem_exp` in `float32` before casting each pair overlap to `half` still failed the parity bars on the 576 test pairs (90.1% shape and 62.9% color within `1e-4` for `half` Cycle 0, and 65.6% shape and 20.7% color for both cycles), confirming `half` arithmetic in the pair loop rather than the `exp` approximation alone caused the misses. The follow-up timed the nudged start picker on a quiet GPU and measured packed-half search against DUD-E. The released search uses `float32`. [Track D follow-up measurements](../benchmarks/results/2026-11-29-track-d-roadmap.md)

After the split, an evaluation costs a fixed part plus a part for each pair step. On the M4 Pro (`2026-12-19-m4pro.md`), the benchmark fits 2.69 ns plus 0.381 ns per pair step, in wall time over the evaluations of all conformers. The fixed part is the work outside the pair loops, such as the search step and the sums across lanes, and every lane runs it. It is 39% of an evaluation for conformers with 10 to 16 heavy atoms, so it limits small conformers. The pair loop, bound by arithmetic, limits large ones.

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
| Sharded overlay | `overlay_batch` over the same conformers as one resident library | Shard order, molecule and conformer indices, all scores, and transforms agree exactly. A missing subsequent shard raises after the preceding successful result. |
| Wheels | Clean `uv venv` installs with and without RDKit, plus sdist rebuild via `scripts/build-wheels.sh` | Built for `macosx_13_0_arm64` on Python 3.11 to 3.14, no bundled `.mm` or `.metal` sources, system-only `otool -L` links, test suite passes (`151 passed, 2 skipped` verified on CPython 3.13 with `[rdkit]`; `153 passed` with `[rdkit,parquet]`) |
| Virtual screening enrichment | `benchmarks/enrichment.py` on 8 DUD-E diverse targets (`112,772` molecules, `1,127,568` conformers) against RDKit `AlignShapes` | Combo ROC-AUC within `0.00055`, EF1% identical on all 8 targets, molecule Spearman `0.999874` to `0.999998`, 0 bad scores (`2026-12-19-dude-enrichment.md`) |
| Diverse molecules | `PrepareConformer`, `ScoreMol`, and `AlignShapes` across 31 edge-case molecules (`1` to `68` heavy atoms, `0` to `36` features, 3 to 7 rings, zwitterions, cages, `B/Si/Ge/As/Sn/Te/Ar`, `4.49 Å` vs `4.51 Å` cutoff) | `PrepareConformer` and `ScoreMol` parity within `1e-4`, scores in `[0, 1]`, and 99.7% of 915 search pairs within `1e-4` for both shape and color |
| C++ prep, persistence, and ergonomics | `PrepareConformer`, `ShapeSet.from_rdkit`, `Chem.SDMolSupplier`, and `apply_transform` + `ScoreMol` | `eigen_sym3` and `prepare_conformers` match RDKit within `1e-4`, `save`/`load` round-trips identically without RDKit, `.sdf`/`.sdf.gz` and parallel loading match serial `from_rdkit`, slicing/`concat`/`best_per_molecule` preserve conformer order and indices |
| Joint `opt_param` search | `rdShapeAlign.AlignShapes` with `opt_param` `0.5` and `0.0` on standard and diverse test molecules | `opt_param = 0.5` and `0.0` pass shape and color parity bars (`1e-4` / `3e-3`), disjoint features fall back to `opt_param = 1.0`, invalid values raise `ValueError` |
| Metal post-processing and `scores_only` | Non-`scores_only` Metal results, `float64` composition, and `rdShapeAlign.ScoreMol` | `scores_only=True` omits `transform` while matching scores bit-for-bit, `(500, -400, 300)` Å conformers match `ScoreMol` within `1e-3`, `1e7` Å rotated copy keeps heavy-atom RMSD below `0.75` Å (within `0.15` Å of `float64`-composed `float32`), `50 x 2000` batch matches single-query `overlay`, `_search` telemetry stays finite |
| Format, metrics, and Stage 1 helpers | Archive sections `1`–`12`, `14`–`18`, `0x80000001`, `0x80000010`, `0x80000011`, and `0x80000013`, `maxBufferLength`, Tversky/`ScaledColor`, `ColorForceField` JSON, `ShapeQuery`/`with_receptor`, `electrostatic_score_rdkit` | Exact round-trips of `ShapeSet`/`ShapeQuery` arrays, metadata, force fields, and `source_id` across `.mrocs`/`.npz`/`.sq` (CLI-prepared `0x80000010`/`0x80000011` source spans and fingerprints are written by `metalrocs prepare` and omitted by `ShapeSet.save`), rejection of oversized Metal buffers, `ShapeQuery` boundary tolerance matches exact coordinates in memory and reloaded archives, ESP-Sim and partial-charge parity holds against Python float64 oracles |
| Screening, grouping, CLI, and `serve` | Exact spooled/external RRF, `all_vs_all`, `knn`, `group_by`, indexed/gzip/FIFO `--source` export, multi-shard `metalrocs serve` | Spooled and external RRF match SQLite/brute-force ties identically, nonconsecutive streaming `group_by` raises explicitly, concurrent `serve` `/health` stays non-blocking while a screen holds the GPU lock and mid-screen shard swaps retry or return `503` (`tests/test_cli.py`, including `test_http_server_multishard_track_b_and_nonblocking_health`), and serial multi-shard serving, live `/health` shard refresh / `503` recovery, and aligned-SDF exports are verified live on Apple M4 Pro via `verify-metalrocs` |
| Stage 2 kernels, external parity, and ablations | Float64/NumPy oracles, `CDPKit 1.3.0` (`CDPL.Shape`), `espsim 0.0.1`, 8 DUD-E diverse targets (`112,760` molecules), and 6 multi-template LIT-PCBA targets (`116,001` molecules) | Function-constant specialization, lane-split exclusions, chunked multi-batch starts, GPU ESP transforms, and `color_gradient=True` match oracles; `gaussian="exact"` matches `CDPL.Shape` first-order overlap within `2.30e-07` (`600` pairs, Spearman `1.000000`); `electrostatic_score_rdkit` matches `espsim` within `3.92e-06` (Gasteiger) and `3.64e-06` (MMFF94, `200` aligned pairs, Spearman `1.000000`); Mills-Dean improves mean ROC-AUC on both DUD-E (`+0.0213` at `opt_param=1.0`, `+0.0232` at `opt_param=0.5`) and LIT-PCBA (`+0.0192` at `opt_param=1.0`, `+0.0142` at `opt_param=0.5`) |
| Stage 3 idle-GPU audit and resident HTTP scaling | Interleaved 7-round `benchmarks/track_d.py` A/B against `f707217`/`fdd89e4`/`872447f`, `benchmarks/serve.py` across 100k–5M conformers, `benchmarks/run.py`, and `benchmarks/enrichment.py` on clean `7ae5299` | Eight-constant specialization beats pre-Track B `f707217` on all five default workloads (`-1.43%` batch, `-1.19%` scores-only, `-0.21%` joint) while matching `872447f` bit for bit across all seven benchmark modes; exclusion lane splitting runs `1.59x` faster and GPU ESP transforms `3.44x` faster; `metalrocs serve` maps 5M conformers in 465 ms and screens at 576k confs/s warm with 0 errors |

## Roadmap

Completed milestones, staged work split by idle-GPU requirements, active development tracks, deferred items, and scope boundaries live in [roadmap.md](roadmap.md).

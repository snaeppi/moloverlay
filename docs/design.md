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

RDKit's search maximizes `opt_param * shape + (1 - opt_param) * color`. metal-rocs supports only `opt_param = 1.0`, RDKit's default. The search then climbs the shape overlap alone, and the color Tanimoto is scored once, at the best shape pose.

## Search

The search follows pubchem-align3d. Each conformer moves into its inertial frame. The optimizer tries the same quaternion start poses and climbs the overlap gradient over a quaternion and a translation with the same step rules.

metal-rocs makes two changes.

- pubchem-align3d runs a short first phase on every start and then continues only the best starts. metal-rocs runs every start for the full iteration budget. So it runs every start that RDKit runs, for at least as many iterations, and a speed gap comes from the hardware and the parallel work, not from a cheaper search. Pruning starts is a later throughput experiment, measured against this baseline.
- When a step fails, pubchem-align3d restores only `7 * sizeof(float)` bytes of the previous pose, which is stored as doubles. Its pose can then disagree with its score. metal-rocs restores the whole pose. RDKit 2026.09.2 behaves as if it restores the whole pose too. A float64 replay of the search that restores the whole pose matches RDKit's color on all 576 test pairs, and one that restores 28 bytes disagrees on 0.7% of them.

On the benchmark set, 99.99% of pairs land within 0.02 of RDKit's shape Tanimoto and 99.96% within 0.02 of its color Tanimoto. The mean differences are 1e-5 for shape and 5e-5 for color.

Color is more sensitive than shape to where the climb stops. The climb's last steps accept or stop on overlap changes of about 1e-4, out of an overlap near 400. The GPU computes in float32, and its rounding sometimes decides one of those steps the other way from RDKit's double arithmetic. The end pose then moves by about 0.01 Å. The shape Tanimoto barely changes, because it is flat at its optimum, but the color Tanimoto changes linearly with the pose. On the 576 test pairs, a float64 replay of the metal-rocs search with RDKit's start pruning matches RDKit on every pair, with color within 2e-6. Without the pruning it matches 99.7% of pairs. With its pose and overlap rounded to float32, as on the GPU, it matches 97.7%, close to the GPU's 97.0% to 97.4%, which depends on the order of the float32 sums. A compensated sum for the overlap cut its rounding error by 40% but did not reduce the misses, and it cost 11% of throughput, so the kernels keep plain float32 sums.

## Data shape

A `ShapeSet` holds many conformers packed into flat arrays. A query is a `ShapeSet` with one conformer.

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

`ShapeSet.from_rdkit(mols, conf_ids=None, color=True)` reads color features by default. With `color=False`, `features` is empty, `feature_offsets` is all zeros, and `self_color` is zeros. A conformer with no features behaves the same way, so there is no separate mode: a pair scores color when both conformers have features of a shared type, and 0 otherwise.

`degenerate_axes` picks the number of start poses. It runs over the atoms and the feature points together, because pubchem-align3d passes every alignment point to `CalculateQrat`. pubchem-align3d compares the two ratios of the sorted principal second moments against `0.85**2`. If either shape in a pair trips that test, the search runs 16 start poses, otherwise 4. A shape whose middle second moment is not positive also counts as degenerate, because `CalculateQrat` leaves `qrat` at its 1000 sentinel there.

The GPU copy of `atoms`, `features`, and their offsets lives in one C++ object that the `ShapeSet` creates once. `overlay` never uploads the database again, which matches how FastROCS keeps the database resident on the GPU.

`overlay(query, database)` returns one row per database conformer.

| Field | Type | Meaning |
| --- | --- | --- |
| `shape_tanimoto` | `float32[n]` | Best shape Tanimoto over all start poses |
| `color_tanimoto` | `float32[n]` | Color Tanimoto at that pose, and 0 when the pair shares no feature type |
| `overlap` | `float32[n]` | `V_AB` at that pose |
| `transform` | `float32[n, 4, 4]` | Maps the database conformer's input coordinates onto the query's input coordinates |

RDKit stays at the Python boundary. `ShapeSet.from_rdkit` reads molecules, picks radii, and computes inertial frames with NumPy. The C++ extension sees only NumPy arrays.

## GPU mapping

One SIMD group of 32 lanes searches one database conformer. It climbs from each start pose in turn and keeps the best.

- Query atoms sit in `constant` memory.
- The lanes share the atom pairs of the conformer. The query splits into `G` strided chunks, so a conformer with `n` atoms makes `n * G` units, one for each database atom and chunk. Lane `l` takes units `l`, `l + 32`, and so on. A unit moves its database atom by the current pose and pairs it with each query atom in its chunk.
- `lanes_of` picks `G` for each conformer to make the fewest pair steps per lane, and counts the pose a unit applies as one more step. Against a 22-atom query, a conformer with 16 atoms takes `G = 2` and keeps all 32 lanes busy, one with 20 atoms takes `G = 3`, and one with 25 to 32 atoms takes `G = 1`, one atom per lane.
- Each lane sums the overlap and its 7-component gradient over its units. `simd_sum` reduces the sums, and every lane receives the same totals.
- Every lane applies the same optimizer step, so the kernel needs no threadgroup barriers.

Lanes in different chunks read different query atoms, so their `constant` reads are not uniform. The benchmark measured no cost from it. The query in device memory ran as fast, and a copy in threadgroup memory ran 2 to 4% slower.

Color has its own kernels, and the shape kernels do not know about it. After the search, `overlay` runs a fixed-pose color kernel in the same command buffer, at the poses the search wrote. It gives one SIMD group to each conformer, keeps query features in `constant` memory, and strides lanes over database features. Two features of different types contribute 0. `score` runs the same kernel at the poses it builds. With 6.5 features per conformer on the benchmark database, color does not change throughput beyond the run-to-run spread, so the color kernels do not split the query.

Before the split, each lane held one database atom, so a conformer with 16 heavy atoms left half the lanes idle, and an idle lane cost as much as a busy one. The split raises the share of lane slots that do useful work on the benchmark database from 52% to 88%. Measured run by run against one atom per lane, the search runs 1.27 times as fast on the benchmark database. In the benchmark report, the tiled row runs 1.29 times as fast, and the whole-database row, which runs between RDKit runs and spreads more, runs 1.22 times as fast. Conformers with 10 to 16 heavy atoms run 1.46 times as fast against the 22-atom query. Those with 25 to 32 atoms keep `G = 1` and run 2% slower for the new loop. Three other layouts lost.

- Flattening the pairs, one unit per atom pair, filled 96% of lane slots but moved a database atom and added a cross product for every pair. It ran no faster than one atom per lane.
- Inner loops padded to the same length on every lane ran 9% slower than the split.
- Packing two conformers into one SIMD group, 16 lanes each, ran 10% slower than the split. The two searches run different numbers of evaluations, and the group waits for the longer one.

`fixed_pose_overlap`, which `score` runs, keeps one atom per lane. It runs one evaluation per conformer, and picking `G` there cost more than it saved. With the split, `score` ran at 0.62 times its speed. `self_overlap` runs once when a set is read and keeps one atom per lane too.

After the split, an evaluation costs a fixed part plus a part for each pair step. On the M4 Pro, the benchmark fits 3.3 ns plus 0.40 ns per pair step, in wall time over the evaluations of all conformers. The fixed part is the work outside the pair loops, such as the search step and the sums across lanes, and every lane runs it. It is 43% of an evaluation for conformers with 10 to 16 heavy atoms, so it limits small conformers. The pair loop, bound by arithmetic, limits large ones.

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
| Search quality with colors | `AlignShapes` with default options | Shape within `1e-4` on 98% of test pairs. Color within `1e-4` on 95% and within `3e-3` on 99%. Color misses come from float32 rounding at the end of the climb, as the Search section explains. The color bars leave room for a change in the order of the float32 sums, which flips a different handful of pairs. |

## Roadmap

1. Setup slice: shape-only overlay, tests, and the first benchmark against RDKit.
2. Color features and TanimotoCombo, matching RDKit with its default options. Done for `opt_param = 1.0`, where color is scored at the best shape pose. Optimizing color during the search is not supported.
3. Throughput. Lane occupancy is done. Lanes split the query, 88% of lane slots do useful work instead of 52%, and the search runs 1.27 times as fast on the benchmark database. Next are start pruning, query batching, and half precision where accuracy allows. Start pruning cuts evaluations, whose fixed part now limits small conformers.
4. Wheels. Verification runs locally on a Metal-capable Mac, because the tests and the benchmark need a real GPU. Hosted CI is deferred.
5. Virtual screening enrichment against RDKit on a public benchmark set.

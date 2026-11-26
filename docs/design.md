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

Color features, also called pharmacophore features, come in a later phase. They use the same Gaussian form with RDKit's feature definitions, and the color score adds to the shape score as in FastROCS TanimotoCombo.

## Search

The search follows pubchem-align3d. Each conformer moves into its inertial frame. The optimizer tries the same quaternion start poses and climbs the overlap gradient over a quaternion and a translation with the same step rules.

metal-rocs makes two changes.

- pubchem-align3d runs a short first phase on every start and then continues only the best starts. metal-rocs runs every start for the full iteration budget. So it runs every start that RDKit runs, for at least as many iterations, and a speed gap comes from the hardware and the parallel work, not from a cheaper search. Pruning starts is a later throughput experiment, measured against this baseline.
- When a step fails, pubchem-align3d restores only `7 * sizeof(float)` bytes of the previous pose, which is stored as doubles. Its pose can then disagree with its score. metal-rocs restores the whole pose.

On the benchmark set, 99.99% of pairs land within 0.02 of RDKit's Tanimoto, and the mean difference is 1e-5.

## Data shape

A `ShapeSet` holds many conformers packed into flat arrays. A query is a `ShapeSet` with one conformer.

| Field | Type | Meaning |
| --- | --- | --- |
| `atoms` | `float32[N, 4]` | `x, y, z, alpha` of each heavy atom, in its conformer's inertial frame |
| `offsets` | `uint32[n + 1]` | Conformer `k` owns `atoms[offsets[k]:offsets[k + 1]]` |
| `self_overlap` | `float32[n]` | `V_AA` of each conformer |
| `frame` | `float32[n, 4, 4]` | Maps inertial-frame coordinates back to the input coordinates |
| `mol_index` | `int32[n]` | Index of the input molecule |
| `conf_id` | `int32[n]` | RDKit conformer id |
| `degenerate_axes` | `bool[n]` | True when the shape is near spherical or near cylindrical, by pubchem-align3d's `CalculateQrat` test |

`degenerate_axes` picks the number of start poses. pubchem-align3d compares the two ratios of the sorted principal second moments against `0.85**2`. If either shape in a pair trips that test, the search runs 16 start poses, otherwise 4. A shape whose middle second moment is not positive also counts as degenerate, because `CalculateQrat` leaves `qrat` at its 1000 sentinel there.

The GPU copy of `atoms` and `offsets` lives in one C++ object that the `ShapeSet` creates once. `overlay` never uploads the database again, which matches how FastROCS keeps the database resident on the GPU.

`overlay(query, database)` returns one row per database conformer.

| Field | Type | Meaning |
| --- | --- | --- |
| `shape_tanimoto` | `float32[n]` | Best shape Tanimoto over all start poses |
| `overlap` | `float32[n]` | `V_AB` at that pose |
| `transform` | `float32[n, 4, 4]` | Maps the database conformer's input coordinates onto the query's input coordinates |

RDKit stays at the Python boundary. `ShapeSet.from_rdkit` reads molecules, picks radii, and computes inertial frames with NumPy. The C++ extension sees only NumPy arrays.

## GPU mapping

One SIMD group of 32 lanes searches one database conformer. It climbs from each start pose in turn and keeps the best.

- Query atoms sit in `constant` memory, so every lane reads them through the broadcast cache.
- Lane `l` takes database atoms `l`, `l + 32`, and so on, which keeps database reads contiguous. Each lane loops over all query atoms.
- Each lane sums the overlap and its 7-component gradient. `simd_sum` reduces the sums, and every lane receives the same totals.
- Every lane applies the same optimizer step, so the kernel needs no threadgroup barriers.

Each lane holds one database atom, so a conformer with 16 heavy atoms leaves half the lanes idle. The benchmark measures the cost. Throughput in occupied lane slots stays flat as the share of busy lanes changes, so an idle lane costs as much as a busy one. On the benchmark database, 52% of lane slots do useful work.

The Metal source is embedded in the extension and compiled at first use. Building a wheel needs no Metal toolchain.

## Verification

Each check uses a real oracle, never a value the code under test computed.

| Check | Oracle | Pass |
| --- | --- | --- |
| Fixed-pose scores | RDKit `rdShapeAlign.ScoreMol` | Shape Tanimoto within `1e-4` |
| GPU arithmetic | NumPy float64 overlap | Relative error under `1e-4` |
| Self overlay | A rotated, shifted copy of the query | Tanimoto above `0.999` |
| Transform | `ScoreMol` on the database conformer moved by `transform` | Equals the reported Tanimoto within `1e-3` |
| Search quality | RDKit `rdShapeAlign.AlignShapes`, shape only | 98% of test pairs within `1e-4`, 99% no lower than RDKit minus `1e-3`. The benchmark reports the share within `0.02`. |

## Roadmap

1. Setup slice: shape-only overlay, tests, and the first benchmark against RDKit.
2. Color features and TanimotoCombo.
3. Throughput: lane occupancy first, because half the lane slots idle today. Then start pruning, query batching, and half precision where accuracy allows.
4. Wheels. Verification runs locally on a Metal-capable Mac, because the tests and the benchmark need a real GPU. Hosted CI is deferred.
5. Virtual screening enrichment against RDKit on a public benchmark set.

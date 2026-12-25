<img src="assets/icon.svg" width="64" height="64" alt="">

# moloverlay

moloverlay overlays 3D molecular shapes on Apple Silicon GPUs from Python. It runs the RDKit `rdShapeAlign` search with the same default color features and reuses a prepared conformer library across queries.

![Blue crystallographic benzamidine overlaid with an orange aligned analogue. Green spheres mark donor centers and a violet sphere marks the ring center.](assets/overlay.png)

The blue query is crystallographic benzamidine. The orange probe is a 4-ethoxy analogue aligned by moloverlay. The spheres mark selected query pharmacophore centers. [Crystal structure 3PTB](https://www.rcsb.org/structure/3PTB)

## Install

On Apple Silicon with macOS 13 or later and Python 3.11 or later, install from source in a virtual environment. The build uses Git and the Xcode command line tools.

```sh
python -m pip install "moloverlay[rdkit] @ git+https://github.com/snaeppi/moloverlay.git"
```

The `rdkit` extra enables SDF and RDKit molecule I/O, and the optional `parquet` extra enables Parquet score tables. Omit extras if you only use NumPy and prepared `.shapes` inputs. [Getting started](docs/getting-started.md)

## API at a glance

| API | Use |
| --- | --- |
| `ShapeSet.from_rdkit`, `ShapeSet.from_sdf`, `ShapeSet.from_arrays` | Prepare 3D conformers once |
| `ShapeSet.save`, `ShapeSet.load` | Reuse prepared libraries from disk |
| `ColorForceField` | Set color types, SMARTS, radii, interactions, and JSON I/O |
| `ShapeQuery` | Combine aligned ligands, edit pharmacophores, and extract/score receptor exclusions |
| `electrostatic_score`, `electrostatic_score_rdkit` | Rescore aligned poses using supplied, Gasteiger, or MMFF94 partial charges |
| `overlay`, `overlay_batch` | Align each conformer to one or more queries |
| `score`, `score_batch` | Score existing poses in a common coordinate system |
| `overlay_shards` | Load and score a library one archive at a time |
| `screen` | Rank a resident or sharded library with max, mean, or RRF fusion |
| `all_vs_all`, `knn` | Stream directed conformer similarity matrices or top-k neighbors |
| `Scores.best_per_molecule` | Keep the highest-scoring conformer for each molecule |
| `apply_transform`, `write_aligned_sdf` | Apply an alignment or export selected poses with scores |
| `device_name` | Inspect the active Apple Silicon GPU name |

For a query `ShapeSet` with one conformer and a sequence of 3D RDKit molecules in `molecules`, apply the top-ranked conformer's transform to a copy of its source molecule.

```python
from moloverlay import ShapeSet, apply_transform, overlay

database = ShapeSet.from_rdkit(molecules)
scores = overlay(query, database)
row = int(scores.combo.argmax())
aligned = apply_transform(
	molecules[int(database.mol_index[row])],
	scores.transform[row],
	conf_id=int(database.conf_id[row]),
)
```

`opt_param` controls the shape and color weights during pose search. The default is `1.0`, which searches by shape and scores color at the selected pose. Pass `color_gradient=True` with `opt_param < 1.0` to include the analytic color gradient inside the line search. Use `scores_only=True` when you only need scores.

[Cookbook](docs/cookbook.md) · [Coordinate conventions](docs/coordinates.md) · [Comparison and FAQ](docs/comparison.md)

Use `screen` for ranked library hits, or run `moloverlay prepare`, `moloverlay screen`, and `moloverlay serve` from the command line. [Screening guide](docs/screening.md)

## Benchmarks

On Apple M4 Pro, moloverlay reached 472,503 overlays per second interleaved (17.2 times pooled RDKit on 12 CPU cores including preparation) and 573,628 overlays per second on 1,004,330 tiled conformers. [Throughput report](benchmarks/results/2026-12-19-m4pro.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/figures/throughput-dark.svg">
  <img src="benchmarks/figures/throughput-light.svg" alt="Median overlay throughput and min–max ranges for RDKit and moloverlay">
</picture>

Across search modes and `screen` workloads on Apple M4 Pro, default `scores_only=True` batch overlay reaches 594,299 pairs/s, `gaussian="exact"` reaches 634,954 pairs/s, GPU-transformed `electrostatic_score` reaches 1.55M fits/s, and `screen()` with its default 262,144-pair chunk size reaches 820,819 pairs/s. [Search modes and screen report](benchmarks/results/2026-12-19-track-b-m4pro.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/figures/track-b-dark.svg">
  <img src="benchmarks/figures/track-b-light.svg" alt="Search modes and screen() median throughput and ranges on Apple M4 Pro">
</picture>

With memory-mapped `.shapes` libraries, `moloverlay serve` starts on 5,000,000 conformers (`2.12 GiB`) in 465 ms and screens over loopback HTTP at 576,403 conformers/s warm (180 ms for 100k, 1.75 s for 1M, and 8.67 s for 5M conformers). [Resident HTTP report](benchmarks/results/2026-12-19-resident-http.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/figures/resident-http-dark.svg">
  <img src="benchmarks/figures/resident-http-light.svg" alt="Resident HTTP latency and mapped memory scaling across 100k, 1M, and 5M conformers">
</picture>

Across all eight DUD-E diverse targets (`112,772` molecules, `1,127,568` conformers), TanimotoCombo ROC-AUC agreed with RDKit within 0.00055 and EF1% matched on every target. [Enrichment report](benchmarks/results/2026-12-19-dude-enrichment.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/figures/dude-parity-dark.svg">
  <img src="benchmarks/figures/dude-parity-light.svg" alt="Paired ROC-AUC, BEDROC(20), and EF1% for eight DUD-E targets">
</picture>

Deterministic virtual-screening ablations across eight DUD-E targets and six multi-template LIT-PCBA targets evaluate Mills-Dean color features, color-gradient ascent, receptor exclusions, consensus queries vs multi-template RRF, and electrostatic rescoring, alongside exact-Gaussian (`CDPL.Shape`) and ESP (`espsim`) engine parity. [DUD-E ablations](benchmarks/results/2026-12-13-dude-ablations.md) · [LIT-PCBA validation](benchmarks/results/2026-12-13-lit-pcba-validation.md) · [External parity](benchmarks/results/2026-12-13-external-exact-comparison.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/figures/ablations-dark.svg">
  <img src="benchmarks/figures/ablations-light.svg" alt="Mean ROC-AUC and EF1% changes across DUD-E and LIT-PCBA ablations">
</picture>

[Benchmark methodology, results index, and reproduction commands](benchmarks/README.md)

## Development

Install [uv](https://docs.astral.sh/uv/) and the Xcode command line tools, then run the tests from the repository root on an Apple Silicon Mac.

```sh
uv run --locked pytest
```

Build and verify macOS arm64 wheels for Python 3.11 through 3.14 and a source distribution in `dist/`.

```sh
./scripts/build-wheels.sh
```

Pass a Python version such as `3.13` to build a subset. The script checks archive contents and library dependencies, rebuilds from the source distribution, and verifies installation with and without RDKit.

[Engineering design](docs/design.md) · [Roadmap](docs/roadmap.md)

moloverlay is licensed under the [MIT License](LICENSE) and redistributes third-party notices in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The 3D search ports the public-domain NCBI [pubchem-align3d](https://github.com/ncbi/pubchem-align3d) algorithm, the atom radius table and default pharmacophore SMARTS come from RDKit's BSD-3-licensed `External/pubchem_shape/PubChemShape.cpp`, and binary wheels statically link BSD-3-licensed [nanobind](https://github.com/wjakob/nanobind) (with MIT-licensed `tsl::robin_map`).

Apple, macOS, Metal, and Apple Silicon are trademarks of Apple Inc. OpenEye, ROCS, and FastROCS are trademarks of OpenEye, Cadence Molecular Sciences. moloverlay is an independent open-source project and is not affiliated with or endorsed by either company.

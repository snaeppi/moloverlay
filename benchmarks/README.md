# Benchmarks

Run the measurements from the repository root on an Apple Silicon Mac. The [results](results) directory contains the raw JSON and the corresponding reports.

## Scripts

| Script | Purpose | Output |
| --- | --- | --- |
| `run.py` | Compare NCI overlay throughput and scores with RDKit | `results/<date>-<chip>.json` and `.md` |
| `enrichment.py` | Compare virtual screening enrichment and score agreement on DUD-E | `results/<date>-dude-enrichment.json` and `.md` |
| `conformers.py` | Embed and cache NCI conformers | `.cache/<name>-<key>.pkl` |
| `data/select_nci.py` | Regenerate the NCI subset from RDKit's bundled data | `data/database.smi` and `data/queries.smi` |
| `peak_fp32.swift` | Measure fused multiply-add throughput on the GPU | Lane operations per second on standard output |
| `track_d.py` | Compare installed builds over the same prepared NCI inputs | Raw timing samples on standard output |
| `track_d_shards.py` | Compare serial and double-buffered overlay of the same archives | JSON checksums and timings on standard output |
| `serve.py` | Measure resident HTTP screening for prepared libraries | JSON on standard output |
| `plot.py` | Render the figures from the JSON reports | Light and dark SVG or PNG files |
| `index.py` | Update the results index below | This file |

### Throughput and score agreement

```sh
uv run python benchmarks/run.py
```

The standard GPU and pooled RDKit runs overlay three queries against the same NCI library. The single-process RDKit run uses the first 1,000 conformers per query and reports a rate. The tiled GPU run repeats the database to roughly one million conformers and uses one query. The JSON records the number of pairs in each run, the raw samples, score differences, and GPU work by heavy-atom bucket.

The script runs `swift benchmarks/peak_fp32.swift` to measure the GPU's fused multiply-add throughput across active lanes. The report uses that measurement and the per-bucket work counts to estimate the cost of the pair loop.

### Enrichment

```sh
uv run python benchmarks/enrichment.py
uv run python benchmarks/enrichment.py --self-test
```

The first command downloads and embeds the eight DUD-E diverse targets, then compares rankings based on the best conformer per molecule. The second command checks the metric calculations with small fixtures and makes no downloads or GPU dispatches.

Use `--targets` to choose a subset and `--no-write` for a local check that leaves the reports directory untouched. By default, the ablation compares metal-rocs at `opt_param=0.5` with RDKit at its shape-only search default. Pass `--opt-params` with no values to skip that run.

### Inputs and kernel comparisons

```sh
uv run python benchmarks/conformers.py
uv run python benchmarks/data/select_nci.py
uv run python benchmarks/track_d.py --help
uv run python benchmarks/track_d_shards.py --help
```

`conformers.py` caches its output by SMILES content, conformer count, seed, and RDKit version. Run `select_nci.py` only when regenerating the checked-in input files. It selects single-component molecules with 10 to 40 heavy atoms and elements from the supported radius table.

For `track_d.py`, supply the installation directory of each build, each containing a `metalrocs/` package. Use `track_d_shards.py` to check timing and score consistency for the currently installed build. The [Track D report](results/2026-11-29-track-d-roadmap.md) records the comparisons.

### Resident HTTP screening

Run on an idle Apple Silicon Mac. Prepare a `.mrocs` archive for each library size and use the same 3D SDF query for every run.

```sh
uv run --locked python benchmarks/serve.py query.sdf library-small.mrocs library-large.mrocs \
	--top-k 25 --repeats 10 > benchmarks/results/$(date +%F)-resident-http.json
```

The script starts a fresh `metalrocs serve` process with memory mapping for each archive. Startup includes Python imports and archive loading. The script checks for the listening message every 10 ms. It leaves the OS file cache in place, so a fresh process can still read cached pages. Run the command again to collect another startup sample per archive.

The script samples the server's RSS with `ps` just after startup and after screening. RSS includes resident mapped pages when the OS accounts for them in the process. It does not measure peak or total system memory. The first request can include Metal initialization and first access to mapped pages. Warm samples come from subsequent requests. Each sample includes the loopback connection, query parsing, screening, and receipt of the JSON response. Pass `--transforms` to measure the extra cost of returning hit poses.

Report the inputs and background load with the JSON. Use the conformer counts in the report when comparing library sizes.

### Figures and results index

```sh
python3 benchmarks/index.py
python3 benchmarks/index.py --check
uv run --locked --only-group plot python benchmarks/plot.py
uv run --locked --only-group plot python benchmarks/plot.py --format png --output-dir .audit/benchmark-pngs
```

Both generators run without Metal. With the locked plotting dependencies, the same reports produce the same SVGs even outside a Git checkout. The scripts sort dated report names by date, family, and numeric rerun suffix. The throughput and scaling figures use the last throughput report in that order. The progression figure shows one point per chip and measured revision, with the last report used for repeat measurements of a point. Enrichment figures prefer the broadest target coverage, then the last report in report order. The residual figure uses reports with a histogram for every target. Older enrichment reports can still supply paired metrics.

The current paired DUD-E plot comes from the Track D run at `f707217-dirty`. The residual plot comes from the eight-target run at `d76b42f`, which recorded the histogram bins and counts. [Paired-metrics report](results/2026-11-29-track-d-dude-enrichment.md) · [Residual report](results/2026-11-29-dude-enrichment.md)

## Methodology

- **Timing.** The standard GPU, single-process RDKit, and pooled RDKit measurements run in five interleaved rounds. Tiled GPU and per-size measurements run afterward. Reports give the median and full range.
- **Preparation.** The RDKit measurements include `PrepareConformer` because `AlignShapes` moves the probe. The pool's align-only estimate scales each measured wall time by the fraction of CPU time spent aligning. The GPU measurement reuses a prepared `ShapeSet`. Its one-time preparation cost is reported separately.
- **Machine load.** Run throughput and resident HTTP latency measurements with an idle GPU and minimal CPU load. `uptime` reports host load. The current script captures the load averages at startup. Reports generated before this change sampled load at the end despite the field's name. Deterministic virtual screening enrichment runs (`enrichment.py` and planned validation studies) do not require an idle GPU when host timing numbers are omitted. [Planned benchmark stages](../docs/roadmap.md#planned-order-of-work)
- **Caching.** The DUD-E cache stores downloads, embedded conformers, and RDKit scores. Cold runs include downloads and embedding. Warm runs reuse the files under `.cache/dude/`. Pass `--recompute-rdkit` to replace the cached reference scores.
- **Ties and errors.** Enrichment uses a seeded permutation to break score ties independently of input order. The throughput report checks repeatability and score bounds. The enrichment report records invalid scores and conformer-level differences.

## Results index

<!-- begin results index -->
| Date | Report | Kind | Chip | metal-rocs commit | Headline |
| --- | --- | --- | --- | --- | --- |
| 2026-11-25 | [2026-11-25-m4pro](results/2026-11-25-m4pro.md) | throughput | Apple M4 Pro | `ff2724a` | 328,716 overlays/s |
| 2026-11-25 | [2026-11-25-m4pro-2](results/2026-11-25-m4pro-2.md) | throughput | Apple M4 Pro | `aeece3f` | 333,784 overlays/s |
| 2026-11-25 | [2026-11-25-m4pro-3](results/2026-11-25-m4pro-3.md) | throughput | Apple M4 Pro | `1b13942` | 407,977 overlays/s |
| 2026-11-26 | [2026-11-26-dude-enrichment](results/2026-11-26-dude-enrichment.md) | enrichment | Apple M4 Pro | `81d8408-dirty` | 5 targets, worst combo ROC-AUC delta 0.00049 |
| 2026-11-26 | [2026-11-26-m4pro](results/2026-11-26-m4pro.md) | throughput | Apple M4 Pro | `31b4ae4` | 426,942 overlays/s |
| 2026-11-26 | [2026-11-26-m4pro-2](results/2026-11-26-m4pro-2.md) | throughput | Apple M4 Pro | `31e63bc` | 403,628 overlays/s |
| 2026-11-29 | [2026-11-29-dude-enrichment](results/2026-11-29-dude-enrichment.md) | enrichment | Apple M4 Pro | `d76b42f` | 8 targets, worst combo ROC-AUC delta 0.00048 |
| 2026-11-29 | [2026-11-29-m4pro](results/2026-11-29-m4pro.md) | throughput | Apple M4 Pro | `f707217` | 485,984 overlays/s |
| 2026-11-29 | [2026-11-29-track-d-dude-enrichment](results/2026-11-29-track-d-dude-enrichment.md) | enrichment | Apple M4 Pro | `f707217-dirty` | 8 targets, worst combo ROC-AUC delta 0.00054 |
| 2026-11-29 | [2026-11-29-track-d-m4pro](results/2026-11-29-track-d-m4pro.md) | other | Apple M4 Pro | `7e8882c` to `f707217` | see report |
| 2026-11-29 | [2026-11-29-track-d-roadmap](results/2026-11-29-track-d-roadmap.md) | other | Apple M4 Pro | `ce66d32` to `e59dfe0` | see report |
<!-- end results index -->

## Contributing a run from another chip

Use an Apple Silicon Mac with [uv](https://docs.astral.sh/uv/) and an Xcode installation with the Metal toolchain. Include the chip and tier, such as M1, M4 Pro, or M5 Max.

1. Clone the repository and run its tests.

	```sh
	git clone https://github.com/snaeppi/metal-rocs
	cd metal-rocs
	uv run --locked pytest
	```

2. Close GPU-intensive applications, let the machine settle, and check host load with `uptime`.
3. Run the benchmark, then regenerate the index and figures.

	```sh
	uv run --locked python benchmarks/run.py
	python3 benchmarks/index.py
	uv run --locked --only-group plot python benchmarks/plot.py
	```

4. Include the new JSON and Markdown files, the updated index, and the SVG changes in your pull request. Record the macOS version, chip, and any background load during measurement.

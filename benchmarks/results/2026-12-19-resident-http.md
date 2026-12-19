# Resident HTTP screening benchmark, Apple M4 Pro, 2026-12-19

Mapped startup latency, resident memory (RSS), and cold/warm loopback `POST /screen` latency for `moloverlay serve` on `7ae5299` across 100k, 1M, and 5M conformers (Apple M4 Pro, 24 GiB unified memory, macOS 27.3, Python 3.13.12, load average at start `1.39, 1.74, 1.60`). [Raw JSON](2026-12-19-resident-http.json)

## Inputs

The query is the 22-heavy-atom NCI query (`conformers.load("queries")[1]`, SHA-256 `217902115de9...45d11ad`), matching the tiled GPU query in `benchmarks/run.py`. Each `.shapes` library tiles the prepared 14,990-conformer NCI database (`16.5` heavy atoms and `6.5` color features on average) to exact conformer counts of 100,000, 1,000,000, and 5,000,000. Each size runs in a fresh `moloverlay serve --port 0` process with memory mapping enabled, returning `top_k=25` hits over loopback HTTP (`1` cold first request followed by `10` warm requests).

## Scaling results

| Library size | Archive size | Startup | RSS at ready | RSS after requests | First request | Warm median [min, max] | Warm throughput |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 confs | 43.4 MiB | 159.9 ms | 122.0 MiB | 138.6 MiB | 202.2 ms | 180.3 ms [179.5, 185.8] | 554,571 confs/s |
| 1,000,000 confs | 434.9 MiB | 204.8 ms | 680.6 MiB | 718.5 MiB | 1777.4 ms | 1745.5 ms [1740.4, 1881.6] | 572,916 confs/s |
| 5,000,000 confs | 2174.6 MiB | 464.7 ms | 3163.2 MiB | 2577.6 MiB | 8818.2 ms | 8674.5 ms [8658.6, 8847.9] | 576,403 confs/s |

All 33 requests returned 25 hits with zero errors.

- **Startup and memory.** Mapping 5,000,000 conformers (`2.12 GiB` archive) takes 464.7 ms end to end including Python, RDKit, Metal device init, and packing the 64-byte per-conformer `ConformerMeta` table (`305 MiB` for 5M conformers). Ready RSS reflects both `ConformerMeta` and mapped archive pages faulted during metadata validation; OS page reclaim trims unused mapped pages during screening, lowering 5M RSS from 3163.2 MiB to 2577.6 MiB.
- **Latency and linearity.** Warm HTTP screening scales linearly from 1M to 5M conformers (`572.9k` to `576.4k` conformers/s end to end, matching the raw 1M tiled GPU throughput of `573.6k` overlays/s in `2026-12-19-m4pro.md`). Fixed HTTP and query-preparation overhead adds roughly 6 ms per request, which is 3.3% at 100k conformers and under 0.1% at 5M conformers.
- **Transform export cost.** A separate (non-interleaved) five-repeat run with `--transforms` (`top_k=25`) measured `205.4 ms [183.0, 207.4]` at 100k conformers (`+25.1 ms` / `+13.9%` vs baseline median, with repeat 5 at `183.0 ms`), `1748.3 ms [1744.6, 1761.2]` at 1M conformers (`+2.8 ms` / `+0.16%`), and `8774.6 ms [8669.1, 9068.0]` at 5M conformers (`+100.1 ms` / `+1.15%`). Minimum latencies (`183.0 ms`, `1744.6 ms`, `8669.1 ms`) stayed within `10.5 ms` of the baseline minimums (`179.5 ms`, `1740.4 ms`, `8658.6 ms`) because `screen` recomputes transforms only for the winning 25 hits, while the wider median spread at 100k and 5M reflects run-to-run variance across separate server launches.

## Reproduce

```sh
uv run --locked python benchmarks/serve.py query.sdf \
	library-100k.shapes library-1m.shapes library-5m.shapes \
	--top-k 25 --repeats 10 --timeout 180 > benchmarks/results/2026-12-19-resident-http.json
```

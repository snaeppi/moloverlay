import datetime
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rdkit
from rdkit.Chem import rdShapeAlign

import conformers
import metalrocs
from metalrocs import ShapeSet, _core, overlay

ROUNDS = 5
SINGLE_CONFORMERS = 1000
TILED_CONFORMERS = 1_000_000
BUCKETS = [(10, 16), (17, 24), (25, 32), (33, 40)]
BUCKET_CONFORMERS = 300_000
CHUNK = 250
HERE = Path(__file__).parent
MEASURES = {"shape": [1.0, 0.0], "color": [0.0, 1.0], "combo": [1.0, 1.0]}


_queries, _database = None, None


def _load():
    global _queries, _database
    _queries, _database = conformers.load("queries"), conformers.load("database")


def _align(task):
    query, pairs = task
    start = time.perf_counter()
    reference = rdShapeAlign.PrepareConformer(_queries[query], 0)
    probes = [rdShapeAlign.PrepareConformer(_database[m], c) for m, c in pairs]
    prepared = time.perf_counter()
    scores = [rdShapeAlign.AlignShapes(reference, p)[:2] for p in probes]
    return prepared - start, time.perf_counter() - prepared, scores


def rdkit_tasks(database, n_queries, limit=None):
    pairs = list(zip(database.mol_index.tolist(), database.conf_id.tolist()))[:limit]
    return [(q, pairs[i : i + CHUNK]) for q in range(n_queries) for i in range(0, len(pairs), CHUNK)]


def run_rdkit(tasks, pool=None):
    start = time.perf_counter()
    results = pool.map(_align, tasks, chunksize=1) if pool else [_align(t) for t in tasks]
    wall = time.perf_counter() - start
    scores = np.array([s for _, _, chunk in results for s in chunk], dtype=np.float64)
    return {
        "pairs": len(scores),
        "wall_s": wall,
        "prepare_cpu_s": sum(r[0] for r in results),
        "align_cpu_s": sum(r[1] for r in results),
    }, scores


def run_gpu(queries, database):
    start = time.perf_counter()
    results = [overlay(q, database) for q in queries]
    wall = time.perf_counter() - start
    scores = np.concatenate([np.column_stack([r.shape_tanimoto, r.color_tanimoto]) for r in results]).astype(np.float64)
    return {"pairs": len(scores), "wall_s": wall}, scores


def gather(rows, offsets, index):
    picked = np.concatenate([rows[offsets[k] : offsets[k + 1]] for k in index])
    return picked, np.concatenate([[0], np.cumsum(np.diff(offsets)[index])]).astype(np.uint32)


def repeat_conformers(database, index, conformers_wanted):
    index = np.tile(index, -(-conformers_wanted // len(index)))
    atoms, offsets = gather(database.atoms, database.offsets, index)
    features, feature_offsets = gather(database.features, database.feature_offsets, index)
    return ShapeSet(
        atoms=atoms,
        offsets=offsets,
        self_overlap=database.self_overlap[index],
        features=features,
        feature_offsets=feature_offsets,
        self_color=database.self_color[index],
        frame=database.frame[index],
        mol_index=database.mol_index[index],
        conf_id=database.conf_id[index],
        degenerate_axes=database.degenerate_axes[index],
        _gpu=_core.Shapes(atoms, offsets, features, feature_offsets),
    )


def work(query, database):
    """Objective evaluations per conformer, and the pair steps each lane spends per evaluation."""
    degenerate = (query.degenerate_axes[0] | database.degenerate_axes).astype(np.uint8)
    evaluations, steps = database._gpu.overlay(query._gpu, degenerate)[3:]
    return evaluations.astype(np.float64), steps.astype(np.float64)


def terms(query, database):
    evaluations, steps = work(query, database)
    atoms = np.diff(database.offsets).astype(np.float64)
    used = float(np.sum(evaluations * atoms * len(query.atoms)))
    return used, float(np.sum(evaluations * 32 * steps)), float(np.sum(evaluations))


def lane_buckets(query, database):
    rows = []
    sizes = np.diff(database.offsets)
    for lo, hi in BUCKETS:
        bucket = repeat_conformers(database, np.flatnonzero((sizes >= lo) & (sizes <= hi)), BUCKET_CONFORMERS)
        overlay(query, bucket)
        walls = []
        for _ in range(ROUNDS):
            start = time.perf_counter()
            overlay(query, bucket)
            walls.append(time.perf_counter() - start)
        wall = float(np.median(walls))
        used, slots, evaluations = terms(query, bucket)
        rows.append({
            "heavy_atoms": [lo, hi],
            "conformers": len(bucket),
            "lane_utilization": used / slots,
            "atom_pair_terms_per_s": used / wall,
            "lane_slot_terms_per_s": slots / wall,
            "pair_steps_per_evaluation": slots / 32 / evaluations,
            "ns_per_evaluation": wall / evaluations * 1e9,
            "overlays_per_s": len(bucket) / wall,
            "wall_s": walls,
        })
    return rows


def ranks(x):
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x))
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=r)
    return (sums / counts)[inverse]


def accuracy(ours, theirs, database, n_queries):
    return {name: agreement(ours @ w, theirs @ w, database, n_queries) for name, w in MEASURES.items()}


def agreement(ours, theirs, database, n_queries):
    delta = ours - theirs
    per_query = []
    n = len(database)
    for q in range(n_queries):
        a, b = ours[q * n : (q + 1) * n], theirs[q * n : (q + 1) * n]
        best_a = np.full(database.mol_index.max() + 1, -1.0)
        best_b = best_a.copy()
        np.maximum.at(best_a, database.mol_index, a)
        np.maximum.at(best_b, database.mol_index, b)
        keep = best_a >= 0
        per_query.append(float(np.corrcoef(ranks(best_a[keep]), ranks(best_b[keep]))[0, 1]))
    return {
        "pairs": len(delta),
        "mean_abs_error": float(np.abs(delta).mean()),
        "within_1e-4": float(np.mean(np.abs(delta) < 1e-4)),
        "pearson_r": float(np.corrcoef(ours, theirs)[0, 1]),
        "within_0.01": float(np.mean(np.abs(delta) <= 0.01)),
        "within_0.02": float(np.mean(np.abs(delta) <= 0.02)),
        "ours_higher_by_0.02": float(np.mean(delta > 0.02)),
        "ours_lower_by_0.02": float(np.mean(delta < -0.02)),
        "min_delta": float(delta.min()),
        "max_delta": float(delta.max()),
        "molecule_rank_spearman": per_query,
    }


def bad_scores(scores):
    return int(np.sum(~np.isfinite(scores) | (scores < 0) | (scores > 1)))


def summary(runs, key="wall_s"):
    rates = [r["pairs"] / r[key] for r in runs]
    return {"median": float(np.median(rates)), "min": float(min(rates)), "max": float(max(rates))}


def markdown(report):
    m, d, t, w, a = (report[k] for k in ["machine", "data", "throughput", "work", "accuracy"])

    def rate(name):
        s = t[name]["overlays_per_s"]
        return f"{s['median']:,.0f} | {s['min']:,.0f} to {s['max']:,.0f}"

    pool = t["rdkit_pool"]["runs"]
    share = [r["align_cpu_s"] / (r["align_cpu_s"] + r["prepare_cpu_s"]) for r in pool]
    align_only = summary([{**r, "align_s": r["wall_s"] * f} for r, f in zip(pool, share)], "align_s")["median"]
    q2 = f"the {d['query_heavy_atoms'][1]}-atom query"
    gpu = t["metal-rocs"]["overlays_per_s"]["median"]
    rows = w["by_heavy_atoms"]
    buckets = "\n".join(
        f"| {b['heavy_atoms'][0]} to {b['heavy_atoms'][1]} | {b['lane_utilization']:.2f} | {b['atom_pair_terms_per_s'] / 1e9:.1f} G"
        f" | {b['lane_slot_terms_per_s'] / 1e9:.1f} G | {b['pair_steps_per_evaluation']:.1f} | {b['ns_per_evaluation']:.2f}"
        f" | {b['overlays_per_s']:,.0f} |"
        for b in rows
    )
    per_step, fixed = np.polyfit([b["pair_steps_per_evaluation"] for b in rows], [b["ns_per_evaluation"] for b in rows], 1)
    small = rows[0]
    def row(label, key, fmt):
        return f"| {label} | " + " | ".join(format(a[name][key], fmt) for name in MEASURES) + " |"

    spearman = "\n".join(
        f"| Spearman correlation of best {name} per molecule, per query | {', '.join(f'{r:.6f}' for r in a[name]['molecule_rank_spearman'])} |"
        for name in MEASURES
    )
    return f"""# Shape and color overlay benchmark, {m['chip']}, {report['date']}

metal-rocs `{report['versions']['metal-rocs']}` against RDKit {report['versions']['rdkit']} `rdShapeAlign.AlignShapes` with its default options, colors on, on macOS {m['macos']}.
Generated by `uv run python benchmarks/run.py`. The JSON file next to this one holds every run.

## Data

{d['queries']} NCI queries with {', '.join(map(str, d['query_heavy_atoms']))} heavy atoms, each overlaid on {d['database_conformers']:,} ETKDGv3 conformers of {d['database_molecules']:,} NCI molecules.
Database conformers have {d['database_heavy_atoms_mean']:.1f} heavy atoms and {d['database_features_mean']:.1f} color features on average, and {d['degenerate_share']:.1%} of them take 16 start poses instead of 4.

## Throughput

Each row is the median of {len(pool)} interleaved runs, in overlays per second.

| Engine | Median | Range |
| --- | --- | --- |
| metal-rocs on the GPU | {rate('metal-rocs')} |
| metal-rocs, {q2} on {t['metal-rocs_tiled']['conformers']:,} tiled conformers | {rate('metal-rocs_tiled')} |
| RDKit, {t['rdkit_pool']['workers']} processes | {rate('rdkit_pool')} |
| RDKit, 1 process | {rate('rdkit_1_process')} |

metal-rocs is {gpu / t['rdkit_pool']['overlays_per_s']['median']:.1f} times as fast as RDKit on all {t['rdkit_pool']['workers']} CPU cores.
The RDKit rows include `PrepareConformer` for every pair, because `AlignShapes` moves the probe it is given.
Without its share of the CPU time, the RDKit pool would reach {align_only:,.0f} overlays per second, and the ratio would be {gpu / align_only:.1f}.
The metal-rocs rows exclude `ShapeSet.from_rdkit`, which reads the database once in {d['database_prepare_s']:.2f} s and keeps it on the GPU.

## Accuracy

metal-rocs runs the RDKit search, so the two should agree pair by pair.
Both climb the shape overlap and score color at the best shape pose. Combo is the shape Tanimoto plus the color Tanimoto, from 0 to 2.
The table compares {a['shape']['pairs']:,} pairs.

| Measure | Shape | Color | Combo |
| --- | --- | --- | --- |
{row('Mean absolute difference', 'mean_abs_error', '.2e')}
{row('Pairs within 1e-4', 'within_1e-4', '.2%')}
{row('Pairs within 0.01', 'within_0.01', '.2%')}
{row('Pairs within 0.02', 'within_0.02', '.2%')}
{row('metal-rocs higher by more than 0.02', 'ours_higher_by_0.02', '.2%')}
{row('metal-rocs lower by more than 0.02', 'ours_lower_by_0.02', '.2%')}
{row('Smallest difference, metal-rocs minus RDKit', 'min_delta', '+.4f')}
{row('Largest difference, metal-rocs minus RDKit', 'max_delta', '+.4f')}

| Measure | Value |
| --- | --- |
{spearman}

## What limits the GPU

One SIMD group of 32 lanes searches one database conformer.
The query splits into G strided chunks, so each database atom makes G units of work, and the 32 lanes take the units in turn.
A lane pairs its database atom with every query atom in its chunk, one pair step each.
The kernel picks G for each conformer to make the fewest pair steps per lane, counting the pose a unit applies to its atom as one more step.
The table runs {q2} on at least {BUCKET_CONFORMERS:,} conformers from each heavy-atom range.
Lane slots count the pair steps of all 32 lanes, idle ones included.
The time per evaluation is the wall time over the evaluations of every conformer in the range.

| Heavy atoms | Lane utilization | Atom-pair terms per second | Lane-slot terms per second | Pair steps per evaluation | ns per evaluation | Overlays per second |
| --- | --- | --- | --- | --- | --- | --- |
{buckets}

A least-squares line through the rows puts an evaluation at {fixed:.2f} ns plus {per_step:.3f} ns per pair step.
The fixed part is the work outside the pair loops, such as the search step and the sums across lanes.
It is {fixed / small['ns_per_evaluation']:.0%} of an evaluation for conformers with {small['heavy_atoms'][0]} to {small['heavy_atoms'][1]} heavy atoms.
`benchmarks/peak_fp32.swift` measures the GPU's peak at {m['gpu_peak_fma_lane_ops_per_s'] / 1e12:.2f} T fused multiply-adds per second across all lanes.
At that rate, one more pair step costs each lane about {m['gpu_peak_fma_lane_ops_per_s'] * per_step * 1e-9 / 32:.0f} fused multiply-adds, so the pair loop is bound by arithmetic, not memory.
On this database, {w['lane_utilization']:.0%} of lane slots do useful work.
The search ran {w['evaluations_per_overlay']:.0f} objective evaluations per overlay on average.
The count includes 7 value-only evaluations that pick each start pose when a pair takes 4 start poses.

## Errors

metal-rocs returned {sum(report['errors']['metal-rocs_bad_scores'])} scores outside 0 to 1, and {report['errors']['metal-rocs_runs_differing_from_first']} runs differed from the first.
The tiled runs differed from the untiled scores in {sum(t['metal-rocs_tiled']['mismatches_against_untiled'])} places.
The single RDKit process differed from the pool in {report['errors']['rdkit_single_differing_from_pool']} of its pairs.
"""


def main():
    _load()
    queries = [ShapeSet.from_rdkit([m], conf_ids=[0]) for m in _queries]
    start = time.perf_counter()
    database = ShapeSet.from_rdkit(_database)
    prepare_s = time.perf_counter() - start
    workers = os.cpu_count()
    peak = subprocess.run(["swift", str(HERE / "peak_fp32.swift")], capture_output=True, text=True, check=True)
    lane_ops_per_s = float(peak.stdout)

    run_gpu(queries, database)
    gpu_runs, single_runs, pool_runs = [], [], []
    single_tasks = rdkit_tasks(database, len(queries), SINGLE_CONFORMERS)
    pool_tasks = rdkit_tasks(database, len(queries))
    gpu_scores, single_scores, pool_scores = [], [], []
    with multiprocessing.Pool(workers, initializer=_load) as pool:
        pool.map(_align, pool_tasks[:workers], chunksize=1)
        for round_ in range(ROUNDS):
            for name, runs, scores, run in [
                ("metal-rocs", gpu_runs, gpu_scores, lambda: run_gpu(queries, database)),
                ("rdkit, 1 process", single_runs, single_scores, lambda: run_rdkit(single_tasks)),
                (f"rdkit, {workers} processes", pool_runs, pool_scores, lambda: run_rdkit(pool_tasks, pool)),
            ]:
                result, s = run()
                runs.append(result)
                scores.append(s)
                print(f"round {round_ + 1} {name}: {result['pairs'] / result['wall_s']:,.0f} overlays/s", flush=True)

    gpu_evaluations = [work(q, database)[0] for q in queries]
    atom_pairs, lane_slots, _ = np.sum([terms(q, database) for q in queries], axis=0)
    atoms = np.diff(database.offsets).astype(np.float64)

    tiled = repeat_conformers(database, np.arange(len(database)), TILED_CONFORMERS)
    query = queries[1]
    untiled = overlay(query, database)
    expected = np.tile(np.column_stack([untiled.shape_tanimoto, untiled.color_tanimoto]), (len(tiled) // len(database), 1))
    tiled_runs, tiled_mismatches = [], []
    for _ in range(ROUNDS):
        result, s = run_gpu([query], tiled)
        tiled_runs.append(result)
        tiled_mismatches.append(int(np.sum(s != expected)))
        print(f"tiled {len(tiled):,} conformers: {result['pairs'] / result['wall_s']:,.0f} overlays/s", flush=True)
    buckets = lane_buckets(query, database)

    reference = pool_scores[0]
    n = len(database)
    single_reference = np.concatenate([reference[q * n : q * n + SINGLE_CONFORMERS] for q in range(len(queries))])
    report = {
        "date": datetime.date.today().isoformat(),
        "machine": {
            "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
            "gpu": metalrocs.device_name(),
            "gpu_peak_fma_lane_ops_per_s": lane_ops_per_s,
            "cpu_workers": workers,
            "macos": platform.mac_ver()[0],
            "load_average_at_start": os.getloadavg(),
        },
        "versions": {
            "metal-rocs": subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=HERE).stdout.strip(),
            "rdkit": rdkit.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "data": {
            "queries": len(queries),
            "query_heavy_atoms": [len(q.atoms) for q in queries],
            "database_molecules": int(database.mol_index.max() + 1),
            "database_conformers": len(database),
            "database_heavy_atoms_mean": float(atoms.mean()),
            "database_features_mean": float(np.diff(database.feature_offsets).mean()),
            "database_prepare_s": prepare_s,
            "degenerate_share": float(database.degenerate_axes.mean()),
        },
        "throughput": {
            "metal-rocs": {"runs": gpu_runs, "overlays_per_s": summary(gpu_runs)},
            "rdkit_1_process": {"runs": single_runs, "overlays_per_s": summary(single_runs)},
            "rdkit_pool": {"workers": workers, "runs": pool_runs, "overlays_per_s": summary(pool_runs)},
            "metal-rocs_tiled": {
                "conformers": len(tiled),
                "runs": tiled_runs,
                "overlays_per_s": summary(tiled_runs),
                "mismatches_against_untiled": tiled_mismatches,
            },
        },
        "work": {
            "objective_evaluations": float(sum(e.sum() for e in gpu_evaluations)),
            "evaluations_per_overlay": float(sum(e.sum() for e in gpu_evaluations) / (len(queries) * len(database))),
            "atom_pair_terms": atom_pairs,
            "lane_utilization": atom_pairs / lane_slots,
            "by_heavy_atoms": buckets,
        },
        "errors": {
            "metal-rocs_bad_scores": [bad_scores(s) for s in gpu_scores],
            "rdkit_bad_scores": [bad_scores(s) for s in pool_scores],
            "metal-rocs_runs_differing_from_first": sum(int(np.any(s != gpu_scores[0])) for s in gpu_scores),
            "rdkit_runs_differing_from_first": sum(int(np.any(s != reference)) for s in pool_scores),
            "rdkit_single_differing_from_pool": int(np.sum(single_scores[0] != single_reference)),
        },
        "accuracy": accuracy(gpu_scores[0], reference, database, len(queries)),
    }
    median_gpu = np.median([r["wall_s"] for r in gpu_runs])
    report["work"]["atom_pair_terms_per_s"] = atom_pairs / median_gpu

    stem = f"{report['date']}-{report['machine']['chip'].lower().replace('apple ', '').replace(' ', '')}"
    out, n = HERE / "results" / stem, 2
    while out.with_suffix(".json").exists():
        out, n = HERE / "results" / f"{stem}-{n}", n + 1
    out.parent.mkdir(exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(report))
    print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    sys.exit(main())

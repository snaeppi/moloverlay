"""Compare serial and double-buffered overlay of the same prepared NCI archive shards."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

import conformers
from moloverlay import ShapeSet, device_name, overlay_batch, overlay_shards


def serial(queries, paths, scores_only):
    for path in paths:
        database = ShapeSet.load(path, mmap=True)
        yield database, overlay_batch(queries, database, scores_only=scores_only)


def measure(screen, queries, paths, scores_only, *, check_exact=False):
    checksum = hashlib.sha256()
    pairs = errors = 0
    start = time.perf_counter()
    for database, scores in screen(queries, paths, scores_only):
        n_pairs = len(queries) * len(database)
        pairs += scores.shape_tanimoto.size
        errors += scores.shape_tanimoto.size != n_pairs
        for array in (scores.shape_tanimoto, scores.color_tanimoto):
            errors += np.count_nonzero(~np.isfinite(array) | (array < 0) | (array > 1))
        for array in (scores.overlap, scores.color_overlap):
            errors += np.count_nonzero(~np.isfinite(array) | (array < 0))
        if scores.transform is not None:
            errors += np.count_nonzero(~np.isfinite(scores.transform))
        if check_exact:
            for array in (database.mol_index, database.conf_id, scores.shape_tanimoto,
                          scores.color_tanimoto, scores.overlap, scores.color_overlap, scores.transform):
                if array is not None:
                    checksum.update(np.ascontiguousarray(array).view(np.uint8))
    return {"seconds": time.perf_counter() - start, "pairs": pairs, "errors": int(errors),
            "checksum": checksum.hexdigest() if check_exact else None}


def pipeline(queries, paths, scores_only):
    return overlay_shards(queries, paths, scores_only=scores_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    if args.shards < 2 or args.rounds < 1:
        parser.error("use at least two shards and one round")
    database = ShapeSet.from_rdkit(conformers.load("database"))
    queries = ShapeSet.from_rdkit(conformers.load("queries"), conf_ids=[0, 0, 0])
    expected_pairs = len(queries) * len(database) * args.shards
    runs = {}
    checksums = {}
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder) / f"{i}.shapes" for i in range(args.shards)]
        for path in paths:
            database.save(path)
        total_bytes = sum(p.stat().st_size for p in paths)
        del database
        for case, scores_only in (("transforms", False), ("scores-only", True)):
            expected = None
            arms = {"serial": [], "pipeline": []}
            for i in range(args.rounds + 1):
                for screen in (serial, pipeline) if i % 2 == 0 else (pipeline, serial):
                    row = measure(screen, queries, paths, scores_only, check_exact=i == 0)
                    if i == 0 and expected is None:
                        expected = row["checksum"]
                    if row["pairs"] != expected_pairs or row["errors"] or (
                        i == 0 and row["checksum"] != expected
                    ):
                        raise RuntimeError(f"{case}, {screen.__name__}: {row}")
                    if i > 0:
                        arms[screen.__name__].append(row)
            runs[case] = arms
            checksums[case] = expected
    print(json.dumps({"device": device_name(), "bytes": total_bytes,
                      "checksums": checksums, "runs": runs}, indent=2))
    for case, arms in runs.items():
        for name, rows in arms.items():
            timings = [1000 * row["seconds"] for row in rows]
            print(f"{case} {name}: {statistics.median(timings):.3f} ms "
                  f"[{min(timings):.3f}, {max(timings):.3f}]", file=sys.stderr)


if __name__ == "__main__":
    main()

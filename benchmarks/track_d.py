"""Alternating benchmarks over prepared NCI conformers, using one resident process per variant."""
import argparse
import hashlib
from importlib.machinery import BuiltinImporter, FrozenImporter, PathFinder
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

CASES = ("single", "batch", "scores-only", "joint", "fixed", "rank", "load", "mmap", "save", "export")
SCORE_FIELDS = ("shape_tanimoto", "color_tanimoto", "overlap", "color_overlap")


def worker(package, folder, cases):
    sys.meta_path[:] = [BuiltinImporter, FrozenImporter, PathFinder]
    sys.path.insert(0, str(package))
    import conformers
    import metalrocs
    from metalrocs import _core
    from metalrocs import ShapeSet, overlay_batch, score_batch, write_aligned_sdf
    from run import run_gpu

    for module in (metalrocs, _core):
        if Path(module.__file__).resolve().parent != package / "metalrocs":
            raise RuntimeError(f"Loaded {module.__file__} outside {package}")

    mols = conformers.load("database")
    query_mols = conformers.load("queries")
    queries = ShapeSet.from_rdkit(query_mols, conf_ids=[0] * len(query_mols))
    single_queries = [queries[i] for i in range(len(queries))]
    archive = folder / "input.mrocs"
    if not archive.exists():
        original = ShapeSet.from_rdkit(mols)
        original[np.tile(np.arange(len(original)), 12)].save(archive)
    database = ShapeSet.load(archive)
    small = database[:len(database) // 12]
    output = folder / f"{os.getpid()}.mrocs"
    sdf = folder / f"{os.getpid()}.sdf"
    if "rank" in cases:
        ranked = score_batch(queries, database, scores_only=True)
    if "export" in cases:
        aligned = score_batch(queries, small)
        rows = np.arange(0, len(small), 5)
    benchmarks = {
        "single": lambda: run_gpu(single_queries, small),
        "batch": lambda: overlay_batch(queries, database),
        "scores-only": lambda: overlay_batch(queries, database, scores_only=True),
        "joint": lambda: overlay_batch(queries, database, opt_param=0.5, scores_only=True),
        "fixed": lambda: score_batch(queries, database, scores_only=True),
        "rank": lambda: ranked.best_per_molecule(database, by="ref_tversky_combo"),
        "load": lambda: ShapeSet.load(archive),
        "mmap": lambda: ShapeSet.load(archive, mmap=True),
        "save": lambda: database.save(output),
        "export": lambda: write_aligned_sdf(sdf, mols, small, aligned, query_index=0, indices=rows),
    }

    def compute(case):
        start = time.perf_counter()
        result = benchmarks[case]()
        elapsed = time.perf_counter() - start
        errors = 0
        checksum = None
        if case == "single":
            info, values = result
            elapsed, work = info["wall_s"], info["pairs"]
            errors = np.count_nonzero(~np.isfinite(values) | (values < 0) | (values > 1))
        elif case in ("batch", "scores-only", "joint", "fixed", "rank"):
            values = [getattr(result, field) for field in SCORE_FIELDS]
            work = ranked.shape_tanimoto.size if case == "rank" else len(queries) * len(database)
            errors = sum(np.count_nonzero(~np.isfinite(a) | (a < 0)) for a in values)
            errors += sum(np.count_nonzero(a > 1) for a in values[:2])
            errors += result.shape_tanimoto.size != (len(queries) * len(result.mol_index) if case == "rank" else work)
            if result.transform is not None:
                errors += np.count_nonzero(~np.isfinite(result.transform))
            checksum = [float(a.sum(dtype=np.float64)) for a in values]
        elif case in ("load", "mmap"):
            work = archive.stat().st_size
            errors = len(result) != len(database) or result.molecule_names != database.molecule_names
            errors += sum(not np.array_equal(getattr(result, name), getattr(database, name))
                          for name in ("atoms", "features", "frame", "mol_index"))
        else:
            written = (output if case == "save" else sdf).read_bytes()
            work = len(written) if case == "save" else len(rows)
            errors = work != archive.stat().st_size if case == "save" else written.count(b"$$$$\n") != work
            checksum = hashlib.sha256(written).hexdigest()
        return {"seconds": elapsed, "work": work, "errors": int(errors), "checksum": checksum}

    for case in cases:
        if compute(case)["errors"]:
            raise RuntimeError(f"{package}, {case}: invalid warmup results")
    print("ready", flush=True)
    for line in sys.stdin:
        print(json.dumps(compute(line.strip())), flush=True)


def run(packages, cases, rounds):
    results = {str(p): {case: [] for case in cases} for p in packages}
    with tempfile.TemporaryDirectory() as scratch:
        processes = []
        try:
            for p in packages:
                proc = subprocess.Popen(
                    [sys.executable, __file__, "--worker", str(p), scratch, *cases],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                )
                processes.append(proc)
                if proc.stdout.readline().strip() != "ready":
                    raise RuntimeError(f"{p} failed to initialize")
            for case in cases:
                for i in range(rounds):
                    for p, proc in zip(packages, processes):
                        proc.stdin.write(case + "\n")
                        proc.stdin.flush()
                        row = json.loads(proc.stdout.readline())
                        if row["errors"]:
                            raise RuntimeError(f"{p}, {case}, round {i + 1}: {row}")
                        results[str(p)][case].append(row)
                for p in packages:
                    rows = results[str(p)][case]
                    if any(row["work"] != rows[0]["work"] or row["checksum"] != rows[0]["checksum"] for row in rows):
                        raise RuntimeError(f"{p}, {case}: work or checksums varied across runs")
                    times = [row["seconds"] * 1000 for row in rows]
                    print(f"{p.name:12s} {case:12s} {statistics.median(times):9.3f} ms "
                          f"[{min(times):9.3f}, {max(times):9.3f}] work {rows[0]['work']} errors 0",
                          file=sys.stderr, flush=True)
        finally:
            for proc in processes:
                proc.stdin.close()
                proc.wait()

    return {"machine": {"cpu_count": os.cpu_count(), "loadavg": os.getloadavg()}, "runs": results}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("packages", type=Path, nargs="+", help="directories containing installed metalrocs packages")
        parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
        parser.add_argument("--rounds", type=int, default=7)
        args = parser.parse_args()
        packages = [p.resolve() for p in args.packages]
        if len(set(packages)) != len(packages) or args.rounds < 1:
            parser.error("use distinct package directories and at least one round")
        print(json.dumps(run(packages, args.cases, args.rounds), indent=2))

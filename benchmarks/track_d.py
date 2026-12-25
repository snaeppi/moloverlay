"""Alternating benchmarks over prepared NCI conformers, using one resident process per variant."""
import argparse
from datetime import date
import hashlib
from importlib.machinery import BuiltinImporter, FrozenImporter, PathFinder
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

DEFAULT_CASES = ("single", "batch", "scores-only", "joint", "fixed", "rank", "load", "mmap", "save", "export")
TRACK_B_CASES = ("weighted-color", "color-grad", "exclusions", "starts-atoms", "starts-features", "exact", "esp")
SCREEN_CASES = ("screen-64k", "screen-256k", "screen-1m")
CASES = DEFAULT_CASES + TRACK_B_CASES + SCREEN_CASES
SUITES = {
    "default": DEFAULT_CASES,
    "track-b": ("scores-only", "joint", *TRACK_B_CASES),
    "screen": SCREEN_CASES,
    "all": CASES,
}
SCORE_FIELDS = ("shape_tanimoto", "color_tanimoto", "overlap", "color_overlap")
SCORE_CASES = (
    "batch", "scores-only", "joint", "fixed", "rank",
    "weighted-color", "color-grad", "exclusions", "starts-atoms", "starts-features", "exact",
)
SCREEN_CHUNK_SIZES = {"screen-64k": 65_536, "screen-256k": 262_144, "screen-1m": 1_048_576}
FRAGMENT_CONFORMERS = 2_000
ESP_MOLECULES = 500
EXCLUSION_COUNT = 128
ACTIVE_PACKAGE = "@active"
SCREEN_TILE_TARGET = 1_050_000


def _build_exclusions(query_mol):
    heavy = [
        query_mol.GetConformer(0).GetPositions()[a.GetIdx()]
        for a in query_mol.GetAtoms()
        if a.GetAtomicNum() > 1
    ]
    centers = np.asarray(heavy, dtype=np.float64)
    rng = np.random.default_rng(0x5EED)
    anchor_idx = rng.integers(0, len(centers), size=EXCLUSION_COUNT)
    dirs = rng.normal(size=(EXCLUSION_COUNT, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    distances = rng.uniform(3.2, 5.2, size=(EXCLUSION_COUNT, 1))
    coords = centers[anchor_idx] + dirs * distances
    radii = np.full(EXCLUSION_COUNT, 1.7, dtype=np.float64)
    weights = np.full(EXCLUSION_COUNT, 1.0, dtype=np.float64)
    return coords, radii, weights


def _prepare_esp_inputs(query_mol, fit_mols, overlay_fn, shape_set_cls):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    def charged_mol(mol):
        work = Chem.AddHs(Chem.Mol(mol), addCoords=True)
        AllChem.ComputeGasteigerCharges(work, throwOnParamFailure=False)
        charges = np.array([float(a.GetProp("_GasteigerCharge")) for a in work.GetAtoms()], dtype=np.float64)
        if not np.all(np.isfinite(charges)):
            return None
        return work, charges

    q_pair = charged_mol(query_mol)
    if q_pair is None:
        raise RuntimeError("Query molecule produced non-finite Gasteiger charges")
    q_work, q_charges = q_pair
    q_coords = np.asarray(q_work.GetConformer(0).GetPositions(), dtype=np.float64)

    subset = []
    charged_fits = []
    for mol in fit_mols:
        pair = charged_mol(mol)
        if pair is None:
            continue
        subset.append(mol)
        charged_fits.append(pair)
        if len(subset) >= ESP_MOLECULES:
            break
    q_set = shape_set_cls.from_rdkit([query_mol], conf_ids=[0])
    f_set = shape_set_cls.from_rdkit(subset)
    aligned = overlay_fn(q_set, f_set)

    coords_parts = []
    charge_parts = []
    sizes = []
    for work, chg in charged_fits:
        for conf in work.GetConformers():
            pos = np.asarray(conf.GetPositions(), dtype=np.float64)
            coords_parts.append(pos)
            charge_parts.append(chg)
            sizes.append(len(pos))
    offsets = np.concatenate([[0], np.cumsum(sizes, dtype=np.uint32)]).astype(np.uint32)
    return q_coords, q_charges, np.concatenate(coords_parts), np.concatenate(charge_parts), offsets, aligned.transform


def worker(package_arg, folder, cases):
    if package_arg != ACTIVE_PACKAGE:
        package = Path(package_arg)
        sys.meta_path[:] = [BuiltinImporter, FrozenImporter, PathFinder]
        sys.path.insert(0, str(package))
    else:
        package = None
    import conformers
    import moloverlay
    from moloverlay import _core
    from moloverlay import ShapeSet, overlay, overlay_batch, score_batch, write_aligned_sdf
    from run import run_gpu

    if package is not None:
        for module in (moloverlay, _core):
            if Path(module.__file__).resolve().parent != package / "moloverlay":
                raise RuntimeError(f"Loaded {module.__file__} outside {package}")

    case_set = set(cases)
    mols = conformers.load("database")
    query_mols = conformers.load("queries")
    queries = ShapeSet.from_rdkit(query_mols, conf_ids=[0] * len(query_mols))
    single_queries = [queries[i] for i in range(len(queries))]
    archive = folder / "input.shapes"
    if not archive.exists():
        original = ShapeSet.from_rdkit(mols)
        original[np.tile(np.arange(len(original)), 12)].save(archive)
    database = ShapeSet.load(archive)
    small = database[:len(database) // 12]
    frag_db = small[:min(FRAGMENT_CONFORMERS, len(small))]
    output = folder / f"{os.getpid()}.shapes"
    sdf = folder / f"{os.getpid()}.sdf"

    if "rank" in case_set:
        ranked = score_batch(queries, database, scores_only=True)
    if "export" in case_set:
        aligned = score_batch(queries, small)
        rows = np.arange(0, len(small), 5)

    queries_md = database_md = None
    if "weighted-color" in case_set:
        from moloverlay import ColorForceField

        ff = ColorForceField.mills_dean()
        queries_md = ShapeSet.from_rdkit(query_mols, conf_ids=[0] * len(query_mols), force_field=ff)
        md_archive = folder / "input-mills-dean.shapes"
        if not md_archive.exists():
            md_orig = ShapeSet.from_rdkit(mols, force_field=ff)
            md_orig[np.tile(np.arange(len(md_orig)), 12)].save(md_archive)
        database_md = ShapeSet.load(md_archive)

    queries_exact = database_exact = None
    if "exact" in case_set:
        queries_exact = ShapeSet.from_rdkit(query_mols, conf_ids=[0] * len(query_mols), gaussian="exact")
        ex_archive = folder / "input-exact.shapes"
        if not ex_archive.exists():
            ex_orig = ShapeSet.from_rdkit(mols, gaussian="exact")
            ex_orig[np.tile(np.arange(len(ex_orig)), 12)].save(ex_archive)
        database_exact = ShapeSet.load(ex_archive)

    excl_query = None
    if "exclusions" in case_set:
        from moloverlay import ShapeQuery

        excl_coords, excl_radii, excl_weights = _build_exclusions(query_mols[0])
        excl_query = ShapeQuery(queries[0]).with_exclusions(excl_coords, excl_radii, weights=excl_weights)

    esp_inputs = None
    if "esp" in case_set:
        from moloverlay import electrostatic_score

        esp_inputs = _prepare_esp_inputs(query_mols[0], mols, overlay, ShapeSet)

    screen_fn = None
    screen_db = None
    if case_set.intersection(SCREEN_CASES):
        from moloverlay import screen as screen_fn

        screen_archive = folder / "input-screen.shapes"
        if not screen_archive.exists():
            reps = max(1, (SCREEN_TILE_TARGET + len(small) - 1) // len(small))
            small[np.tile(np.arange(len(small)), reps)].save(screen_archive)
        screen_db = ShapeSet.load(screen_archive, mmap=True)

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
        "weighted-color": lambda: overlay_batch(queries_md, database_md, opt_param=0.5, scores_only=True),
        "color-grad": lambda: overlay_batch(queries, database, opt_param=0.5, color_gradient=True, scores_only=True),
        "exclusions": lambda: overlay(excl_query, database, opt_param=0.5, clash_weight=0.5, scores_only=True),
        "starts-atoms": lambda: overlay(queries[0], frag_db, starts="atoms", scores_only=True),
        "starts-features": lambda: overlay(queries[0], frag_db, starts="features", scores_only=True),
        "exact": lambda: overlay_batch(queries_exact, database_exact, scores_only=True),
        "esp": lambda: electrostatic_score(
            esp_inputs[0], esp_inputs[1], esp_inputs[2], esp_inputs[3],
            fit_offsets=esp_inputs[4], transform=esp_inputs[5],
        ),
        "screen-64k": lambda: screen_fn(queries[0], screen_db, top_k=100, chunk_size=SCREEN_CHUNK_SIZES["screen-64k"]),
        "screen-256k": lambda: screen_fn(queries[0], screen_db, top_k=100, chunk_size=SCREEN_CHUNK_SIZES["screen-256k"]),
        "screen-1m": lambda: screen_fn(queries[0], screen_db, top_k=100, chunk_size=SCREEN_CHUNK_SIZES["screen-1m"]),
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
        elif case in SCORE_CASES:
            values = [getattr(result, field) for field in SCORE_FIELDS]
            if case == "rank":
                work = ranked.shape_tanimoto.size
                expected_size = len(queries) * len(result.mol_index)
            elif case in ("starts-atoms", "starts-features"):
                work = len(frag_db)
                expected_size = work
            elif case == "exclusions":
                work = len(database)
                expected_size = work
            else:
                work = len(queries) * len(database)
                expected_size = work
            errors = sum(np.count_nonzero(~np.isfinite(a) | (a < 0)) for a in values)
            errors += sum(np.count_nonzero(a > 1) for a in values[:2])
            errors += result.shape_tanimoto.size != expected_size
            if result.transform is not None:
                errors += np.count_nonzero(~np.isfinite(result.transform))
            if case == "exclusions":
                errors += result.clash_overlap is None or np.count_nonzero(~np.isfinite(result.clash_overlap) | (result.clash_overlap < 0))
            checksum = [float(a.sum(dtype=np.float64)) for a in values]
            if case == "exclusions" and result.clash_overlap is not None:
                checksum.append(float(result.clash_overlap.sum(dtype=np.float64)))
        elif case == "esp":
            work = len(esp_inputs[5])
            errors = int(result.shape != (work,) or np.count_nonzero(~np.isfinite(result) | (result < -1.0 / 3.0 - 1e-4) | (result > 1.0 + 1e-4)))
            checksum = [float(result.sum(dtype=np.float64))]
        elif case in SCREEN_CASES:
            work = len(screen_db)
            errors = int(len(result) != 100 or any(not np.isfinite(h.score) for h in result))
            checksum = [float(sum(h.score for h in result)), int(sum(h.conf_index for h in result))]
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
        return {"seconds": elapsed, "work": int(work), "errors": int(errors), "checksum": checksum}

    for case in cases:
        if compute(case)["errors"]:
            raise RuntimeError(f"{package_arg}, {case}: invalid warmup results")
    print("ready", flush=True)
    for line in sys.stdin:
        print(json.dumps(compute(line.strip())), flush=True)


def _git_describe() -> str:
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=root)
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _chip_name() -> str:
    proc = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else platform.machine()


def run(packages, cases, rounds, labels=None):
    names = labels if labels else [("active" if p == ACTIVE_PACKAGE else str(p)) for p in packages]
    results = {name: {case: [] for case in cases} for name in names}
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
                    for name, proc in zip(names, processes):
                        proc.stdin.write(case + "\n")
                        proc.stdin.flush()
                        row = json.loads(proc.stdout.readline())
                        if row["errors"]:
                            raise RuntimeError(f"{name}, {case}, round {i + 1}: {row}")
                        results[name][case].append(row)
                for name in names:
                    rows = results[name][case]
                    if any(row["work"] != rows[0]["work"] or row["checksum"] != rows[0]["checksum"] for row in rows):
                        raise RuntimeError(f"{name}, {case}: work or checksums varied across runs")
                    times = [row["seconds"] * 1000 for row in rows]
                    print(f"{Path(name).name:14s} {case:16s} {statistics.median(times):9.3f} ms "
                          f"[{min(times):9.3f}, {max(times):9.3f}] work {rows[0]['work']} errors 0",
                          file=sys.stderr, flush=True)
        finally:
            for proc in processes:
                proc.stdin.close()
                proc.wait()

    is_track_b = any(case in TRACK_B_CASES or case in SCREEN_CASES for case in cases)
    versions = {
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    if len(packages) == 1 and packages[0] == ACTIVE_PACKAGE:
        versions["moloverlay"] = _git_describe()
    else:
        versions["runner_commit"] = _git_describe()
    report = {
        "date": date.today().isoformat(),
        "versions": versions,
        "machine": {
            "chip": _chip_name(),
            "macos": platform.mac_ver()[0],
            "cpu_count": os.cpu_count(),
            "loadavg": list(os.getloadavg()),
        },
        "cases": list(cases),
        "rounds": rounds,
        "runs": results,
    }
    if is_track_b:
        report["kind"] = "track-b"
    return report


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument(
            "packages", type=Path, nargs="*",
            help="directories containing installed moloverlay packages (defaults to the active environment)",
        )
        parser.add_argument("--suite", choices=tuple(SUITES), default="default")
        parser.add_argument("--cases", nargs="+", choices=CASES, default=None)
        parser.add_argument("--rounds", type=int, default=7)
        parser.add_argument("--labels", nargs="+", default=None, help="optional labels matching packages")
        args = parser.parse_args()
        packages = [p.resolve() for p in args.packages] if args.packages else [ACTIVE_PACKAGE]
        cases = tuple(args.cases) if args.cases is not None else SUITES[args.suite]
        if len(set(packages)) != len(packages) or args.rounds < 1:
            parser.error("use distinct package directories and at least one round")
        if args.labels is not None and (len(args.labels) != len(packages) or len(set(args.labels)) != len(args.labels)):
            parser.error("supply one distinct label per package")
        print(json.dumps(run(packages, cases, args.rounds, labels=args.labels), indent=2))

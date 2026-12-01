from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import get_args

from metalrocs import ScreenHit, ShapeSet, screen
from metalrocs._overlay import _RankingMetric
from metalrocs._rdkit_io import _iter_sdf_blocks
from metalrocs._screen import _Fusion
from metalrocs._sdf import _AlignedConformer, _write_aligned_conformers
from metalrocs._shapeset_io import _MAGIC

_FIELDS = (
    "rank", "score", "query_index", "shard_index", "shard_path", "conf_index", "mol_index",
    "conf_id", "name", "shape_tanimoto", "color_tanimoto", "tanimoto_combo",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="metalrocs", description="3D shape screening on Apple Silicon.")
    parser.add_argument("--version", action="version", version=version("metal-rocs"))
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Prepare a library from SDF or 3D CXSMILES.")
    prepare.add_argument("input", type=Path)
    prepare.add_argument("output", type=Path, help="Archive path, or a new directory with --shard-size.")
    prepare.add_argument("--shard-size", type=_positive, help="Target conformer count per shard.")
    prepare.add_argument("--workers", type=_positive, default=1)
    prepare.add_argument("--shape-only", action="store_true", help="Skip color features.")
    prepare.add_argument("--group-by", help="Group SDF conformers by '_Name' or an SD property name.")
    prepare.add_argument("--skip-invalid", action="store_true")

    search = commands.add_parser("screen", help="Rank prepared conformers against one or more queries.")
    search.add_argument("queries", type=Path, help="SDF, 3D CXSMILES, or a prepared archive.")
    search.add_argument("database", type=Path, nargs="+", help="Prepared archives in shard order.")
    search.add_argument("--top-k", type=_positive, default=100)
    search.add_argument("--by", choices=get_args(_RankingMetric), default="combo")
    search.add_argument("--fusion", choices=get_args(_Fusion), default="max")
    search.add_argument("--opt-param", type=float, default=1.0)
    search.add_argument("--per-conformer", action="store_true", help="Allow multiple hits per molecule.")
    search.add_argument("--no-mmap", action="store_true", help="Load legacy .npz archives or copy inputs.")
    search.add_argument("--csv", metavar="PATH", help="Write a score table. Use - for standard output.")
    search.add_argument("--parquet", type=Path, help="Write a Parquet score table.")
    search.add_argument("--sdf", type=Path, help="Write aligned hits in rank order.")
    search.add_argument("--source", type=Path, action="append",
                        help="Original library input for --sdf. Repeat for shards with different inputs.")

    serve = commands.add_parser("serve", help="Keep a prepared database resident behind an HTTP API.")
    serve.add_argument("database", type=Path)
    serve.add_argument("--source", type=Path, help="Original library input for aligned SDF responses.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-mmap", action="store_true")
    return parser


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _is_cxsmiles(path: Path) -> bool:
    source = path.with_suffix("") if path.suffix.lower() == ".gz" else path
    return source.suffix.lower() in {".smi", ".smiles", ".cxsmiles"}


def _iter_cxsmiles(path: Path) -> Iterator:
    from rdkit import Chem

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as channel:
        for line in channel:
            line = line.strip()
            if line and not line.startswith("#"):
                molecule = Chem.MolFromSmiles(line)
                yield molecule if molecule is not None and molecule.GetNumConformers() else None


def _read_queries(path: Path, mmap: bool) -> ShapeSet:
    suffix = path.suffix.lower()
    with path.open("rb") as source:
        binary = source.peek(len(_MAGIC)).startswith(_MAGIC)
        if binary or suffix in {".mrocs", ".npz"}:
            return ShapeSet._load_file(source, mmap=mmap and (binary or suffix != ".npz"))
    if _is_cxsmiles(path):
        return ShapeSet.from_rdkit(_iter_cxsmiles(path))
    return ShapeSet.from_sdf(path)


def _prepare(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise ValueError("prepare needs a separate output path")
    options = dict(color=not args.shape_only, workers=args.workers, skip_invalid=args.skip_invalid)
    cxsmiles = _is_cxsmiles(args.input)
    if cxsmiles and args.group_by is not None:
        raise ValueError("--group-by is only supported for SDF inputs")
    sdf_options = dict(options, group_by=args.group_by)
    if args.shard_size is None:
        if cxsmiles:
            library = ShapeSet.from_rdkit(_iter_cxsmiles(args.input), **options)
        else:
            library = ShapeSet.from_sdf(args.input, **sdf_options)
        library.save(args.output)
        return

    if args.output.exists():
        raise FileExistsError(f"shard directory already exists: {args.output}")
    if cxsmiles:
        batches = ShapeSet.iter_rdkit(_iter_cxsmiles(args.input), batch_size=args.shard_size, **options)
    else:
        batches = ShapeSet.iter_sdf(args.input, batch_size=args.shard_size, **sdf_options)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".metalrocs-") as temp:
        staging = Path(temp) / "shards"
        staging.mkdir()
        count = 0
        for count, batch in enumerate(batches, start=1):
            batch.save(staging / f"part-{count:08d}.mrocs")
        if count == 0:
            raise ValueError("input contains no valid 3D conformers")
        os.rename(staging, args.output)


def _hit_row(rank: int, hit: ScreenHit) -> dict:
    return dict(zip(_FIELDS, (
        rank, hit.score, hit.query_index, hit.shard_index,
        str(hit.shard_path) if hit.shard_path is not None else None,
        hit.conf_index, hit.mol_index, hit.conf_id, hit.name,
        hit.shape_tanimoto, hit.color_tanimoto, hit.combo,
    )))


@contextmanager
def _staged_output(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".metalrocs-") as tmp:
        staging = Path(tmp) / path.name
        yield staging
        os.replace(staging, path)


def _write_csv(path: str, rows: list[dict]) -> None:
    def write(channel):
        writer = csv.DictWriter(channel, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    if path == "-":
        write(sys.stdout)
    else:
        with _staged_output(Path(path)) as staging, staging.open("w", encoding="utf-8", newline="") as channel:
            write(channel)


def _write_parquet(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    text_fields = {"shard_path", "name"}
    score_fields = {"score", "shape_tanimoto", "color_tanimoto", "tanimoto_combo"}
    schema = pa.schema([
        (name, pa.string() if name in text_fields else pa.float64() if name in score_fields else pa.int64())
        for name in _FIELDS
    ])
    with _staged_output(path) as staging:
        parquet.write_table(pa.Table.from_pylist(rows, schema=schema), staging)


def _read_source(path: Path, wanted: set[int]) -> dict[int, object]:
    from rdkit import Chem

    remaining = wanted.copy()
    molecules = {}
    cxsmiles = _is_cxsmiles(path)
    records = enumerate(_iter_cxsmiles(path)) if cxsmiles else _iter_sdf_blocks(path)
    for index, record in records:
        if index not in remaining:
            continue
        if cxsmiles:
            molecule = record
        else:
            text = record if record.endswith(("\n", "\r")) else record + "\n"
            sdf = BytesIO((text + "$$$$\n").encode("utf-8"))
            molecule = next(Chem.ForwardSDMolSupplier(sdf, removeHs=False), None)
        molecules[index] = molecule
        remaining.remove(index)
        if not remaining:
            return molecules
    raise ValueError(f"missing molecule records in {path}: {sorted(remaining)}")


def _hit_record_index(hit: ScreenHit) -> int:
    if hit._record_index is not None:
        if hit._record_index < 0:
            raise ValueError(
                "cannot export aligned conformers from concatenated grouped sources; "
                "screen shards separately or use transforms=True"
            )
        return hit._record_index
    if hit.conf_id != 0:
        raise ValueError(
            f"cannot export grouped conformer (mol_index={hit.mol_index}, conf_id={hit.conf_id}) without source record indices"
        )
    return hit.mol_index


def _aligned_hits(hits: list[ScreenHit], sources: Sequence[Path]) -> Iterator[_AlignedConformer]:
    requested = defaultdict(set)
    for hit in hits:
        requested[sources[hit.shard_index]].add(_hit_record_index(hit))
    inputs = {source: _read_source(source, indices) for source, indices in requested.items()}

    for rank, hit in enumerate(hits, start=1):
        source = sources[hit.shard_index]
        assert hit.transform is not None
        record_index = _hit_record_index(hit)
        yield _AlignedConformer(
            inputs[source][record_index], hit.mol_index, hit.conf_id, hit.atom_count, hit.name,
            hit.transform, {
                "rank": float(rank),
                "score": hit.score,
                "query_index": float(hit.query_index),
                "shard_index": float(hit.shard_index),
                "shape_tanimoto": hit.shape_tanimoto,
                "color_tanimoto": hit.color_tanimoto,
                "tanimoto_combo": hit.combo,
            },
            source_conf_id=-1,
        )


def _search(args: argparse.Namespace) -> None:
    if args.sdf and not args.source:
        raise ValueError("--sdf needs --source with the original library input")
    if args.source and (not args.sdf or len(args.source) not in (1, len(args.database))):
        raise ValueError("supply one --source for all shards or one per archive with --sdf")
    output = [path.resolve() for path in (args.sdf, args.parquet) if path is not None]
    if args.csv and args.csv != "-":
        output.append(Path(args.csv).resolve())
    inputs = {path.resolve() for path in (args.queries, *args.database, *(args.source or []))}
    if inputs.intersection(output) or len(output) != len(set(output)):
        raise ValueError("inputs and outputs must use separate paths")

    if args.parquet:
        try:
            import pyarrow
        except ImportError as exc:
            raise ValueError('install "metal-rocs[parquet]" to write Parquet') from exc

    queries = _read_queries(args.queries, mmap=not args.no_mmap)
    hits = screen(
        queries, args.database, top_k=args.top_k, by=args.by, fusion=args.fusion,
        per_molecule=not args.per_conformer, opt_param=args.opt_param, transforms=args.sdf is not None,
        mmap=not args.no_mmap,
    )
    if args.sdf:
        sources = args.source if len(args.source) > 1 else args.source * len(args.database)
        _write_aligned_conformers(args.sdf, _aligned_hits(hits, sources))
    rows = [_hit_row(rank, hit) for rank, hit in enumerate(hits, start=1)]
    if args.parquet:
        _write_parquet(args.parquet, rows)
    if args.csv or not (args.parquet or args.sdf):
        _write_csv(args.csv or "-", rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            _prepare(args)
        elif args.command == "screen":
            _search(args)
        else:
            from metalrocs._server import serve

            serve(args.database, args.host, args.port, mmap=not args.no_mmap, source=args.source)
    except ModuleNotFoundError as exc:
        if exc.name == "rdkit":
            parser.exit(2, 'metalrocs: install "metal-rocs[rdkit]" for molecule input or output\n')
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"metalrocs: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

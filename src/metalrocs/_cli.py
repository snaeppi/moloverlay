from __future__ import annotations

import argparse
import array
import codecs
import csv
import gzip
import hashlib
import os
import stat
import struct
import sys
import tempfile
import threading
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from importlib.metadata import version
from io import BytesIO, TextIOWrapper
from pathlib import Path
from typing import BinaryIO, get_args

import numpy as np

from metalrocs import ColorForceField, ScreenHit, ShapeQuery, ShapeSet, screen
from metalrocs._overlay import _RankingMetric, _Starts
from metalrocs._rdkit_io import (
    _detect_gzip_stream,
    _is_sdf_delimiter,
    _iter_byte_lines,
    extract_rdkit_spans_packed,
    extract_sdf_packed,
    iter_rdkit_spans_packed,
    iter_sdf_byte_blocks_file,
    iter_sdf_packed,
)
from metalrocs._screen import _Fusion, _archive_id
from metalrocs._sdf import _AlignedConformer, _write_aligned_conformers
from metalrocs._shapeset import _Gaussian
from metalrocs._shapeset_io import (
    _MAGIC,
    _SOURCE_META_ID,
    _SOURCE_SPANS_ID,
    encode_source_meta,
    inspect_archive_metadata,
    load_archive,
    read_source_spans_file,
    record_digest,
    save_archive,
    source_fingerprint_file,
)

_FIELDS = (
    "rank", "score", "query_index", "shard_index", "shard_path", "conf_index", "mol_index",
    "conf_id", "name", "shape_tanimoto", "color_tanimoto", "tanimoto_combo",
)
_FIELDS_WITH_CLASH = (*_FIELDS, "clash_overlap")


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
    prepare.add_argument("--force-field", help="Color force field ('mills-dean' or path to a JSON file).")
    prepare.add_argument("--gaussian", choices=("pubchem", "exact"), default="pubchem")
    prepare.add_argument("--group-by", help="Group SDF conformers by '_Name' or an SD property name.")
    prepare.add_argument("--skip-invalid", action="store_true")

    search = commands.add_parser("screen", help="Rank prepared conformers against one or more queries.")
    search.add_argument("queries", type=Path, help="SDF, 3D CXSMILES, .sq, or prepared archive.")
    search.add_argument("database", type=Path, nargs="+", help="Prepared archives in shard order.")
    search.add_argument("--top-k", type=_positive, default=100)
    search.add_argument("--by", choices=get_args(_RankingMetric), default="combo")
    search.add_argument("--fusion", choices=get_args(_Fusion), default="max")
    search.add_argument("--rrf-k", type=_positive, default=60)
    search.add_argument("--opt-param", type=float, default=1.0)
    search.add_argument("--w-shape", type=float, default=1.0)
    search.add_argument("--w-color", type=float, default=1.0)
    search.add_argument("--starts", choices=get_args(_Starts), default="inertial")
    search.add_argument("--clash-weight", type=float, default=0.0)
    search.add_argument("--color-gradient", action="store_true",
                        help="Include the analytic color Gaussian gradient in the line search.")
    search.add_argument("--max-preiters", type=_nonnegative, default=10)
    search.add_argument("--max-postiters", type=_nonnegative, default=30)
    search.add_argument("--per-conformer", action="store_true", help="Allow multiple hits per molecule.")
    search.add_argument("--no-mmap", action="store_true", help="Load legacy .npz archives or copy inputs.")
    search.add_argument("--csv", metavar="PATH", help="Write a score table. Use - for standard output.")
    search.add_argument("--parquet", type=Path, help="Write a Parquet score table.")
    search.add_argument("--sdf", type=Path, help="Write aligned hits in rank order.")
    search.add_argument("--source", type=Path, action="append",
                        help="Original library input for --sdf. Repeat for shards with different inputs.")

    serve = commands.add_parser("serve", help="Keep a prepared database resident behind an HTTP API.")
    serve.add_argument("database", type=Path, nargs="+", help="Prepared archives in shard order.")
    serve.add_argument("--source", type=Path, action="append",
                       help="Original library input for aligned SDF responses. Repeat per shard if needed.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--no-mmap", action="store_true")
    return parser


def _positive(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def _nonnegative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return parsed


def _is_cxsmiles(path: Path) -> bool:
    source = path.with_suffix("") if path.suffix.lower() == ".gz" else path
    return source.suffix.lower() in {".smi", ".smiles", ".cxsmiles"}


def _iter_cxsmiles_with_spans(
    path: Path,
    want_spans: bool,
    source_info: dict[str, object] | None = None,
) -> Iterator[tuple[object, tuple[int, int, int] | None]]:
    from rdkit import Chem

    info: dict[str, object] = {} if source_info is None else source_info
    with path.open("rb") as raw_fh:
        is_gz, stream = _detect_gzip_stream(raw_fh)
        info["is_gz"] = is_gz
        if not is_gz and stream is raw_fh:
            try:
                st = os.fstat(raw_fh.fileno())
            except (AttributeError, OSError, ValueError):
                st = None
            if st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink > 0:
                info["fingerprint"] = source_fingerprint_file(raw_fh)
                raw_fh.seek(0)
        if not want_spans or "fingerprint" not in info:
            with (gzip.GzipFile(fileobj=stream, mode="rb") if is_gz else nullcontext(stream)) as text_stream:
                channel = TextIOWrapper(text_stream, encoding="utf-8", errors="replace")
                try:
                    for line in channel:
                        line = line.strip()
                        if line and not line.startswith("#"):
                            molecule = Chem.MolFromSmiles(line)
                            valid = molecule if molecule is not None and molecule.GetNumConformers() else None
                            yield valid, None
                finally:
                    channel.detach()
            return

        for raw_line, start, end in _iter_byte_lines(raw_fh, chunk_size=1_048_576):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line and not line.startswith("#"):
                molecule = Chem.MolFromSmiles(line)
                valid = molecule if molecule is not None and molecule.GetNumConformers() else None
                span = (start, end, record_digest(raw_line)) if valid is not None else None
                yield valid, span


def _iter_cxsmiles(path: Path) -> Iterator:
    for molecule, _ in _iter_cxsmiles_with_spans(path, False):
        yield molecule


def _is_archive_query(path: Path) -> bool:
    suffix = path.suffix.lower()
    with path.open("rb") as source:
        return source.read(len(_MAGIC)) == _MAGIC or suffix in {".mrocs", ".sq", ".npz"}


def _read_queries(
    path: Path,
    mmap: bool,
    *,
    force_field: ColorForceField | None = None,
    gaussian: _Gaussian = "pubchem",
) -> ShapeSet | ShapeQuery:
    suffix = path.suffix.lower()
    with path.open("rb") as source:
        binary = source.read(len(_MAGIC)) == _MAGIC
        if binary or suffix in {".mrocs", ".sq", ".npz"}:
            source.seek(0)
            arrays, mapped_sections = load_archive(source, mmap=mmap and (binary or suffix != ".npz"))
            if "exclusions" in arrays:
                return ShapeQuery._from_archive(arrays, source, mapped_sections)
            return ShapeSet._from_archive(arrays, source, mapped_sections)
    if _is_cxsmiles(path):
        return ShapeSet.from_rdkit(_iter_cxsmiles(path), force_field=force_field, gaussian=gaussian)
    return ShapeSet.from_sdf(path, force_field=force_field, gaussian=gaussian)


def _resolve_force_field(spec: str | None) -> ColorForceField | None:
    if spec is None:
        return None
    if spec == "mills-dean":
        return ColorForceField.mills_dean()
    return ColorForceField.load(spec)


def _save_prepared(
    path: Path,
    shapes: ShapeSet,
    span_by_record: dict[int, tuple[int, int, int]] | None,
    meta_bytes: np.ndarray | None,
) -> None:
    if span_by_record is None or meta_bytes is None or path.suffix == ".npz":
        if span_by_record is not None:
            span_by_record.clear()
        shapes.save(path)
        return
    rec_ids = shapes._record_index if shapes._record_index is not None else shapes.mol_index.astype(np.int64)
    spans = np.array([span_by_record[int(r)] for r in rec_ids], dtype=np.uint64)
    max_rec = int(rec_ids.max())
    for key in [k for k in span_by_record if k <= max_rec]:
        del span_by_record[key]
    save_archive(
        path,
        shapes._archive_arrays(),
        extra_sections=[(_SOURCE_SPANS_ID, spans), (_SOURCE_META_ID, meta_bytes)],
    )


def _prepare(args: argparse.Namespace) -> None:
    if args.input.resolve() == args.output.resolve():
        raise ValueError("prepare needs a separate output path")
    if args.shape_only and args.force_field is not None:
        raise ValueError("--force-field cannot be combined with --shape-only")
    cxsmiles = _is_cxsmiles(args.input)
    if args.group_by is not None:
        if not args.group_by:
            raise ValueError("--group-by must be a nonempty property name")
        if cxsmiles:
            raise ValueError("--group-by is only supported for SDF inputs")
    force_field = _resolve_force_field(args.force_field)
    write_spans = args.shard_size is not None or args.output.suffix != ".npz"
    span_by_record: dict[int, tuple[int, int, int]] | None = {} if write_spans else None
    source_info: dict[str, object] = {}
    if args.shard_size is None:
        if cxsmiles:
            packed = extract_rdkit_spans_packed(
                _iter_cxsmiles_with_spans(args.input, write_spans, source_info=source_info),
                not args.shape_only,
                args.workers,
                args.skip_invalid,
                force_field,
                span_by_record,
            )
            library = ShapeSet._from_packed(packed, args.gaussian, force_field)
        else:
            packed = extract_sdf_packed(
                args.input,
                not args.shape_only,
                True,
                False,
                args.skip_invalid,
                args.workers,
                force_field,
                None,
                args.group_by,
                span_by_record,
                source_info=source_info,
            )
            library = replace(
                ShapeSet._from_packed(packed, args.gaussian, force_field),
                _source_token=source_info.get("token"),
            )
        meta_bytes = (
            encode_source_meta(source_info["fingerprint"])
            if write_spans and not source_info.get("is_gz") and "fingerprint" in source_info
            else None
        )
        _save_prepared(args.output, library, span_by_record, meta_bytes)
        return

    if args.output.exists():
        raise FileExistsError(f"shard directory already exists: {args.output}")
    if cxsmiles:
        batches = (
            ShapeSet._from_packed(packed, args.gaussian, force_field)
            for packed in iter_rdkit_spans_packed(
                _iter_cxsmiles_with_spans(args.input, write_spans, source_info=source_info),
                args.shard_size,
                not args.shape_only,
                args.skip_invalid,
                args.workers,
                force_field,
                span_by_record,
            )
        )
    else:
        batches = (
            replace(
                ShapeSet._from_packed(packed, args.gaussian, force_field),
                _source_token=source_info.get("token"),
            )
            for packed in iter_sdf_packed(
                args.input,
                args.shard_size,
                not args.shape_only,
                True,
                False,
                args.skip_invalid,
                args.workers,
                force_field,
                None,
                args.group_by,
                span_by_record,
                source_info=source_info,
            )
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix=".metalrocs-") as temp:
        staging = Path(temp) / "shards"
        staging.mkdir()
        count = 0
        meta_bytes: np.ndarray | None = None
        for count, batch in enumerate(batches, start=1):
            if (
                meta_bytes is None
                and write_spans
                and not source_info.get("is_gz")
                and "fingerprint" in source_info
            ):
                meta_bytes = encode_source_meta(source_info["fingerprint"])
            _save_prepared(staging / f"part-{count:08d}.mrocs", batch, span_by_record, meta_bytes)
        if count == 0:
            raise ValueError("input contains no valid 3D conformers")
        os.rename(staging, args.output)


def _hit_row(rank: int, hit: ScreenHit, *, include_clash: bool = False) -> dict:
    fields = _FIELDS_WITH_CLASH if include_clash else _FIELDS
    values = [
        rank, hit.score, hit.query_index, hit.shard_index,
        str(hit.shard_path) if hit.shard_path is not None else None,
        hit.conf_index, hit.mol_index, hit.conf_id, hit.name,
        hit.shape_tanimoto, hit.color_tanimoto, hit.combo,
    ]
    if include_clash:
        values.append(hit.clash_overlap)
    return dict(zip(fields, values))


@contextmanager
def _staged_output(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".metalrocs-") as tmp:
        staging = Path(tmp) / path.name
        yield staging
        os.replace(staging, path)


def _write_csv(path: str, rows: list[dict], fields: Sequence[str] = _FIELDS) -> None:
    def write(channel):
        writer = csv.DictWriter(channel, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if path == "-":
        write(sys.stdout)
    else:
        with _staged_output(Path(path)) as staging, staging.open("w", encoding="utf-8", newline="") as channel:
            write(channel)


def _write_parquet(path: Path, rows: list[dict], fields: Sequence[str] = _FIELDS) -> None:
    import pyarrow as pa
    import pyarrow.parquet as parquet

    text_fields = {"shard_path", "name"}
    score_fields = {"score", "shape_tanimoto", "color_tanimoto", "tanimoto_combo", "clash_overlap"}
    schema = pa.schema([
        (name, pa.string() if name in text_fields else pa.float64() if name in score_fields else pa.int64())
        for name in fields
    ])
    with _staged_output(path) as staging:
        parquet.write_table(pa.Table.from_pylist(rows, schema=schema), staging)


def _read_source_file(
    f: BinaryIO, wanted: set[int], *, cxsmiles: bool, is_gz: bool, label: Path,
) -> dict[int, object]:
    from rdkit import Chem

    remaining = wanted.copy()
    molecules = {}
    with (gzip.GzipFile(fileobj=f, mode="rb") if is_gz else nullcontext(f)) as stream:
        if cxsmiles:
            wrapper = TextIOWrapper(stream, encoding="utf-8", errors="replace")
            try:
                idx = 0
                for raw_line in wrapper:
                    line = raw_line.strip()
                    if line and not line.startswith("#"):
                        if idx in remaining:
                            mol = Chem.MolFromSmiles(line)
                            molecules[idx] = mol if mol is not None and mol.GetNumConformers() else None
                            remaining.remove(idx)
                            if not remaining:
                                return molecules
                        idx += 1
            finally:
                wrapper.detach()
        else:
            for index, record, _, _, _ in iter_sdf_byte_blocks_file(stream, compute_digest=False):
                if index not in remaining:
                    continue
                text = record if record.endswith(("\n", "\r")) else record + "\n"
                sdf = BytesIO((text + "$$$$\n").encode("utf-8"))
                molecules[index] = next(Chem.ForwardSDMolSupplier(sdf, removeHs=False), None)
                remaining.remove(index)
                if not remaining:
                    return molecules
    raise ValueError(f"missing molecule records in {label}: {sorted(remaining)}")


def _path_archive_id(path: Path) -> str:
    with path.open("rb") as f:
        return _archive_id(f.fileno())


_DIRECT_SPAN_LIMIT = 65_536


def _spans_array(spans: array.array) -> np.ndarray:
    if not spans:
        return np.empty((0, 2), dtype=np.uint64)
    arr = np.frombuffer(spans, dtype=np.uint64).reshape(-1, 2)
    arr.flags.writeable = False
    return arr


def _scan_source_spans_file(
    f: BinaryIO, *, is_cxsmiles: bool, wanted: set[int] | None = None,
) -> dict[int, tuple[int, int]] | np.ndarray:
    spans = array.array("Q")
    found: dict[int, tuple[int, int]] = {}
    if wanted is not None and not wanted:
        return found
    f.seek(0)
    if is_cxsmiles:
        idx = 0
        for raw_line, line_start, line_end in _iter_byte_lines(f, chunk_size=1_048_576):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line and not line.startswith("#"):
                if wanted is None:
                    spans.append(line_start)
                    spans.append(line_end)
                elif idx in wanted:
                    found[idx] = (line_start, line_end)
                    if len(found) == len(wanted):
                        return found
                idx += 1
        return found if wanted is not None else _spans_array(spans)

    block_start = 0
    end = 0
    has_nonws = False
    idx = 0
    for raw_line, line_start, line_end in _iter_byte_lines(f, chunk_size=1_048_576):
        end = line_end
        if _is_sdf_delimiter(raw_line):
            if wanted is None:
                spans.append(block_start)
                spans.append(line_start)
            elif idx in wanted:
                found[idx] = (block_start, line_start)
                if len(found) == len(wanted):
                    return found
            idx += 1
            block_start = line_end
            has_nonws = False
        elif not has_nonws and raw_line.decode("utf-8", errors="replace").strip():
            has_nonws = True
    if block_start < end and has_nonws:
        if wanted is None:
            spans.append(block_start)
            spans.append(end)
        elif idx in wanted:
            found[idx] = (block_start, end)
    return found if wanted is not None else _spans_array(spans)


def _verify_large_span(
    f: BinaryIO, start: int, length: int, expected_digest: int, *, cxsmiles: bool,
) -> bool:
    f.seek(start)
    remaining = length
    digest = hashlib.blake2b(digest_size=8)
    ended = False
    pending_cr = False
    decoder = None if cxsmiles else codecs.getincrementaldecoder("utf-8")(errors="replace")
    token = ""
    closed_token = False
    line_invalid = False

    def _feed_sdf(part: bytes, *, end_of_line: bool) -> bool:
        nonlocal token, closed_token, line_invalid
        assert decoder is not None
        if not line_invalid and (part or end_of_line):
            text = decoder.decode(part, final=end_of_line)
            if text:
                stripped = text.strip()
                if not stripped:
                    if token:
                        closed_token = True
                elif closed_token or (token and text != text.lstrip()):
                    line_invalid = True
                else:
                    token += stripped
                    if len(token) > 4 or not "$$$$".startswith(token):
                        line_invalid = True
                    elif text != text.rstrip():
                        closed_token = True
        if end_of_line:
            is_delim = not line_invalid and token == "$$$$"
            decoder.reset()
            token = ""
            closed_token = False
            line_invalid = False
            if is_delim:
                return False
        return True

    while remaining > 0:
        chunk = f.read(min(remaining, _DIRECT_SPAN_LIMIT))
        if not chunk:
            return False
        remaining -= len(chunk)
        digest.update(chunk)
        if cxsmiles:
            pos = 0
            if pending_cr:
                if chunk.startswith(b"\n"):
                    pos = 1
                pending_cr = False
                ended = True
            if ended and pos < len(chunk):
                return False
            nl = chunk.find(b"\n", pos)
            cr = chunk.find(b"\r", pos)
            if nl != -1 or cr != -1:
                first_eol = nl if cr == -1 else (cr if nl == -1 else min(nl, cr))
                if chunk[first_eol] == 10:
                    if first_eol + 1 < len(chunk):
                        return False
                    ended = True
                elif first_eol + 1 == len(chunk):
                    pending_cr = True
                elif chunk[first_eol + 1] == 10:
                    if first_eol + 2 < len(chunk):
                        return False
                    ended = True
                else:
                    return False
            continue

        if pending_cr:
            if chunk.startswith(b"\n"):
                chunk = chunk[1:]
            pending_cr = False
            if not chunk:
                continue
        if b"\n" not in chunk and b"\r" not in chunk:
            if not _feed_sdf(chunk, end_of_line=False):
                return False
            continue
        for seg in chunk.splitlines(keepends=True):
            if seg.endswith(b"\r\n"):
                if not _feed_sdf(seg[:-2], end_of_line=True):
                    return False
            elif seg.endswith(b"\n"):
                if not _feed_sdf(seg[:-1], end_of_line=True):
                    return False
            elif seg.endswith(b"\r"):
                if not _feed_sdf(seg[:-1], end_of_line=True):
                    return False
            else:
                if not _feed_sdf(seg, end_of_line=False):
                    return False
        pending_cr = chunk.endswith(b"\r")
    if not cxsmiles and not _feed_sdf(b"", end_of_line=True):
        return False
    return struct.unpack("<Q", digest.digest())[0] == expected_digest


def _scan_source_spans(
    path: Path, *, is_cxsmiles: bool, wanted: set[int] | None = None,
) -> dict[int, tuple[int, int]] | np.ndarray:
    with path.open("rb") as f:
        return _scan_source_spans_file(f, is_cxsmiles=is_cxsmiles, wanted=wanted)


def _parse_source_record(raw: bytes, *, cxsmiles: bool):
    from rdkit import Chem

    if cxsmiles:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith("#") or "\n" in line or "\r" in line:
            return None
        molecule = Chem.MolFromSmiles(line)
        return molecule if molecule is not None and molecule.GetNumConformers() else None
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    if not text.endswith("\n"):
        text += "\n"
    sdf = BytesIO((text + "$$$$\n").encode("utf-8"))
    return next(Chem.ForwardSDMolSupplier(sdf, removeHs=False), None)


class _SourceReader:
    def __init__(self, *, cache_offsets: bool = False) -> None:
        self._cache_offsets = cache_offsets
        self._lock = threading.Lock()
        self._offset_cache: dict[Path, tuple[str, np.ndarray]] = {}
        self._inflight: dict[tuple[Path, str], tuple[threading.Event, list[object]]] = {}

    def read(
        self,
        source_path: Path,
        requests: Sequence[tuple[Path | None, str | None, int, int]],
        *,
        expected_atoms: Mapping[int, int] | None = None,
    ) -> dict[int, object]:
        wanted_records = {rec_idx for _, _, _, rec_idx in requests}
        if not wanted_records:
            return {}
        cxsmiles = _is_cxsmiles(source_path)
        with source_path.open("rb") as f:
            is_gz, stream = _detect_gzip_stream(f)
            if is_gz or stream is not f:
                return _read_source_file(
                    stream, wanted_records, cxsmiles=cxsmiles, is_gz=is_gz, label=source_path
                )
            fp = source_fingerprint_file(f)
            source_id = _archive_id(f.fileno())
            archive_spans: dict[int, tuple[int, int, int]] = {}
            by_archive: dict[tuple[Path, str | None], list[tuple[int, int]]] = defaultdict(list)
            for archive_path, archive_id, conf_idx, rec_idx in requests:
                if archive_path is not None:
                    by_archive[(archive_path, archive_id)].append((conf_idx, rec_idx))

            for (archive_path, expected_archive_id), items in by_archive.items():
                try:
                    with archive_path.open("rb") as af:
                        if expected_archive_id is not None and _archive_id(af.fileno()) != expected_archive_id:
                            continue
                        spans = read_source_spans_file(
                            af, [conf_idx for conf_idx, _ in items], expected_fingerprint=fp
                        )
                except (OSError, ValueError):
                    continue
                if spans is not None:
                    for conf_idx, rec_idx in items:
                        archive_spans[rec_idx] = spans[conf_idx]

            molecules: dict[int, object] = {}
            stale: set[int] = set()
            for rec_idx, (start, end, expected_digest) in sorted(
                archive_spans.items(), key=lambda kv: kv[1][0]
            ):
                span_len = end - start
                if span_len > _DIRECT_SPAN_LIMIT and not _verify_large_span(
                    f, start, span_len, expected_digest, cxsmiles=cxsmiles
                ):
                    stale.add(rec_idx)
                    continue
                f.seek(start)
                raw = f.read(span_len)
                if len(raw) != span_len or record_digest(raw) != expected_digest:
                    stale.add(rec_idx)
                    continue
                mol = _parse_source_record(raw, cxsmiles=cxsmiles)
                if mol is None or (expected_atoms is not None and mol.GetNumHeavyAtoms() != expected_atoms[rec_idx]):
                    stale.add(rec_idx)
                else:
                    molecules[rec_idx] = mol

            fallback = (wanted_records - archive_spans.keys()) | stale
            if fallback:
                fallback_spans = self._fallback_spans(
                    source_path, f, source_id, cxsmiles=cxsmiles, wanted=fallback
                )
                for rec_idx, (start, end) in sorted(fallback_spans.items(), key=lambda kv: kv[1][0]):
                    f.seek(start)
                    raw = f.read(end - start)
                    if len(raw) != end - start:
                        raise ValueError(f"truncated molecule record {rec_idx} in {source_path}")
                    molecules[rec_idx] = _parse_source_record(raw, cxsmiles=cxsmiles)
            return molecules

    def _fallback_spans(
        self, source_path: Path, f: BinaryIO, current_id: str, *, cxsmiles: bool, wanted: set[int],
    ) -> dict[int, tuple[int, int]]:
        if not self._cache_offsets:
            scanned = _scan_source_spans_file(f, is_cxsmiles=cxsmiles, wanted=wanted)
            assert isinstance(scanned, dict)
            out_of_range = sorted(r for r in wanted if r not in scanned)
            if out_of_range:
                raise ValueError(f"missing molecule records in {source_path}: {out_of_range}")
            return scanned

        key = source_path.resolve()
        inflight_key = (key, current_id)
        spans_arr: np.ndarray | None = None
        while spans_arr is None:
            leader = False
            with self._lock:
                entry = self._offset_cache.get(key)
                if entry is not None and entry[0] == current_id:
                    spans_arr = entry[1]
                    break
                inflight = self._inflight.get(inflight_key)
                if inflight is None:
                    event = threading.Event()
                    box: list[object] = []
                    self._inflight[inflight_key] = (event, box)
                    leader = True
            if leader:
                try:
                    scanned_arr = _scan_source_spans_file(f, is_cxsmiles=cxsmiles)
                    assert isinstance(scanned_arr, np.ndarray)
                except BaseException as exc:
                    with self._lock:
                        self._inflight.pop(inflight_key, None)
                        box.append(exc)
                        event.set()
                    raise
                with self._lock:
                    cur_entry = self._offset_cache.get(key)
                    if cur_entry is None:
                        self._offset_cache[key] = (current_id, scanned_arr)
                    elif cur_entry[0] != current_id:
                        try:
                            live_id = _path_archive_id(source_path)
                        except OSError:
                            live_id = None
                        if live_id == current_id:
                            self._offset_cache[key] = (current_id, scanned_arr)
                    self._inflight.pop(inflight_key, None)
                    box.append(scanned_arr)
                    event.set()
                spans_arr = scanned_arr
            else:
                assert inflight is not None
                wait_event, result_box = inflight
                wait_event.wait()
                result = result_box[0]
                if isinstance(result, BaseException):
                    raise result
                assert isinstance(result, np.ndarray)
                spans_arr = result

        out_of_range = sorted(r for r in wanted if r < 0 or r >= len(spans_arr))
        if out_of_range:
            raise ValueError(f"missing molecule records in {source_path}: {out_of_range}")
        return {r: (int(spans_arr[r, 0]), int(spans_arr[r, 1])) for r in wanted}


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


def _aligned_hits(
    hits: list[ScreenHit],
    sources: Sequence[Path],
    *,
    shard_paths: Sequence[Path] | None = None,
    shard_archive_ids: Sequence[str] | None = None,
    reader: _SourceReader | None = None,
) -> Iterator[_AlignedConformer]:
    active_reader = _SourceReader() if reader is None else reader
    requested: dict[Path, list[tuple[Path | None, str | None, int, int]]] = defaultdict(list)
    expected_atoms_by_source: dict[Path, dict[int, int]] = defaultdict(dict)
    for hit in hits:
        archive_path = hit.shard_path
        archive_id = hit._archive_id
        if archive_path is None and shard_paths is not None and hit.shard_index < len(shard_paths):
            archive_path = shard_paths[hit.shard_index]
            if archive_id is None and shard_archive_ids is not None and hit.shard_index < len(shard_archive_ids):
                archive_id = shard_archive_ids[hit.shard_index]
        rec_idx = _hit_record_index(hit)
        src_path = sources[hit.shard_index]
        requested[src_path].append((archive_path, archive_id, hit.conf_index, rec_idx))
        expected_atoms_by_source[src_path][rec_idx] = hit.atom_count
    inputs = {
        source: active_reader.read(source, items, expected_atoms=expected_atoms_by_source[source])
        for source, items in requested.items()
    }

    for rank, hit in enumerate(hits, start=1):
        source = sources[hit.shard_index]
        assert hit.transform is not None
        record_index = _hit_record_index(hit)
        props = {
            "rank": float(rank),
            "score": hit.score,
            "query_index": float(hit.query_index),
            "shard_index": float(hit.shard_index),
            "shape_tanimoto": hit.shape_tanimoto,
            "color_tanimoto": hit.color_tanimoto,
            "tanimoto_combo": hit.combo,
        }
        if hit.clash_overlap is not None:
            props["clash_overlap"] = hit.clash_overlap
        yield _AlignedConformer(
            inputs[source][record_index], hit.mol_index, hit.conf_id, hit.atom_count, hit.name,
            hit.transform, props, source_conf_id=-1,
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

    if _is_archive_query(args.queries):
        queries = _read_queries(args.queries, mmap=not args.no_mmap)
    else:
        force_field, gaussian, _, is_query, _ = inspect_archive_metadata(
            args.database[0], mmap=not args.no_mmap
        )
        if is_query:
            raise ValueError("archive holds a ShapeQuery, not a ShapeSet")
        queries = _read_queries(
            args.queries, mmap=not args.no_mmap, force_field=force_field, gaussian=gaussian,
        )
    hits = screen(
        queries, args.database, top_k=args.top_k, by=args.by, fusion=args.fusion,
        rrf_k=args.rrf_k, per_molecule=not args.per_conformer, opt_param=args.opt_param,
        w_shape=args.w_shape, w_color=args.w_color, starts=args.starts,
        clash_weight=args.clash_weight, color_gradient=args.color_gradient,
        max_preiters=args.max_preiters, max_postiters=args.max_postiters,
        transforms=args.sdf is not None, mmap=not args.no_mmap,
    )
    if args.sdf:
        sources = args.source if len(args.source) > 1 else args.source * len(args.database)
        _write_aligned_conformers(args.sdf, _aligned_hits(hits, sources))
    include_clash = isinstance(queries, ShapeQuery) and queries._gpu_exclusions is not None
    fields = _FIELDS_WITH_CLASH if include_clash else _FIELDS
    rows = [_hit_row(rank, hit, include_clash=include_clash) for rank, hit in enumerate(hits, start=1)]
    if args.parquet:
        _write_parquet(args.parquet, rows, fields)
    if args.csv or not (args.parquet or args.sdf):
        _write_csv(args.csv or "-", rows, fields)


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

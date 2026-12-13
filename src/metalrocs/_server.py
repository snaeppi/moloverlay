from __future__ import annotations

import base64
import json
import math
import sys
import tempfile
import threading
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
from os import PathLike
from pathlib import Path

import numpy as np

from metalrocs import ShapeQuery, ShapeSet
from metalrocs._cli import _SourceReader, _aligned_hits, _hit_row, _path_archive_id
from metalrocs._screen import _archive_id
from metalrocs._color import ColorForceField, _alphas
from metalrocs._overlay import (
    _check_clash_weight,
    _check_combo_weights,
    _check_opt_param,
    _check_ranking_metric,
    _start_mode,
)
from metalrocs._screen import _ShardChangedError, _screen_database
from metalrocs._sdf import _emit_aligned_conformers
from metalrocs._shapeset_io import _MAGIC, inspect_archive_metadata_file

_MAX_BODY = 1024 * 1024
_MAX_QUERIES = 32
_MAX_TOP_K = 1_000
_MAX_ITERS = 1_000
_REQUEST_FIELDS = {
    "sdf", "sq", "exclusions",
    "top_k", "by", "fusion", "rrf_k",
    "opt_param", "w_shape", "w_color",
    "starts", "clash_weight", "color_gradient", "max_preiters", "max_postiters",
    "per_molecule", "transforms", "aligned_sdf",
}


class _ServiceUnavailable(Exception):
    pass


def _run_screen(queries, database, *, expected_archive_ids: Sequence[str] | None = None, **options):
    return _screen_database(queries, database, expected_archive_ids=expected_archive_ids, **options)


def _inspect_shards(
    paths: Sequence[Path], *, mmap: bool,
) -> tuple[list[str], int, ColorForceField | None, str]:
    ids: list[str] = []
    metas = []
    for p in paths:
        with p.open("rb") as f:
            ids.append(_archive_id(f.fileno()))
            metas.append(inspect_archive_metadata_file(f, p, mmap=mmap))
    if any(has_exclusions for _, _, _, has_exclusions, _ in metas):
        raise ValueError("cannot serve a ShapeQuery archive")
    if mmap and any(not is_binary for _, _, _, _, is_binary in metas):
        raise ValueError("mmap requires aligned .mrocs archives")
    first_ff, first_gauss, _, _, _ = metas[0]
    if any(ff != first_ff or gauss != first_gauss for ff, gauss, _, _, _ in metas[1:]):
        raise ValueError("all served shards must share a force field and Gaussian mode")
    conformers = sum(count for _, _, count, _, _ in metas)
    return ids, conformers, first_ff, first_gauss


class _ScreenServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        database: ShapeSet | Sequence[Path],
        source: Path | Sequence[Path] | None = None,
        *,
        mmap: bool = True,
        shard_paths: Sequence[Path] | None = None,
        shard_archive_ids: Sequence[str] | None = None,
    ):
        self._gpu_lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self.source_reader = _SourceReader(cache_offsets=True)
        self.mmap = mmap
        if isinstance(database, ShapeSet):
            self.database: ShapeSet | list[Path] = database
            self._shard_ids: list[str] = []
            self.conformers = len(database)
            self.force_field = database.force_field
            self.gaussian = database.gaussian
            self.shard_paths = list(shard_paths) if shard_paths is not None else []
            self.shard_archive_ids = list(shard_archive_ids) if shard_archive_ids is not None else []
            shard_count = 1
        else:
            paths = [Path(p) for p in database]
            if not paths:
                raise ValueError("serve requires at least one archive")
            ids, conformers, first_ff, first_gauss = _inspect_shards(paths, mmap=mmap)
            self.database = paths
            self._shard_ids = ids
            self.conformers = conformers
            self.force_field = first_ff
            self.gaussian = first_gauss
            self.shard_paths = paths
            self.shard_archive_ids = []
            shard_count = len(paths)

        if source is None:
            self.sources: list[Path] = []
        elif isinstance(source, (str, PathLike)):
            self.sources = [Path(source)] * shard_count
        else:
            src_list = [Path(s) for s in source]
            if not src_list:
                self.sources = []
            elif len(src_list) == 1:
                self.sources = src_list * shard_count
            elif len(src_list) == shard_count:
                self.sources = src_list
            else:
                raise ValueError("supply one --source for all shards or one per archive")
        super().__init__(address, _Handler)

    def _refresh_metadata_snapshot(
        self, *, force: bool = False
    ) -> tuple[int, ColorForceField | None, str, list[str]]:
        if isinstance(self.database, ShapeSet):
            return self.conformers, self.force_field, self.gaussian, []
        with self._meta_lock:
            current_ids = [_path_archive_id(p) for p in self.database]
            if force or current_ids != self._shard_ids:
                ids, conformers, force_field, gaussian = _inspect_shards(self.database, mmap=self.mmap)
                self._shard_ids = ids
                self.conformers = conformers
                self.force_field = force_field
                self.gaussian = gaussian
            return self.conformers, self.force_field, self.gaussian, list(self._shard_ids)

    def refresh_metadata(self, *, force: bool = False) -> tuple[int, ColorForceField | None, str]:
        conformers, force_field, gaussian, _ = self._refresh_metadata_snapshot(force=force)
        return conformers, force_field, gaussian

    @property
    def source(self) -> Path | None:
        return self.sources[0] if self.sources else None


class _Handler(BaseHTTPRequestHandler):
    server: _ScreenServer
    timeout = 10

    def do_GET(self) -> None:
        if self.path == "/health":
            try:
                conformers, _, _ = self.server.refresh_metadata()
            except (OSError, ValueError) as exc:
                self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return
            self._json(HTTPStatus.OK, {"conformers": conformers})
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})

    def do_POST(self) -> None:
        if self.path != "/screen":
            self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 1:
                raise ValueError("Content-Length must be positive")
            if size > _MAX_BODY:
                self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request exceeds 1 MiB"})
                return
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("incomplete request body")
            try:
                request = json.loads(body)
            except RecursionError as exc:
                raise ValueError("JSON request is nested too deeply") from exc
            kind, payload, exclusions, options = _screen_request(request)
            aligned_sdf = options.pop("aligned_sdf", False)
            if aligned_sdf and not self.server.sources:
                raise ValueError("aligned_sdf requires the server to be started with --source")
            transforms = options.get("transforms", False)
            options["transforms"] = aligned_sdf or transforms

            if kind == "sdf":
                molecules = _parse_sdf_molecules(payload)
                if exclusions is not None and len(molecules) != 1:
                    raise ValueError("exclusions require a single query molecule")
            else:
                molecules = []
            with self.server._gpu_lock:
                queries, hits = self._screen_locked(kind, payload, molecules, exclusions, options)

            include_clash = isinstance(queries, ShapeQuery) and queries._gpu_exclusions is not None
            rows = []
            for rank, hit in enumerate(hits, start=1):
                row = _hit_row(rank, hit, include_clash=include_clash)
                if transforms and hit.transform is not None:
                    row["transform"] = hit.transform.tolist()
                rows.append(row)
        except _ServiceUnavailable as exc:
            self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
            return
        except (ValueError, TypeError, OverflowError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except (OSError, RuntimeError) as exc:
            self.log_error("screening failed: %s", exc)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "screening failed"})
            return
        try:
            response: dict[str, object] = {"hits": rows}
            if aligned_sdf:
                output = StringIO()
                _emit_aligned_conformers(
                    output,
                    _aligned_hits(
                        hits,
                        self.server.sources,
                        shard_paths=self.server.shard_paths,
                        shard_archive_ids=self.server.shard_archive_ids,
                        reader=self.server.source_reader,
                    ),
                )
                response["aligned_sdf"] = output.getvalue()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.log_error("could not export hits: %s", exc)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "screening failed"})
            return
        try:
            self._json(HTTPStatus.OK, response)
        except (TypeError, ValueError) as exc:
            self.log_error("could not encode hits: %s", exc)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "screening failed"})

    def _screen_locked(
        self,
        kind: str,
        payload: object,
        molecules: list,
        exclusions: np.ndarray | None,
        options: dict,
    ) -> tuple[ShapeSet | ShapeQuery, list]:
        if isinstance(self.server.database, ShapeSet):
            if kind == "sdf":
                shape_queries = ShapeSet.from_rdkit(
                    molecules, force_field=self.server.force_field, gaussian=self.server.gaussian,
                )
                queries: ShapeSet | ShapeQuery = (
                    ShapeQuery(shape_queries, exclusions) if exclusions is not None else shape_queries
                )
            else:
                assert isinstance(payload, (bytes, bytearray))
                queries = _load_sq_bytes(bytes(payload))
                _check_clash_weight(options.get("clash_weight", 0.0), queries._gpu_exclusions)
                if queries.shape.gaussian != self.server.gaussian:
                    raise ValueError("Gaussian modes must match")
                if queries.shape.force_field != self.server.force_field:
                    raise ValueError("color force fields must match")
            return queries, _run_screen(queries, self.server.database, mmap=self.server.mmap, **options)

        sq_queries: ShapeQuery | None = None
        if kind == "sq":
            assert isinstance(payload, (bytes, bytearray))
            sq_queries = _load_sq_bytes(bytes(payload))
            _check_clash_weight(options.get("clash_weight", 0.0), sq_queries._gpu_exclusions)

        for attempt in range(2):
            try:
                _, force_field, gaussian, before_ids = self.server._refresh_metadata_snapshot(
                    force=attempt > 0
                )
            except (OSError, ValueError) as exc:
                raise _ServiceUnavailable(str(exc)) from exc
            if kind == "sdf":
                shape_queries = ShapeSet.from_rdkit(
                    molecules, force_field=force_field, gaussian=gaussian,
                )
                queries = ShapeQuery(shape_queries, exclusions) if exclusions is not None else shape_queries
            else:
                assert sq_queries is not None
                if sq_queries.shape.gaussian != gaussian or sq_queries.shape.force_field != force_field:
                    if attempt == 0:
                        try:
                            _, new_ff, new_gaussian, _ = self.server._refresh_metadata_snapshot(force=True)
                        except (OSError, ValueError) as meta_exc:
                            raise _ServiceUnavailable(str(meta_exc)) from meta_exc
                        if (new_ff, new_gaussian) != (force_field, gaussian):
                            continue
                    if sq_queries.shape.gaussian != gaussian:
                        raise ValueError("Gaussian modes must match")
                    raise ValueError("color force fields must match")
                queries = sq_queries
            try:
                hits = _run_screen(
                    queries,
                    self.server.database,
                    mmap=self.server.mmap,
                    expected_archive_ids=before_ids,
                    **options,
                )
                after_ids = [_path_archive_id(p) for p in self.server.database]
            except (OSError, ValueError) as exc:
                try:
                    _, new_ff, new_gaussian, new_ids = self.server._refresh_metadata_snapshot(force=True)
                except (OSError, ValueError) as meta_exc:
                    raise _ServiceUnavailable(str(meta_exc)) from meta_exc
                if attempt == 0 and (
                    isinstance(exc, _ShardChangedError)
                    or new_ids != before_ids
                    or (new_ff, new_gaussian) != (force_field, gaussian)
                ) and (
                    kind == "sdf"
                    or (sq_queries is not None and sq_queries.shape.gaussian == new_gaussian and sq_queries.shape.force_field == new_ff)
                ):
                    continue
                if kind == "sq":
                    assert sq_queries is not None
                    if sq_queries.shape.gaussian != new_gaussian:
                        raise ValueError("Gaussian modes must match") from exc
                    if sq_queries.shape.force_field != new_ff:
                        raise ValueError("color force fields must match") from exc
                raise _ServiceUnavailable(str(exc)) from exc
            changed = after_ids != before_ids or any(
                hit._archive_id is not None and hit._archive_id != before_ids[hit.shard_index]
                for hit in hits
            )
            if changed:
                try:
                    _, new_ff, new_gaussian, _ = self.server._refresh_metadata_snapshot(force=True)
                except (OSError, ValueError) as meta_exc:
                    raise _ServiceUnavailable(str(meta_exc)) from meta_exc
                if kind == "sq":
                    assert sq_queries is not None
                    if sq_queries.shape.gaussian != new_gaussian:
                        raise ValueError("Gaussian modes must match")
                    if sq_queries.shape.force_field != new_ff:
                        raise ValueError("color force fields must match")
                if attempt == 0:
                    continue
                raise _ServiceUnavailable("served shards changed during screening")
            return queries, hits
        raise AssertionError("unreachable")

    def _json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _screen_request(request: object) -> tuple[str, object, np.ndarray | None, dict]:
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object")
    unknown = request.keys() - _REQUEST_FIELDS
    if unknown:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
    has_sdf = "sdf" in request
    has_sq = "sq" in request
    if has_sdf == has_sq:
        raise ValueError("supply either sdf or sq")
    if has_sdf:
        sdf = request.get("sdf")
        if not isinstance(sdf, str) or not sdf.strip():
            raise ValueError("sdf must contain 3D SDF records")
        kind = "sdf"
        payload: object = sdf
    else:
        if "exclusions" in request:
            raise ValueError("exclusions cannot be combined with sq")
        sq_text = request.get("sq")
        if not isinstance(sq_text, str) or not sq_text.strip():
            raise ValueError("sq must be a base64-encoded .sq archive")
        try:
            payload = base64.b64decode("".join(sq_text.split()).encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError) as exc:
            raise ValueError("sq must be valid base64-encoded .sq data") from exc
        if not payload.startswith(_MAGIC):
            raise ValueError("sq must be an aligned binary .sq archive")
        kind = "sq"

    exclusions = _parse_exclusions(request["exclusions"]) if "exclusions" in request else None
    options = {k: v for k, v in request.items() if k not in ("sdf", "sq", "exclusions")}

    top_k = options.get("top_k", 100)
    if type(top_k) is not int or not 1 <= top_k <= _MAX_TOP_K:
        raise ValueError(f"top_k must be an integer in [1, {_MAX_TOP_K}]")
    _check_ranking_metric(options.get("by", "combo"))
    if options.get("fusion", "max") not in ("max", "mean", "rrf"):
        raise ValueError("fusion must be max, mean, or rrf")
    rrf_k = options.get("rrf_k", 60)
    if type(rrf_k) is not int or rrf_k < 1:
        raise ValueError("rrf_k must be a positive integer")
    try:
        rrf_float = float(rrf_k)
    except OverflowError as exc:
        raise ValueError("rrf_k must be a finite positive integer") from exc
    if not math.isfinite(rrf_float):
        raise ValueError("rrf_k must be a finite positive integer")
    _check_opt_param(options.get("opt_param", 1.0))
    _check_combo_weights(options.get("w_shape", 1.0), options.get("w_color", 1.0))
    starts = options.get("starts", "inertial")
    if not isinstance(starts, str):
        raise ValueError("starts must be a string")
    _start_mode(starts)
    clash_weight = options.get("clash_weight", 0.0)
    _check_clash_weight(
        clash_weight,
        np.empty((1, 8), dtype=np.float32) if (has_sq or exclusions is not None) else None,
    )
    for name in ("max_preiters", "max_postiters"):
        value = options.get(name, 10 if name == "max_preiters" else 30)
        if type(value) is not int or not 0 <= value <= _MAX_ITERS:
            raise ValueError(f"{name} must be an integer in [0, {_MAX_ITERS}]")
    for flag in ("color_gradient", "per_molecule", "transforms", "aligned_sdf"):
        if flag in options and type(options[flag]) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    return kind, payload, exclusions, options


def _parse_exclusions(raw: object) -> np.ndarray | None:
    if not isinstance(raw, list):
        raise ValueError("exclusions must be a list of [x, y, z, radius, weight] rows")
    if not raw:
        return None
    for row in raw:
        if not isinstance(row, list) or len(row) != 5:
            raise ValueError("each exclusion row must have 5 numbers: [x, y, z, radius, weight]")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in row):
            raise ValueError("exclusion values must be finite real numbers")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except OverflowError as exc:
        raise ValueError("exclusion values must be finite real numbers") from exc
    if not np.isfinite(arr).all():
        raise ValueError("exclusions must be finite")
    _alphas(arr[:, 3], "exclusion radii")
    if np.any(arr[:, 4] < 0):
        raise ValueError("exclusion weights must be nonnegative")
    return arr


def _parse_sdf_molecules(sdf: str) -> list:
    from rdkit import Chem

    with BytesIO(sdf.encode("utf-8")) as source:
        molecules = []
        for molecule in Chem.ForwardSDMolSupplier(source, removeHs=False):
            if len(molecules) >= _MAX_QUERIES:
                raise ValueError(f"supply at most {_MAX_QUERIES} query records")
            if molecule is None or not molecule.GetNumConformers() or not molecule.GetConformer().Is3D():
                raise ValueError("each query record must be a valid molecule with 3D coordinates")
            molecules.append(molecule)
    if not molecules:
        raise ValueError("sdf must contain at least one query molecule")
    return molecules


def _load_sq_bytes(raw: bytes) -> ShapeQuery:
    if not raw.startswith(_MAGIC):
        raise ValueError("sq must be an aligned binary .sq archive")
    with tempfile.TemporaryFile() as tmp:
        tmp.write(raw)
        tmp.seek(0)
        return ShapeQuery._load_file(tmp, mmap=False)


def serve(
    path: Path | Sequence[Path],
    host: str,
    port: int,
    *,
    mmap: bool,
    source: Path | Sequence[Path] | None = None,
) -> None:
    from rdkit import Chem  # Ensure SDF requests can be parsed before listening.

    paths = [Path(path)] if isinstance(path, (str, PathLike)) else [Path(p) for p in path]
    if not paths:
        raise ValueError("serve requires at least one archive")
    if source is None:
        sources: list[Path] = []
    elif isinstance(source, (str, PathLike)):
        sources = [Path(source)]
    else:
        sources = [Path(s) for s in source]
    if sources and len(sources) not in (1, len(paths)):
        raise ValueError("supply one --source for all shards or one per archive")
    for unique_source in dict.fromkeys(sources):
        with unique_source.open("rb"):
            pass
    shard_paths: list[Path] | None = None
    shard_archive_ids: list[str] | None = None
    if len(paths) == 1:
        shard_paths = paths
        with paths[0].open("rb") as archive_file:
            shard_archive_ids = [_archive_id(archive_file.fileno())]
            database: ShapeSet | list[Path] = ShapeSet._load_file(archive_file, mmap=mmap)
    else:
        database = paths
    with _ScreenServer(
        (host, port), database, sources, mmap=mmap,
        shard_paths=shard_paths, shard_archive_ids=shard_archive_ids,
    ) as server:
        print(f"metalrocs listening on http://{host}:{server.server_port}", file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

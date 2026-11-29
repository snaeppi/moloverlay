from __future__ import annotations

import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO, StringIO
from pathlib import Path

from metalrocs import ShapeSet, screen
from metalrocs._cli import _aligned_hits, _hit_row
from metalrocs._overlay import _check_opt_param, _check_ranking_metric
from metalrocs._sdf import _emit_aligned_conformers

_MAX_BODY = 1024 * 1024
_MAX_QUERIES = 32
_MAX_TOP_K = 1_000


class _ScreenServer(HTTPServer):
    def __init__(self, address: tuple[str, int], database: ShapeSet, source: Path | None = None):
        self.database = database
        self.source = source
        super().__init__(address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    server: _ScreenServer
    timeout = 10

    def do_GET(self) -> None:
        if self.path == "/health":
            self._json(HTTPStatus.OK, {"conformers": len(self.server.database)})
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
            sdf, options = _screen_request(request)
            aligned_sdf = options.pop("aligned_sdf", False)
            source = self.server.source
            if aligned_sdf and source is None:
                raise ValueError("aligned_sdf requires the server to be started with --source")
            transforms = options.get("transforms", False)
            options["transforms"] = aligned_sdf or transforms
            queries = _parse_queries(sdf, self.server.database)
            hits = screen(queries, self.server.database, **options)
            rows = []
            for rank, hit in enumerate(hits, start=1):
                row = _hit_row(rank, hit)
                if transforms and hit.transform is not None:
                    row["transform"] = hit.transform.tolist()
                rows.append(row)
        except (ValueError, TypeError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except (OSError, RuntimeError) as exc:
            self.log_error("screening failed: %s", exc)
            self._json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "screening failed"})
            return
        try:
            response = {"hits": rows}
            if aligned_sdf:
                assert source is not None
                output = StringIO()
                _emit_aligned_conformers(output, _aligned_hits(hits, [source]))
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

    def _json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _screen_request(request: object) -> tuple[str, dict]:
    if not isinstance(request, dict):
        raise ValueError("expected a JSON object")
    unknown = request.keys() - {
        "sdf", "top_k", "by", "fusion", "opt_param", "per_molecule", "transforms", "aligned_sdf",
    }
    if unknown:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
    sdf = request.get("sdf")
    if not isinstance(sdf, str) or not sdf.strip():
        raise ValueError("sdf must contain 3D SDF records")
    options = {key: value for key, value in request.items() if key != "sdf"}
    top_k = options.get("top_k", 100)
    if type(top_k) is not int or not 1 <= top_k <= _MAX_TOP_K:
        raise ValueError(f"top_k must be an integer in [1, {_MAX_TOP_K}]")
    _check_ranking_metric(options.get("by", "combo"))
    if options.get("fusion", "max") not in ("max", "mean", "rrf"):
        raise ValueError("fusion must be max, mean, or rrf")
    _check_opt_param(options.get("opt_param", 1.0))
    for flag in ("per_molecule", "transforms", "aligned_sdf"):
        if flag in options and type(options[flag]) is not bool:
            raise ValueError(f"{flag} must be a boolean")
    return sdf, options


def _parse_queries(sdf: str, database: ShapeSet) -> ShapeSet:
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
    return ShapeSet.from_rdkit(molecules, force_field=database.force_field, gaussian=database.gaussian)


def serve(path: Path, host: str, port: int, *, mmap: bool, source: Path | None = None) -> None:
    from rdkit import Chem  # Ensure SDF requests can be parsed before listening.

    if source is not None:
        with source.open("rb"):
            pass
    database = ShapeSet.load(path, mmap=mmap)
    with _ScreenServer((host, port), database, source) as server:
        print(f"metalrocs listening on http://{host}:{server.server_port}", file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass

from __future__ import annotations

import hashlib
import json
import lzma
import os
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from math import prod
from mmap import ACCESS_READ, mmap as map_file
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np

from metalrocs import _core
from metalrocs._color import MAX_FEATURE_TYPE, ColorForceField, _alphas

_LEGACY_MAGIC = np.frombuffer(b"MROCS001", dtype=np.uint8)
_MAGIC = b"MROCSBIN"
_VERSION = 1
_PAGE = 16 * 1024
_HEADER = struct.Struct("<8sII")
_SECTION = struct.Struct("<IIQQ")
_SKIPPABLE = 1 << 31
_SOURCE_SPANS_ID = _SKIPPABLE | 0x10
_SOURCE_META_ID = _SKIPPABLE | 0x11
_ARRAYS = {
    1: ("atoms", np.dtype("<f4"), (4,)),
    2: ("offsets", np.dtype("<u4"), ()),
    3: ("self_overlap", np.dtype("<f4"), ()),
    4: ("features", np.dtype("<f4"), (4,)),
    5: ("feature_offsets", np.dtype("<u4"), ()),
    6: ("self_color", np.dtype("<f4"), ()),
    7: ("frame", np.dtype("<f4"), (4, 4)),
    8: ("mol_index", np.dtype("<i4"), ()),
    9: ("conf_id", np.dtype("<i4"), ()),
    10: ("degenerate_axes", np.dtype("?"), ()),
    11: ("force_field", np.dtype("u1"), ()),
    12: ("atom_weights", np.dtype("<f4"), ()),
    14: ("feature_weights", np.dtype("<f4"), ()),
    15: ("feature_radii", np.dtype("<f4"), ()),
    16: ("gaussian", np.dtype("u1"), ()),
    17: ("exclusions", np.dtype("<f8"), (5,)),
    _SKIPPABLE | 1: ("molecule_names", np.dtype("u1"), ()),
    18: ("record_index", np.dtype("<i8"), ()),
    _SKIPPABLE | 0x13: ("source_id", np.dtype("u1"), ()),
}
REQUIRED_ARRAYS = frozenset(_ARRAYS[kind][0] for kind in range(1, 11))


def _align(size: int) -> int:
    return (size + _PAGE - 1) // _PAGE * _PAGE


def save_archive(
    path: Path,
    arrays: dict[str, np.ndarray],
    *,
    extra_sections: Sequence[tuple[int, np.ndarray]] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".metalrocs-", suffix=".tmp", delete=False
        ) as f:
            tmp_path = Path(f.name)
            if path.suffix == ".npz":
                if "record_index" in arrays:
                    version = 3
                elif any(11 <= kind < _SKIPPABLE and name in arrays for kind, (name, _, _) in _ARRAYS.items()):
                    version = 2
                else:
                    version = 1
                np.savez(
                    f, format_magic=_LEGACY_MAGIC,
                    format_version=np.array([version], dtype=np.uint32), **arrays,
                )
            else:
                _write_binary(f, arrays, extra_sections=extra_sections)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_binary(
    f: BinaryIO,
    arrays: dict[str, np.ndarray],
    *,
    extra_sections: Sequence[tuple[int, np.ndarray]] = (),
) -> None:
    sections = [
        (kind, np.ascontiguousarray(arrays[name], dtype=dtype))
        for kind, (name, dtype, _) in _ARRAYS.items()
        if name in arrays
    ]
    seen_kinds = {kind for kind, _ in sections}
    for kind, array in extra_sections:
        if not (kind & _SKIPPABLE) or kind in _ARRAYS or kind in seen_kinds:
            raise ValueError(f"invalid extra archive section id {kind:#x}")
        seen_kinds.add(kind)
        sections.append((kind, np.ascontiguousarray(array)))
    f.write(_HEADER.pack(_MAGIC, _VERSION, len(sections)))
    pos = _PAGE
    for kind, array in sections:
        f.write(_SECTION.pack(kind, 0, pos, array.nbytes))
        pos += _align(array.nbytes)
    pos = _PAGE
    for _, array in sections:
        f.seek(pos)
        array.tofile(f)
        pos += _align(array.nbytes)
    f.truncate(pos)


def _npz_array(archive, name: str) -> np.ndarray:
    value = archive[name]
    if not isinstance(value, np.ndarray):
        raise ValueError(f"archive field {name} is not a NumPy array")
    return value


def load_archive(f: BinaryIO, *, mmap: bool) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    magic = f.read(len(_MAGIC))
    f.seek(0)
    if magic == _MAGIC:
        return _read_binary(f, mmap=mmap)
    if not zipfile.is_zipfile(f):
        raise ValueError(f"corrupt ShapeSet archive: {f.name}")
    if mmap:
        raise ValueError("mmap requires an aligned .mrocs archive")
    f.seek(0)
    try:
        with np.load(f, allow_pickle=False) as archive:
            missing = {"format_magic", "format_version"} - set(archive.files)
            if missing:
                raise ValueError(f"ShapeSet archive missing fields: {sorted(missing)}")
            magic = _npz_array(archive, "format_magic")
            if magic.dtype != np.uint8 or not np.array_equal(magic, _LEGACY_MAGIC):
                raise ValueError("invalid ShapeSet archive magic")
            version = _npz_array(archive, "format_version")
            if (
                version.shape != (1,)
                or not np.issubdtype(version.dtype, np.integer)
                or int(version[0]) not in (1, 2, 3)
            ):
                raise ValueError(f"unsupported ShapeSet archive version: {version!r}")
            if int(version[0]) == 3 and "record_index" not in archive.files:
                raise ValueError("ShapeSet archive missing fields: ['record_index']")
            return {
                name: _npz_array(archive, name)
                for name, _, _ in _ARRAYS.values()
                if name in archive.files
            }, {}
    except (zipfile.BadZipFile, EOFError, zlib.error, lzma.LZMAError, NotImplementedError, RuntimeError, struct.error) as exc:
        raise ValueError(f"corrupt ShapeSet archive: {f.name}") from exc


def encode_names(names: Mapping[int, str]) -> np.ndarray:
    payload = json.dumps(sorted(names.items()), separators=(",", ":")).encode("utf-8")
    return np.frombuffer(payload, dtype=np.uint8)


def decode_names(array: np.ndarray) -> dict[int, str]:
    if array.dtype != np.uint8 or array.ndim != 1:
        raise ValueError("molecule_names section must be a 1D byte array")
    try:
        entries = json.loads(array.tobytes().decode("utf-8"))
        if not isinstance(entries, list):
            raise ValueError("expected a list of molecule names")
        names = {}
        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError("expected a [mol_index, name] pair")
            index, name = entry
            if type(index) is not int or index in names or not isinstance(name, str):
                raise ValueError("invalid or duplicate molecule name entry")
            names[index] = name
        return names
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid molecule_names section") from exc


def read_binary_directory(
    f: BinaryIO, *, include_unknown_skippable: bool = False,
) -> dict[int, tuple[int, int]]:
    header = f.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise ValueError("truncated ShapeSet header")
    magic, version, count = _HEADER.unpack(header)
    if magic != _MAGIC:
        raise ValueError("invalid ShapeSet magic")
    if version != _VERSION:
        raise ValueError(f"unsupported ShapeSet format version: {version}")
    if count > (_PAGE - _HEADER.size) // _SECTION.size:
        raise ValueError("ShapeSet section directory exceeds header page")
    size = os.fstat(f.fileno()).st_size
    if size < _PAGE or size % _PAGE:
        raise ValueError("ShapeSet file size must be a multiple of 16 KB")

    seen: set[int] = set()
    entries: dict[int, tuple[int, int]] = {}
    end = _PAGE
    directory = f.read(count * _SECTION.size)
    if len(directory) != count * _SECTION.size:
        raise ValueError("truncated ShapeSet section directory")
    for kind, reserved, offset, length in _SECTION.iter_unpack(directory):
        if kind in seen or reserved or offset < end or offset % _PAGE or offset + length > size:
            raise ValueError("invalid ShapeSet section directory")
        seen.add(kind)
        end = offset + _align(length)
        if kind not in _ARRAYS:
            if kind & _SKIPPABLE:
                if include_unknown_skippable:
                    entries[kind] = (offset, length)
                continue
            raise ValueError(f"unknown required ShapeSet section {kind}")
        name, dtype, tail = _ARRAYS[kind]
        row_size = dtype.itemsize * prod(tail)
        if length % row_size:
            raise ValueError(f"invalid ShapeSet section size for {name}")
        entries[kind] = (offset, length)
    return entries


def _as_int_array(value: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be a 1D integer array")
    return arr


def _as_uint32_offsets(
    value: np.ndarray,
    name: str,
    expected_len: int | None,
    expected_end: int,
    *,
    strictly_increasing: bool,
    copy: bool = True,
) -> np.ndarray:
    arr = _as_int_array(value, name)
    snap = arr.copy() if copy else arr
    if len(snap) < 2 or (expected_len is not None and len(snap) != expected_len):
        raise ValueError(f"{name} has invalid length {len(snap)}")
    if snap.min() < 0 or snap.max() > np.iinfo(np.uint32).max:
        raise ValueError(f"{name} values out of uint32 range")
    out = np.ascontiguousarray(snap, dtype=np.uint32)
    if int(out[0]) != 0 or int(out[-1]) != expected_end:
        raise ValueError(f"{name} must start at 0 and end at {expected_end}")
    if strictly_increasing:
        ok = np.all(out[1:] > out[:-1])
    else:
        ok = np.all(out[1:] >= out[:-1])
    if not ok:
        raise ValueError(f"{name} has invalid monotonic order")
    return out


def _checked_archive_array(
    arr: np.ndarray,
    name: str,
    dtype: type,
    tail_shape: tuple[int, ...] = (),
    length: int | None = None,
) -> np.ndarray:
    if arr.dtype != dtype:
        raise ValueError(f"archive field {name} has dtype {arr.dtype}, expected {dtype}")
    if arr.ndim != 1 + len(tail_shape) or arr.shape[1:] != tail_shape:
        raise ValueError(f"archive field {name} has shape {arr.shape}")
    if length is not None and arr.shape[0] != length:
        raise ValueError(f"archive field {name} has length {arr.shape[0]}, expected {length}")
    out = np.ascontiguousarray(arr)
    if np.issubdtype(dtype, np.floating) and not np.isfinite(out).all():
        raise ValueError(f"archive field {name} contains non-finite values")
    if dtype is np.bool_ and np.any(out.view(np.uint8) > 1):
        raise ValueError(f"archive field {name} contains invalid boolean bytes")
    return out


def _archive_optional(archive: dict[str, np.ndarray], key: str, length: int) -> np.ndarray | None:
    if key not in archive:
        return None
    return _checked_archive_array(archive[key], key, np.float32, length=length)


def validate_archive_arrays(archive: dict[str, np.ndarray]) -> dict[str, object]:
    missing = REQUIRED_ARRAYS - archive.keys()
    if missing:
        raise ValueError(f"ShapeSet archive missing fields: {sorted(missing)}")

    max_buf = _core._max_buffer_length()
    for name in ("atoms", "offsets", "feature_offsets", "atom_weights"):
        if name in archive and archive[name].nbytes > max_buf:
            raise ValueError("archive buffer exceeds Metal maxBufferLength")
    if max(archive["features"].nbytes, 16) > max_buf:
        raise ValueError("archive buffer exceeds Metal maxBufferLength")
    raw_offsets = archive["offsets"]
    if raw_offsets.ndim == 1 and raw_offsets.shape[0] > 1 and (raw_offsets.shape[0] - 1) * 64 > max_buf:
        raise ValueError("archive buffer exceeds Metal maxBufferLength")

    atoms = _checked_archive_array(archive["atoms"], "atoms", np.float32, (4,))
    if not np.all((atoms[:, 3] >= 1e-12) & (atoms[:, 3] <= 1e12)):
        raise ValueError("invalid atom alpha values in ShapeSet archive")
    features = _checked_archive_array(archive["features"], "features", np.float32, (4,))
    if len(features):
        ft = features[:, 3]
        if np.any((ft < 1.0) | (ft > MAX_FEATURE_TYPE) | (np.floor(ft) != ft)):
            raise ValueError("archive feature type must be an integer in [1, 31]")
    offsets = _as_uint32_offsets(
        archive["offsets"], "offsets", None, len(atoms), strictly_increasing=True, copy=False
    )
    n_confs = len(offsets) - 1
    feature_offsets = _as_uint32_offsets(
        archive["feature_offsets"], "feature_offsets", n_confs + 1, len(features),
        strictly_increasing=False, copy=False,
    )
    if (
        n_confs * 64 > max_buf
        or ("force_field" in archive and 33 * 32 * 4 > max_buf)
        or (("feature_weights" in archive or "feature_radii" in archive) and max(len(features) * 8, 16) > max_buf)
    ):
        raise ValueError("archive buffer exceeds Metal maxBufferLength")
    self_overlap = _checked_archive_array(
        archive["self_overlap"], "self_overlap", np.float32, length=n_confs
    )
    if not np.all(self_overlap > 0.0):
        raise ValueError("archive field self_overlap must be positive")
    self_color = _checked_archive_array(
        archive["self_color"], "self_color", np.float32, length=n_confs
    )
    if not np.all(self_color >= 0.0):
        raise ValueError("archive field self_color must be non-negative")
    frame = _checked_archive_array(archive["frame"], "frame", np.float32, (4, 4), n_confs)
    mol_index = _checked_archive_array(
        archive["mol_index"], "mol_index", np.int32, length=n_confs
    )
    conf_id = _checked_archive_array(archive["conf_id"], "conf_id", np.int32, length=n_confs)
    degenerate_axes = _checked_archive_array(
        archive["degenerate_axes"], "degenerate_axes", np.bool_, length=n_confs
    )
    names = decode_names(archive["molecule_names"]) if "molecule_names" in archive else {}
    if names:
        indices = set(np.unique(mol_index))
        for index in names:
            if index not in indices:
                raise ValueError(f"molecule_names contains unknown mol_index {index!r}")
    gaussian: Literal["pubchem", "exact"] = "pubchem"
    if "gaussian" in archive:
        mode = _checked_archive_array(archive["gaussian"], "gaussian", np.uint8, length=1)
        if mode[0] != 1:
            raise ValueError("unknown archive Gaussian mode")
        gaussian = "exact"

    force_field = ColorForceField._decode(archive["force_field"]) if "force_field" in archive else None
    if force_field is not None and np.any(features[:, 3] > len(force_field.names)):
        raise ValueError("archive feature type exceeds its color force field")
    atom_weights = _archive_optional(archive, "atom_weights", len(atoms))
    if atom_weights is not None and np.any(atom_weights < 0):
        raise ValueError("archive atom_weights must be nonnegative")
    feature_weights = _archive_optional(archive, "feature_weights", len(features))
    if feature_weights is not None and np.any(feature_weights < 0):
        raise ValueError("feature_weights must be nonnegative")
    feature_radii = _archive_optional(archive, "feature_radii", len(features))
    if feature_radii is not None:
        _alphas(feature_radii, "feature_radii")
    record_index = (
        _checked_archive_array(archive["record_index"], "record_index", np.int64, length=n_confs)
        if "record_index" in archive
        else None
    )
    if record_index is not None and np.any(record_index < -1):
        raise ValueError("record_index must be a 1D int64 array with values >= -1")
    source_id = (
        _checked_archive_array(archive["source_id"], "source_id", np.uint8, length=16)
        if "source_id" in archive
        else None
    )
    return {
        "atoms": atoms,
        "offsets": offsets,
        "n_confs": n_confs,
        "features": features,
        "feature_offsets": feature_offsets,
        "self_overlap": self_overlap,
        "self_color": self_color,
        "frame": frame,
        "mol_index": mol_index,
        "conf_id": conf_id,
        "degenerate_axes": degenerate_axes,
        "names": names,
        "gaussian": gaussian,
        "force_field": force_field,
        "atom_weights": atom_weights,
        "feature_weights": feature_weights,
        "feature_radii": feature_radii,
        "record_index": record_index,
        "source_id": source_id,
    }


def inspect_archive_metadata_file(
    f: BinaryIO,
    path: Path,
    *,
    mmap: bool = True,
) -> tuple[ColorForceField | None, Literal["pubchem", "exact"], int, bool, bool]:
    f.seek(0)
    magic = f.read(len(_MAGIC))
    f.seek(0)
    is_binary = magic == _MAGIC
    archive: dict[str, np.ndarray] = {}
    validated: dict[str, object] = {}
    try:
        archive, _ = load_archive(f, mmap=mmap and is_binary)
        validated = validate_archive_arrays(archive)
        has_exclusions = "exclusions" in archive
        if has_exclusions:
            _checked_archive_array(archive["exclusions"], "exclusions", np.float64, (5,))
        return (
            validated["force_field"],
            validated["gaussian"],
            int(validated["n_confs"]),
            has_exclusions,
            is_binary,
        )
    finally:
        validated.clear()
        archive.clear()


def record_digest(raw: bytes) -> int:
    return struct.unpack("<Q", hashlib.blake2b(raw, digest_size=8).digest())[0]


def source_fingerprint_file(f: BinaryIO) -> dict[str, int | str]:
    size = os.fstat(f.fileno()).st_size
    f.seek(0)
    head = hashlib.sha256(f.read(4096)).hexdigest()
    f.seek(max(0, (size - 4096) // 2))
    mid = hashlib.sha256(f.read(4096)).hexdigest()
    f.seek(max(0, size - 4096))
    tail = hashlib.sha256(f.read(4096)).hexdigest()
    return {"size": int(size), "head": head, "mid": mid, "tail": tail}


def source_fingerprint(path: Path) -> dict[str, int | str]:
    with path.open("rb") as f:
        return source_fingerprint_file(f)


def encode_source_meta(fingerprint: Mapping[str, object]) -> np.ndarray:
    payload = json.dumps(fingerprint, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return np.frombuffer(payload, dtype=np.uint8)


_SPAN_ENTRY = struct.Struct("<QQQ")
_MAX_SOURCE_META_BYTES = 4096


def read_source_spans_file(
    f: BinaryIO,
    conf_indices: Sequence[int],
    expected_fingerprint: Mapping[str, object],
) -> dict[int, tuple[int, int, int]] | None:
    if not conf_indices:
        return {}
    f.seek(0)
    if f.read(len(_MAGIC)) != _MAGIC:
        return None
    f.seek(0)
    entries = read_binary_directory(f, include_unknown_skippable=True)
    if _SOURCE_SPANS_ID not in entries or _SOURCE_META_ID not in entries or 3 not in entries:
        return None
    n_confs = entries[3][1] // 4
    spans_off, spans_len = entries[_SOURCE_SPANS_ID]
    if spans_len != n_confs * _SPAN_ENTRY.size:
        return None
    meta_off, meta_len = entries[_SOURCE_META_ID]
    if meta_len > _MAX_SOURCE_META_BYTES:
        return None
    f.seek(meta_off)
    raw_meta = f.read(meta_len)
    if len(raw_meta) != meta_len:
        return None
    try:
        meta = json.loads(raw_meta.decode("utf-8"))
    except (ValueError, UnicodeError, RecursionError):
        return None
    if meta != expected_fingerprint:
        return None
    file_size = int(expected_fingerprint["size"])
    spans: dict[int, tuple[int, int, int]] = {}
    for conf_idx in dict.fromkeys(int(c) for c in conf_indices):
        if not 0 <= conf_idx < n_confs:
            return None
        f.seek(spans_off + conf_idx * _SPAN_ENTRY.size)
        raw = f.read(_SPAN_ENTRY.size)
        if len(raw) != _SPAN_ENTRY.size:
            return None
        start, end, digest = _SPAN_ENTRY.unpack(raw)
        if not (0 <= start <= end <= file_size):
            return None
        spans[conf_idx] = (start, end, digest)
    return spans


def read_source_spans(
    archive_path: Path,
    conf_indices: Sequence[int],
    source_path: Path,
    *,
    expected_fingerprint: Mapping[str, object] | None = None,
) -> dict[int, tuple[int, int, int]] | None:
    if not conf_indices:
        return {}
    fingerprint = source_fingerprint(source_path) if expected_fingerprint is None else expected_fingerprint
    with archive_path.open("rb") as f:
        return read_source_spans_file(f, conf_indices, fingerprint)


def inspect_archive_metadata(
    path: Path,
    *,
    mmap: bool = True,
) -> tuple[ColorForceField | None, Literal["pubchem", "exact"], int, bool, bool]:
    with path.open("rb") as f:
        return inspect_archive_metadata_file(f, path, mmap=mmap)


def _read_binary(f: BinaryIO, *, mmap: bool) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    entries = read_binary_directory(f)
    sections = []
    for kind, (offset, length) in entries.items():
        name, dtype, tail = _ARRAYS[kind]
        row_size = dtype.itemsize * prod(tail)
        sections.append((name, dtype, (length // row_size, *tail), offset, length))

    mapping = map_file(f.fileno(), 0, access=ACCESS_READ) if mmap else None
    arrays = {}
    for name, dtype, shape, offset, length in sections:
        if mapping is not None:
            arrays[name] = np.ndarray(shape, dtype=dtype, buffer=mapping, offset=offset)
        else:
            f.seek(offset)
            arrays[name] = np.fromfile(f, dtype=dtype, count=length // dtype.itemsize).reshape(shape)
    mapped_offsets = {name: offset for name, _, _, offset, _ in sections} if mmap else {}
    return arrays, mapped_offsets

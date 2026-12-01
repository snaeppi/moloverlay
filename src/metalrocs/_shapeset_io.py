from __future__ import annotations

import json
import os
import struct
import tempfile
import zipfile
from collections.abc import Mapping
from math import prod
from mmap import ACCESS_READ, mmap as map_file
from pathlib import Path
from typing import BinaryIO

import numpy as np

_LEGACY_MAGIC = np.frombuffer(b"MROCS001", dtype=np.uint8)
_MAGIC = b"MROCSBIN"
_VERSION = 1
_PAGE = 16 * 1024
_HEADER = struct.Struct("<8sII")
_SECTION = struct.Struct("<IIQQ")
_SKIPPABLE = 1 << 31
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


def save_archive(path: Path, arrays: dict[str, np.ndarray]) -> None:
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
                _write_binary(f, arrays)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _write_binary(f: BinaryIO, arrays: dict[str, np.ndarray]) -> None:
    sections = [
        (kind, np.ascontiguousarray(arrays[name], dtype=dtype))
        for kind, (name, dtype, _) in _ARRAYS.items()
        if name in arrays
    ]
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
            magic = archive["format_magic"]
            if magic.dtype != np.uint8 or not np.array_equal(magic, _LEGACY_MAGIC):
                raise ValueError("invalid ShapeSet archive magic")
            version = archive["format_version"]
            if (
                version.shape != (1,)
                or not np.issubdtype(version.dtype, np.integer)
                or int(version[0]) not in (1, 2, 3)
            ):
                raise ValueError(f"unsupported ShapeSet archive version: {version!r}")
            if int(version[0]) == 3 and "record_index" not in archive.files:
                raise ValueError("ShapeSet archive missing fields: ['record_index']")
            return {
                name: archive[name]
                for name, _, _ in _ARRAYS.values()
                if name in archive.files
            }, {}
    except (zipfile.BadZipFile, EOFError) as exc:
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


def _read_binary(f: BinaryIO, *, mmap: bool) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    header = f.read(_HEADER.size)
    if len(header) != _HEADER.size:
        raise ValueError("truncated ShapeSet header")
    _, version, count = _HEADER.unpack(header)
    if version != _VERSION:
        raise ValueError(f"unsupported ShapeSet format version: {version}")
    if count > (_PAGE - _HEADER.size) // _SECTION.size:
        raise ValueError("ShapeSet section directory exceeds header page")
    size = os.fstat(f.fileno()).st_size
    if size < _PAGE or size % _PAGE:
        raise ValueError("ShapeSet file size must be a multiple of 16 KB")

    seen = set()
    sections = []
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
                continue
            raise ValueError(f"unknown required ShapeSet section {kind}")
        name, dtype, tail = _ARRAYS[kind]
        row_size = dtype.itemsize * prod(tail)
        if length % row_size:
            raise ValueError(f"invalid ShapeSet section size for {name}")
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

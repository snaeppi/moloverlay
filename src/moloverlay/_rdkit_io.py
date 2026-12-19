from __future__ import annotations

import concurrent.futures
import functools
import gzip
import hashlib
import math
import multiprocessing
import os
import stat
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from io import BufferedIOBase, BytesIO
from operator import index
from pathlib import Path
from typing import BinaryIO

import numpy as np

from moloverlay._color import COLOR_RADIUS, MAX_FEATURE_TYPE, ColorForceField, _alphas
from moloverlay._shapeset_io import record_digest, source_fingerprint_file

# Bondi radii from RDKit External/pubchem_shape/PubChemShape.cpp, keyed by atomic number.
BONDI_RADII = {
    2: 1.40, 3: 1.81, 4: 1.53, 5: 1.92, 6: 1.70, 7: 1.55, 8: 1.52, 9: 1.47,
    10: 1.54, 11: 2.27, 12: 1.73, 13: 1.84, 14: 2.10, 15: 1.80, 16: 1.80,
    17: 1.75, 18: 1.88, 19: 2.75, 20: 2.31, 31: 1.87, 32: 2.11, 33: 1.85,
    34: 1.90, 35: 1.83, 36: 2.02, 37: 3.03, 38: 2.49, 49: 1.93, 50: 2.17,
    51: 2.06, 52: 2.06, 53: 1.98, 54: 2.16, 55: 3.43, 56: 2.68, 81: 1.96,
    82: 2.02, 83: 2.07, 84: 1.97, 85: 2.02, 86: 2.20, 87: 3.48, 88: 2.83,
}

# Color feature SMARTS from RDKit External/pubchem_shape/PubChemShape.cpp, after
# Gobbi and Poppinger. Every match of every pattern is one feature, and family i
# here is feature type i + 1.
FEATURE_SMARTS = {
    "donor": ("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]",),
    "acceptor": (
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),"
        "n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]",
    ),
    "ring": (
        "[r]1[r][r]1",
        "[r]1[r][r][r]1",
        "[r]1[r][r][r][r]1",
        "[r]1[r][r][r][r][r]1",
        "[r]1[r][r][r][r][r][r]1",
    ),
    "basic": (
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);!$([C,a](=O))]),"
        "$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]",
    ),
    "acidic": ("[$([C,S](=[O,S,P])-[O;H1,-1])]",),
}

_ExtractedMol = tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[int],
    list[np.ndarray],
    list[list[int]],
    list[int],
    list[int],
    list[int],
    str | None,
    np.ndarray | None,
    list[int] | None,
]


@dataclass(frozen=True)
class _ShapeOptions:
    color: bool = True
    atom_subset: frozenset[int] = frozenset()
    not_color_atoms: frozenset[int] = frozenset()
    atom_radii: tuple[tuple[int, float], ...] = ()
    custom_features: tuple[tuple[int, tuple[float, float, float], float], ...] = ()
    dummy_radius: float | None = None


def _shape_options(value) -> _ShapeOptions:
    if value is None:
        return _ShapeOptions()
    from rdkit.Chem import rdShapeAlign

    if not isinstance(value, rdShapeAlign.ShapeInputOptions):
        raise TypeError("shape_options must be RDKit ShapeInputOptions")
    return _ShapeOptions(
        color=value.useColors,
        atom_subset=frozenset(value.atomSubset),
        not_color_atoms=frozenset(value.notColorAtoms),
        atom_radii=tuple(value.atomRadii),
        custom_features=tuple((kind, (pt.x, pt.y, pt.z), radius) for kind, pt, radius in value.customFeatures),
        dummy_radius=value.dummyRadius if value.includeDummies else None,
    )


@functools.lru_cache(maxsize=32)
def _feature_patterns(force_field: ColorForceField | None) -> list:
    from rdkit import Chem

    smarts = FEATURE_SMARTS.values() if force_field is None else force_field.smarts
    families = [[Chem.MolFromSmarts(s) for s in family] for family in smarts]
    if any(pattern is None for family in families for pattern in family):
        raise ValueError("invalid color feature SMARTS")
    return families


def _feature_weights(mol, index: list[int], families: list, excluded: frozenset[int]) -> tuple[np.ndarray, list[int]]:
    column = {atom: j for j, atom in enumerate(index) if atom not in excluded}
    weights, types = [], []
    for kind, patterns in enumerate(families, start=1):
        for pattern in patterns:
            for match in mol.GetSubstructMatches(pattern):
                if any(atom not in column or mol.GetAtomWithIdx(atom).GetAtomicNum() <= 1 for atom in match):
                    continue
                row = np.zeros(len(index))
                row[[column[atom] for atom in match]] = 1 / len(match)
                weights.append(row)
                types.append(kind)
    return np.reshape(weights, (len(types), len(index))), types


def _molecule_name(mol) -> str | None:
    if mol is not None and mol.HasProp("_Name"):
        return mol.GetProp("_Name") or None
    return None


def _extract_mol(
    mol,
    mol_idx: int,
    conf_ids_for_mol: int | Iterable[int] | None,
    color: bool,
    skip_invalid: bool,
    name: str | None,
    force_field: ColorForceField | None,
    options: _ShapeOptions,
) -> _ExtractedMol | None:
    if mol is None:
        if skip_invalid:
            return None
        raise ValueError(f"molecule {mol_idx} is invalid")

    overrides = dict(reversed(options.atom_radii))
    index, atom_radii = [], []
    for atom in mol.GetAtoms():
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        if options.atom_subset and i not in options.atom_subset:
            continue
        radius = overrides.get(i, -1.0)
        if radius <= 0:
            if z == 0 and options.dummy_radius is not None:
                radius = options.dummy_radius
            elif z <= 1:
                continue
            else:
                radius = BONDI_RADII.get(z)
                if radius is None:
                    if skip_invalid:
                        return None
                    raise ValueError(f"molecule {mol_idx}: no radius for element {atom.GetSymbol()}")
        index.append(i)
        atom_radii.append(radius)
    if not index:
        if skip_invalid:
            return None
        raise ValueError(f"molecule {mol_idx} has no heavy atoms in the selected shape")
    mol_radii = np.array(atom_radii, dtype=np.float64)
    _alphas(mol_radii, "atom radii")
    color = color and options.color
    custom_xyz, custom_radii = None, None
    if color and options.custom_features:
        types, xyz, radii = zip(*options.custom_features, strict=True)
        custom_xyz = np.asarray(xyz, dtype=np.float64)
        custom_radii = np.asarray(radii, dtype=np.float64)
        _alphas(custom_radii, "custom feature radii")
    else:
        patterns = _feature_patterns(force_field) if color else []
        weights, types = _feature_weights(mol, index, patterns, options.not_color_atoms)

    if conf_ids_for_mol is None:
        ids = [c.GetId() for c in mol.GetConformers()]
    elif isinstance(conf_ids_for_mol, (int, np.integer)):
        ids = [int(conf_ids_for_mol)]
    else:
        ids = [int(c) for c in conf_ids_for_mol]

    coords, radii, sizes, feat_coords, feat_types, feat_sizes = [], [], [], [], [], []
    mol_indices, conf_ids = [], []
    for cid in ids:
        try:
            conf = mol.GetConformer(cid)
        except (ValueError, OverflowError):
            if skip_invalid:
                continue
            raise
        if not conf.Is3D():
            if skip_invalid:
                continue
            raise ValueError(f"molecule {mol_idx} conformer {cid} is not 3D")
        pos = conf.GetPositions()[index]
        with np.errstate(over="ignore"):
            pos_ok = bool(np.isfinite(pos).all() and np.isfinite(pos.astype(np.float32)).all())
            if pos_ok:
                center = pos.mean(axis=0)
                delta = pos - center
                pos_ok = bool(
                    np.isfinite(center.astype(np.float32)).all()
                    and np.isfinite(np.sqrt(np.sum(delta * delta, axis=1)).astype(np.float32)).all()
                )
        if not pos_ok:
            if skip_invalid:
                continue
            raise ValueError(
                f"molecule {mol_idx} conformer {cid} has non-finite or out-of-range coordinates"
            )
        coords.append(pos)
        radii.append(mol_radii)
        sizes.append(len(index))
        if types:
            feat_coords.append(weights @ pos if custom_xyz is None else custom_xyz)
            feat_types.append(types)
        feat_sizes.append(len(types))
        mol_indices.append(mol_idx)
        conf_ids.append(cid)

    if not coords:
        return None
    return coords, radii, sizes, feat_coords, feat_types, feat_sizes, mol_indices, conf_ids, name, custom_radii, None


def _pack_extracted(records: Sequence[_ExtractedMol], force_field: ColorForceField | None) -> tuple | None:
    coords, radii, sizes, feat_coords, feat_types, feat_sizes = [], [], [], [], [], []
    mol_indices, conf_ids = [], []
    record_indices: list[int] = []
    molecule_names = {}
    feature_radii = []
    has_custom_radii = any(record[9] is not None for record in records)
    has_record_indices = any(record[10] is not None for record in records)
    if has_custom_radii:
        default_radii = np.array([0.0, *(force_field.radii if force_field else [COLOR_RADIUS] * MAX_FEATURE_TYPE)])
    for rec in records:
        c, r, s, fc, ft, fs, mi, ci, name, custom_radii, ri = rec
        coords.extend(c)
        radii.extend(r)
        sizes.extend(s)
        feat_coords.extend(fc)
        feat_types.extend(ft)
        if has_custom_radii:
            for types in ft:
                if min(types) < 1 or max(types) >= len(default_radii):
                    raise ValueError("custom feature type is outside the force field")
                feature_radii.append(default_radii[types] if custom_radii is None else custom_radii)
        feat_sizes.extend(fs)
        mol_indices.extend(mi)
        conf_ids.extend(ci)
        if has_record_indices:
            if ri is None:
                raise ValueError("cannot mix grouped and ungrouped records in a ShapeSet")
            record_indices.extend(ri)
        if name is not None:
            molecule_names.setdefault(mi[0], name)
    if not coords:
        return None
    all_coords = np.concatenate(coords)
    all_radii = np.concatenate(radii)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
    if feat_sizes:
        all_feat_coords = (
            np.concatenate(feat_coords) if feat_coords else np.empty((0, 3), dtype=np.float64)
        )
        all_feat_types = (
            np.concatenate(feat_types) if feat_types else np.empty((0,), dtype=np.int32)
        )
        feat_offsets = np.concatenate([[0], np.cumsum(feat_sizes)]).astype(np.uint32)
    else:
        all_feat_coords = None
        all_feat_types = None
        feat_offsets = None
    return (
        all_coords,
        all_radii,
        offsets,
        all_feat_coords,
        all_feat_types,
        feat_offsets,
        np.array(mol_indices, dtype=np.int32),
        np.array(conf_ids, dtype=np.int32),
        molecule_names,
        np.concatenate(feature_radii) if feature_radii else None,
        np.array(record_indices, dtype=np.int64) if has_record_indices else None,
    )


def _extract_mol_binaries_chunk(
    args: tuple,
) -> list[_ExtractedMol]:
    from rdkit import Chem

    items, color, skip_invalid, force_field = args
    out: list[_ExtractedMol] = []
    for blob, mol_idx, cids, name, options in items:
        mol = Chem.Mol(blob) if blob else None
        rec = _extract_mol(mol, mol_idx, cids, color, skip_invalid, name, force_field, options)
        if rec is not None:
            out.append(rec)
    return out


def _parse_sdf_block(block: str, sanitize: bool, remove_hs: bool, need_props: bool):
    from rdkit import Chem

    text = block.replace("\r\n", "\n").replace("\r", "\n")
    if not need_props:
        return Chem.MolFromMolBlock(text, sanitize=sanitize, removeHs=remove_hs)
    if not text.endswith("\n"):
        text += "\n"
    sdf = BytesIO((text + "$$$$\n").encode("utf-8"))
    return next(Chem.ForwardSDMolSupplier(sdf, sanitize=sanitize, removeHs=remove_hs), None)


def _extract_sdf_record(
    mol,
    mol_idx: int,
    color: bool,
    skip_invalid: bool,
    force_field: ColorForceField | None,
    options: _ShapeOptions,
    group_by: str | None,
) -> tuple[_ExtractedMol, str | None] | None:
    key: str | None = None
    if mol is not None and group_by is not None:
        raw_key = mol.GetProp(group_by) if mol.HasProp(group_by) else ""
        if not raw_key or not raw_key.strip():
            if skip_invalid:
                return None
            raise ValueError(f"molecule {mol_idx} is missing group_by property {group_by!r}")
        key = raw_key
        name = _molecule_name(mol) or next((line.strip() for line in raw_key.splitlines() if line.strip()), None)
    else:
        name = _molecule_name(mol)
    rec = _extract_mol(mol, mol_idx, None, color, skip_invalid, name, force_field, options)
    if rec is None:
        return None
    return rec, key


def _extract_sdf_blocks_chunk(
    args: tuple,
) -> list[tuple[_ExtractedMol, str | None]]:
    items, color, sanitize, remove_hs, skip_invalid, force_field, options, group_by = args
    need_props = group_by is not None and group_by != "_Name"
    out: list[tuple[_ExtractedMol, str | None]] = []
    for mol_idx, block in items:
        mol = _parse_sdf_block(block, sanitize, remove_hs, need_props)
        item = _extract_sdf_record(mol, mol_idx, color, skip_invalid, force_field, options, group_by)
        if item is not None:
            out.append(item)
    return out


def _sdf_source_token_file(fh: BinaryIO) -> tuple[str, bytes]:
    try:
        st = os.fstat(fh.fileno())
    except (AttributeError, OSError, ValueError):
        return ("sdf", os.urandom(16))
    if not stat.S_ISREG(st.st_mode) or st.st_nlink == 0:
        return ("sdf", os.urandom(16))
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}".encode("ascii"))
    fh.seek(0)
    h.update(fh.read(4096))
    fh.seek(max(0, (st.st_size - 4096) // 2))
    h.update(fh.read(4096))
    fh.seek(max(0, st.st_size - 4096))
    h.update(fh.read(4096))
    fh.seek(0)
    return ("sdf", h.digest())


class _PrefixedBinary(BufferedIOBase):
    def __init__(self, prefix: bytes, stream: BinaryIO) -> None:
        self._prefix = prefix
        self._stream = stream

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def read(self, size: int | None = -1) -> bytes:
        if size is None or size < 0:
            head = self._prefix
            self._prefix = b""
            return head + self._stream.read()
        return self.read1(size)

    def read1(self, size: int = -1) -> bytes:
        if size == 0:
            return b""
        if self._prefix:
            if size < 0 or size >= len(self._prefix):
                out = self._prefix
                self._prefix = b""
                return out
            out = self._prefix[:size]
            self._prefix = self._prefix[size:]
            return out
        read1 = getattr(self._stream, "read1", None)
        if read1 is not None:
            return read1(size)
        return self._stream.read(size)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self._prefix = b""
        super().close()


def _detect_gzip_stream(fh: BinaryIO) -> tuple[bool, BinaryIO]:
    head = fh.read(2)
    is_gz = head == b"\x1f\x8b"
    try:
        st = os.fstat(fh.fileno())
        can_seek = stat.S_ISREG(st.st_mode) and fh.seekable()
    except (AttributeError, OSError, ValueError):
        can_seek = False
    if can_seek:
        fh.seek(0)
        return is_gz, fh
    return is_gz, _PrefixedBinary(head, fh)


def _iter_byte_lines(fh, chunk_size: int = 65536) -> Iterator[tuple[bytes, int, int]]:
    read_chunk = getattr(fh, "read1", fh.read)
    pending: list[bytes] = []
    pending_cr = False
    base = 0
    while True:
        chunk = read_chunk(chunk_size)
        if not chunk:
            if pending or pending_cr:
                line = b"".join(pending) + (b"\r" if pending_cr else b"")
                yield line, base, base + len(line)
            break
        if pending_cr:
            if chunk.startswith(b"\n"):
                line = b"".join(pending) + b"\r\n"
                pending.clear()
                pending_cr = False
                end = base + len(line)
                yield line, base, end
                base = end
                chunk = chunk[1:]
                if not chunk:
                    continue
            else:
                line = b"".join(pending) + b"\r"
                pending.clear()
                pending_cr = False
                end = base + len(line)
                yield line, base, end
                base = end
        ends_cr = chunk.endswith(b"\r")
        limit = len(chunk) - 1 if ends_cr else len(chunk)
        last_nl = chunk.rfind(b"\n", 0, limit)
        last_cr = chunk.rfind(b"\r", last_nl + 1, limit)
        cut = max(last_nl, last_cr) + 1
        if cut == 0:
            if ends_cr:
                if limit:
                    pending.append(chunk[:limit])
                pending_cr = True
            else:
                pending.append(chunk)
            continue
        lines = chunk[:cut].splitlines(keepends=True)
        if pending:
            pending.append(lines[0])
            lines[0] = b"".join(pending)
            pending.clear()
        for line in lines:
            end = base + len(line)
            yield line, base, end
            base = end
        rem = chunk[cut:]
        if ends_cr:
            if len(rem) > 1:
                pending.append(rem[:-1])
            pending_cr = True
        elif rem:
            pending.append(rem)


def _is_sdf_delimiter(raw_line: bytes) -> bool:
    return b"$$$$" in raw_line and raw_line.decode("utf-8", errors="replace").strip() == "$$$$"


def iter_sdf_byte_blocks_file(
    fh, *, compute_digest: bool = True,
) -> Iterator[tuple[int, str, int, int, int]]:
    buf: list[bytes] = []
    idx = 0
    start = 0
    end = 0
    for raw_line, line_start, line_end in _iter_byte_lines(fh):
        end = line_end
        if _is_sdf_delimiter(raw_line):
            raw_block = b"".join(buf)
            text = raw_block.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            digest = record_digest(raw_block) if compute_digest else 0
            yield idx, text, start, line_start, digest
            idx += 1
            buf.clear()
            start = line_end
        else:
            buf.append(raw_line)
    if buf:
        raw_block = b"".join(buf)
        if raw_block.decode("utf-8", errors="replace").strip():
            text = raw_block.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
            digest = record_digest(raw_block) if compute_digest else 0
            yield idx, text, start, end, digest


def iter_sdf_byte_blocks(
    path: str | os.PathLike[str],
    *,
    source_info: dict[str, object] | None = None,
    compute_digest: bool = True,
) -> Iterator[tuple[int, str, int, int, int]]:
    target = Path(path)
    with target.open("rb") as raw_fh:
        is_gz, stream = _detect_gzip_stream(raw_fh)
        can_fingerprint = False
        if not is_gz and stream is raw_fh:
            try:
                st = os.fstat(raw_fh.fileno())
            except (AttributeError, OSError, ValueError):
                st = None
            can_fingerprint = st is not None and stat.S_ISREG(st.st_mode) and st.st_nlink > 0
        if source_info is not None:
            source_info["is_gz"] = is_gz
            source_info["token"] = _sdf_source_token_file(raw_fh)
            if can_fingerprint:
                source_info["fingerprint"] = source_fingerprint_file(raw_fh)
                raw_fh.seek(0)
        do_digest = compute_digest and can_fingerprint
        if is_gz:
            with gzip.GzipFile(fileobj=stream, mode="rb") as fh:
                yield from iter_sdf_byte_blocks_file(fh, compute_digest=False)
        else:
            yield from iter_sdf_byte_blocks_file(stream, compute_digest=do_digest)


def _iter_sdf_blocks(
    path: str | os.PathLike[str],
    source_info: dict[str, object] | None = None,
) -> Iterator[tuple[int, str]]:
    for idx, block, _, _, _ in iter_sdf_byte_blocks(path, source_info=source_info, compute_digest=False):
        yield idx, block


def _iter_sdf_blocks_with_spans(
    path: str | os.PathLike[str],
    want_spans: bool,
    source_info: dict[str, object] | None = None,
) -> Iterator[tuple[int, str, tuple[int, int, int] | None]]:
    info: dict[str, object] = {} if source_info is None else source_info
    for idx, block, start, end, digest in iter_sdf_byte_blocks(
        path, source_info=info, compute_digest=want_spans,
    ):
        span = (start, end, digest) if want_spans and "fingerprint" in info else None
        yield idx, block, span


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _serialize_mol(mol, mol_idx: int, cids, options: _ShapeOptions) -> tuple:
    if mol is None:
        return b"", mol_idx, None, None, options
    from rdkit import Chem

    cids_val = (
        None
        if cids is None
        else (int(cids) if isinstance(cids, (int, np.integer)) else [int(c) for c in cids])
    )
    return mol.ToBinary(Chem.PropertyPickleOptions.CoordsAsDouble), mol_idx, cids_val, _molecule_name(mol), options


def _chunk_tasks(items: Iterable, chunk_size: int, *extra) -> Iterator[tuple]:
    buf = []
    for item in items:
        buf.append(item)
        if len(buf) >= chunk_size:
            yield (buf, *extra)
            buf = []
    if buf:
        yield (buf, *extra)


def _iter_parallel_chunks(
    worker_fn: Callable, tasks: Iterable[tuple], workers: int
) -> Iterator[_ExtractedMol]:
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        inflight: deque[concurrent.futures.Future] = deque()
        max_inflight = workers * 2
        for task in tasks:
            inflight.append(pool.submit(worker_fn, task))
            if len(inflight) >= max_inflight:
                yield from inflight.popleft().result()
        while inflight:
            yield from inflight.popleft().result()


def _batch_records(records: Iterator[_ExtractedMol], batch_size: int, force_field: ColorForceField | None) -> Iterator[tuple]:
    pending: list[_ExtractedMol] = []
    pending_confs = 0

    def flush() -> tuple:
        packed = _pack_extracted(pending, force_field)
        pending.clear()
        return packed

    for rec in records:
        rec_confs = len(rec[2])
        if pending and pending_confs + rec_confs > batch_size:
            yield flush()
            pending_confs = 0
        pending.append(rec)
        pending_confs += rec_confs
        if pending_confs >= batch_size:
            yield flush()
            pending_confs = 0
    if pending:
        yield flush()


def _iter_rdkit_records(
    mols: Iterable,
    conf_ids: Sequence[int | Iterable[int]] | None,
    color: bool,
    skip_invalid: bool,
    workers: int,
    chunk_size: int,
    force_field: ColorForceField | None,
    options: _ShapeOptions | tuple[_ShapeOptions, ...],
) -> Iterator[_ExtractedMol]:
    items = (
        (mol, i, None if conf_ids is None else conf_ids[i], options[i] if isinstance(options, tuple) else options)
        for i, mol in enumerate(mols)
    )
    if workers == 1:
        for mol, i, cids, opts in items:
            rec = _extract_mol(mol, i, cids, color, skip_invalid, _molecule_name(mol), force_field, opts)
            if rec is not None:
                yield rec
        return

    serialized = (_serialize_mol(mol, i, cids, opts) for mol, i, cids, opts in items)
    tasks = _chunk_tasks(serialized, chunk_size, color, skip_invalid, force_field)
    yield from _iter_parallel_chunks(_extract_mol_binaries_chunk, tasks, workers)


def _chunk_span_tasks(
    items: Iterable[tuple[int, object, tuple[int, int, int] | None]],
    chunk_size: int,
    want_spans: bool,
    *extra,
) -> Iterator[tuple[tuple, dict[int, tuple[int, int, int]]]]:
    buf = []
    chunk_spans: dict[int, tuple[int, int, int]] = {}
    for rec_idx, item, span in items:
        buf.append(item)
        if want_spans and span is not None:
            chunk_spans[rec_idx] = span
        if len(buf) >= chunk_size:
            yield (buf, *extra), chunk_spans
            buf = []
            chunk_spans = {}
    if buf:
        yield (buf, *extra), chunk_spans


def _iter_parallel_span_chunks(
    worker_fn: Callable,
    chunks: Iterable[tuple[tuple, dict[int, tuple[int, int, int]]]],
    workers: int,
    record_spans: dict[int, tuple[int, int, int]] | None,
    get_rec_idx: Callable,
) -> Iterator:
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        inflight: deque[tuple[concurrent.futures.Future, dict[int, tuple[int, int, int]]]] = deque()
        max_inflight = workers * 2

        def drain() -> Iterator:
            fut, local_spans = inflight.popleft()
            for item in fut.result():
                if record_spans is not None:
                    rec_idx = get_rec_idx(item)
                    span = local_spans.get(rec_idx)
                    if span is not None:
                        record_spans[rec_idx] = span
                yield item

        for task, local_spans in chunks:
            inflight.append((pool.submit(worker_fn, task), local_spans))
            if len(inflight) >= max_inflight:
                yield from drain()
        while inflight:
            yield from drain()


def _iter_rdkit_records_with_spans(
    items: Iterable[tuple[object, tuple[int, int, int] | None]],
    color: bool,
    skip_invalid: bool,
    workers: int,
    chunk_size: int,
    force_field: ColorForceField | None,
    options: _ShapeOptions,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
) -> Iterator[_ExtractedMol]:
    if workers == 1:
        for i, (mol, span) in enumerate(items):
            rec = _extract_mol(mol, i, None, color, skip_invalid, _molecule_name(mol), force_field, options)
            if rec is not None:
                if record_spans is not None and span is not None:
                    record_spans[i] = span
                yield rec
        return

    chunked_inputs = ((i, _serialize_mol(mol, i, None, options), span) for i, (mol, span) in enumerate(items))
    chunks = _chunk_span_tasks(chunked_inputs, chunk_size, record_spans is not None, color, skip_invalid, force_field)
    yield from _iter_parallel_span_chunks(
        _extract_mol_binaries_chunk, chunks, workers, record_spans, lambda rec: rec[6][0]
    )


def _iter_sdf_records(
    path: str | os.PathLike[str],
    color: bool,
    sanitize: bool,
    remove_hs: bool,
    skip_invalid: bool,
    workers: int,
    chunk_size: int,
    force_field: ColorForceField | None,
    options: _ShapeOptions,
    group_by: str | None = None,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
    source_info: dict[str, object] | None = None,
) -> Iterator[tuple[_ExtractedMol, str | None]]:
    blocks = _iter_sdf_blocks_with_spans(path, record_spans is not None, source_info=source_info)
    if workers == 1:
        need_props = group_by is not None and group_by != "_Name"
        for idx, block, span in blocks:
            mol = _parse_sdf_block(block, sanitize, remove_hs, need_props)
            item = _extract_sdf_record(mol, idx, color, skip_invalid, force_field, options, group_by)
            if item is not None:
                if record_spans is not None and span is not None:
                    record_spans[idx] = span
                yield item
        return

    chunked_inputs = ((idx, (idx, block), span) for idx, block, span in blocks)
    chunks = _chunk_span_tasks(
        chunked_inputs, chunk_size, record_spans is not None,
        color, sanitize, remove_hs, skip_invalid, force_field, options, group_by,
    )
    yield from _iter_parallel_span_chunks(
        _extract_sdf_blocks_chunk, chunks, workers, record_spans, lambda item: item[0][6][0]
    )


def _check_group_by(group_by: str | None) -> str | None:
    if group_by is None:
        return None
    if not isinstance(group_by, str) or not group_by:
        raise ValueError("group_by must be a nonempty string")
    return group_by


def _coalesce_grouped_records(
    records: Iterator[tuple[_ExtractedMol, str | None]],
    group_by: str | None,
) -> Iterator[_ExtractedMol]:
    if group_by is None:
        for rec, _ in records:
            yield rec
        return

    current_key: str | None = None
    seen_keys: set[str] = set()
    current_rec: _ExtractedMol | None = None
    first_idx = 0
    next_conf = 0
    for rec, key in records:
        assert key is not None
        c, r, s, fc, ft, fs, mi, _, name, custom_radii, _ = rec
        orig_idx = mi[0]
        if key != current_key:
            if key in seen_keys:
                raise ValueError(
                    f"nonconsecutive group_by key {key!r} in streaming SDF; sort or group conformers consecutively before sharding"
                )
            seen_keys.add(key)
            if current_rec is not None:
                yield current_rec
            current_key = key
            first_idx = orig_idx
            next_conf = len(mi)
            current_rec = (
                list(c), list(r), list(s), list(fc), list(ft), list(fs),
                [first_idx] * len(mi), list(range(len(mi))), name, custom_radii, [orig_idx] * len(mi),
            )
        else:
            assert current_rec is not None
            cur_c, cur_r, cur_s, cur_fc, cur_ft, cur_fs, cur_mi, cur_ci, _, _, cur_ri = current_rec
            assert cur_ri is not None
            cur_c.extend(c)
            cur_r.extend(r)
            cur_s.extend(s)
            cur_fc.extend(fc)
            cur_ft.extend(ft)
            cur_fs.extend(fs)
            cur_mi.extend([first_idx] * len(mi))
            cur_ci.extend(range(next_conf, next_conf + len(mi)))
            cur_ri.extend([orig_idx] * len(mi))
            next_conf += len(mi)
    if current_rec is not None:
        yield current_rec


def _assign_group_indices(
    records: Iterator[tuple[_ExtractedMol, str | None]],
    group_by: str | None,
) -> Iterator[_ExtractedMol]:
    if group_by is None:
        for rec, _ in records:
            yield rec
        return

    group_state: dict[str, list[int]] = {}
    for rec, key in records:
        assert key is not None
        c, r, s, fc, ft, fs, mi, _, name, custom_radii, _ = rec
        orig_idx = mi[0]
        state = group_state.get(key)
        if state is None:
            first_idx = orig_idx
            next_conf = 0
            group_state[key] = [first_idx, len(mi)]
        else:
            first_idx, next_conf = state[0], state[1]
            state[1] += len(mi)
        yield (
            c, r, s, fc, ft, fs,
            [first_idx] * len(mi), list(range(next_conf, next_conf + len(mi))),
            name, custom_radii, [orig_idx] * len(mi),
        )


def extract_rdkit_packed(
    mols: Iterable,
    conf_ids: Sequence[int | Iterable[int]] | None,
    color: bool,
    workers: int,
    skip_invalid: bool,
    force_field: ColorForceField | None,
    shape_options,
) -> tuple | None:
    workers = _check_positive_int(workers, "workers")
    mol_list = list(mols)
    if conf_ids is not None and len(conf_ids) != len(mol_list):
        raise ValueError(
            f"conf_ids length ({len(conf_ids)}) must match mols length ({len(mol_list)})"
        )
    if isinstance(shape_options, Sequence):
        if len(shape_options) != len(mol_list):
            raise ValueError("shape_options must have one entry per molecule")
        options = tuple(_shape_options(value) for value in shape_options)
    else:
        options = _shape_options(shape_options)
    if not mol_list:
        return None
    chunk_size = max(1, min(256, (len(mol_list) + workers * 2 - 1) // (workers * 2)))
    return _pack_extracted(
        list(_iter_rdkit_records(mol_list, conf_ids, color, skip_invalid, workers, chunk_size, force_field, options)),
        force_field,
    )


def iter_rdkit_packed(
    mols: Iterable,
    batch_size: int,
    color: bool,
    skip_invalid: bool,
    workers: int,
    force_field: ColorForceField | None,
    shape_options,
) -> Iterator[tuple]:
    batch_size = _check_positive_int(batch_size, "batch_size")
    workers = _check_positive_int(workers, "workers")
    chunk_size = max(16, min(256, batch_size))
    yield from _batch_records(
        _iter_rdkit_records(mols, None, color, skip_invalid, workers, chunk_size, force_field, _shape_options(shape_options)),
        batch_size, force_field,
    )


def extract_rdkit_spans_packed(
    items: Iterable[tuple[object, tuple[int, int, int] | None]],
    color: bool,
    workers: int,
    skip_invalid: bool,
    force_field: ColorForceField | None,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
) -> tuple | None:
    workers = _check_positive_int(workers, "workers")
    return _pack_extracted(
        list(
            _iter_rdkit_records_with_spans(
                items, color, skip_invalid, workers, 256, force_field, _ShapeOptions(), record_spans=record_spans
            )
        ),
        force_field,
    )


def iter_rdkit_spans_packed(
    items: Iterable[tuple[object, tuple[int, int, int] | None]],
    batch_size: int,
    color: bool,
    skip_invalid: bool,
    workers: int,
    force_field: ColorForceField | None,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
) -> Iterator[tuple]:
    batch_size = _check_positive_int(batch_size, "batch_size")
    workers = _check_positive_int(workers, "workers")
    chunk_size = max(16, min(256, batch_size))
    yield from _batch_records(
        _iter_rdkit_records_with_spans(
            items, color, skip_invalid, workers, chunk_size, force_field, _ShapeOptions(), record_spans=record_spans
        ),
        batch_size,
        force_field,
    )


def iter_sdf_packed(
    path: str | os.PathLike[str],
    batch_size: int,
    color: bool,
    sanitize: bool,
    remove_hs: bool,
    skip_invalid: bool,
    workers: int,
    force_field: ColorForceField | None,
    shape_options,
    group_by: str | None = None,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
    source_info: dict[str, object] | None = None,
) -> Iterator[tuple]:
    batch_size = _check_positive_int(batch_size, "batch_size")
    workers = _check_positive_int(workers, "workers")
    group_by = _check_group_by(group_by)
    chunk_size = max(16, min(256, batch_size))
    records = _iter_sdf_records(
        path, color, sanitize, remove_hs, skip_invalid, workers, chunk_size,
        force_field, _shape_options(shape_options), group_by,
        record_spans=record_spans, source_info=source_info,
    )
    yield from _batch_records(
        _coalesce_grouped_records(records, group_by),
        batch_size, force_field,
    )


def extract_sdf_packed(
    path: str | os.PathLike[str],
    color: bool,
    sanitize: bool,
    remove_hs: bool,
    skip_invalid: bool,
    workers: int,
    force_field: ColorForceField | None,
    shape_options,
    group_by: str | None = None,
    record_spans: dict[int, tuple[int, int, int]] | None = None,
    source_info: dict[str, object] | None = None,
) -> tuple | None:
    workers = _check_positive_int(workers, "workers")
    group_by = _check_group_by(group_by)
    records = _iter_sdf_records(
        path, color, sanitize, remove_hs, skip_invalid, workers, 256,
        force_field, _shape_options(shape_options), group_by,
        record_spans=record_spans, source_info=source_info,
    )
    return _pack_extracted(
        list(_assign_group_indices(records, group_by)),
        force_field,
    )


def extract_receptor_exclusions(
    receptor,
    query_coords: np.ndarray,
    *,
    cutoff: float | None = 6.0,
    conf_id: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    from rdkit import Chem

    if cutoff is not None:
        if isinstance(cutoff, (bool, np.bool_)):
            raise ValueError("cutoff must be a positive finite number or None")
        cutoff = float(cutoff)
        if not np.isfinite(cutoff) or cutoff <= 0.0:
            raise ValueError("cutoff must be a positive finite number or None")
    if isinstance(conf_id, (bool, np.bool_)):
        raise ValueError("conf_id must be an integer")
    if not isinstance(receptor, Chem.Mol):
        raise TypeError("receptor must be an RDKit Mol")
    if not receptor.GetNumConformers():
        raise ValueError("receptor has no conformers")
    conf = receptor.GetConformer(index(conf_id))
    if not conf.Is3D():
        raise ValueError("receptor conformer is not 3D")

    pt = Chem.GetPeriodicTable()
    indices: list[int] = []
    radii: list[float] = []
    for atom in receptor.GetAtoms():
        z = atom.GetAtomicNum()
        if z <= 1:
            continue
        radius = BONDI_RADII.get(z)
        if radius is None:
            vdw = float(pt.GetRvdw(z))
            if not (np.isfinite(vdw) and vdw > 0.0):
                raise ValueError(f"no radius for element {atom.GetSymbol()}")
            radius = vdw
        indices.append(atom.GetIdx())
        radii.append(radius)
    if not indices:
        raise ValueError("receptor has no heavy atoms")

    pos = np.asarray(conf.GetPositions(), dtype=np.float64)[indices]
    rad = np.asarray(radii, dtype=np.float64)
    if not np.isfinite(pos).all():
        raise ValueError("receptor coordinates must be finite")
    q_coords = np.asarray(query_coords, dtype=np.float64)
    if q_coords.ndim != 2 or q_coords.shape[1] != 3 or len(q_coords) == 0 or not np.isfinite(q_coords).all():
        raise ValueError("query coordinates must be finite")
    if cutoff is None:
        return pos, rad

    with np.errstate(over="ignore", under="ignore"):
        q_min = np.nextafter(q_coords.min(axis=0) - cutoff, -np.inf)
        q_max = np.nextafter(q_coords.max(axis=0) + cutoff, np.inf)
    in_box = np.all((pos >= q_min) & (pos <= q_max), axis=1)
    if not np.any(in_box):
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)
    cand_pos = pos[in_box]
    cand_rad = rad[in_box]
    keep = np.zeros(len(cand_pos), dtype=bool)
    _, exp = math.frexp(cutoff)
    sc = math.ldexp(cutoff, -exp)
    sc2 = sc * sc
    lo = sc2 * (1.0 - 1e-12)
    hi = sc2 * (1.0 + 1e-12)
    cutoff_q2: Fraction | None = None
    q_frac: list[tuple[Fraction, Fraction, Fraction]] | None = None
    with np.errstate(over="ignore", under="ignore"):
        scaled_q = np.ldexp(q_coords, -exp) if exp > 0 else None
        for start in range(0, len(cand_pos), 4096):
            chunk = cand_pos[start : start + 4096]
            if scaled_q is not None:
                delta = np.ldexp(chunk, -exp)[:, None, :] - scaled_q[None, :, :]
            else:
                delta = np.ldexp(chunk[:, None, :] - q_coords[None, :, :], -exp)
            dist_sq = delta[..., 0] * delta[..., 0] + delta[..., 1] * delta[..., 1] + delta[..., 2] * delta[..., 2]
            min_d2 = dist_sq.min(axis=1)
            definite = min_d2 < lo
            keep[start : start + len(chunk)] = definite
            ambig = np.flatnonzero((~definite) & (min_d2 <= hi))
            if len(ambig):
                if cutoff_q2 is None or q_frac is None:
                    cutoff_q2 = Fraction(cutoff) ** 2
                    q_frac = [(Fraction(float(q[0])), Fraction(float(q[1])), Fraction(float(q[2]))) for q in q_coords]
                for row_i in ambig:
                    px = Fraction(float(chunk[row_i, 0]))
                    py = Fraction(float(chunk[row_i, 1]))
                    pz = Fraction(float(chunk[row_i, 2]))
                    for col_j in np.flatnonzero(dist_sq[row_i] <= hi):
                        qx, qy, qz = q_frac[int(col_j)]
                        dx, dy, dz = px - qx, py - qy, pz - qz
                        if dx * dx + dy * dy + dz * dz <= cutoff_q2:
                            keep[start + row_i] = True
                            break
    return cand_pos[keep], cand_rad[keep]

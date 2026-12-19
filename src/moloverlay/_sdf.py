from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from operator import index
from pathlib import Path
from typing import TextIO

import numpy as np

from moloverlay._overlay import MoleculeScores, Scores, apply_transform
from moloverlay._shapeset import ShapeSet, _as_int_array


@dataclass(frozen=True)
class _AlignedConformer:
    molecule: object
    mol_index: int
    conf_id: int
    atom_count: int
    name: str | None
    transform: np.ndarray
    properties: Mapping[str, float]
    source_conf_id: int | None = None


def write_aligned_sdf(
    path: str | os.PathLike[str],
    molecules: Sequence | Mapping[int, object],
    database: ShapeSet,
    scores: Scores | MoleculeScores,
    *,
    query_index: int | None = None,
    indices: Sequence[int] | np.ndarray | None = None,
) -> None:
    """Write aligned RDKit conformers and score properties to an SDF file atomically.

    Supply the source molecules with the same heavy-atom counts as the
    database conformers, indexed by ``mol_index`` (or in original flat SDF
    record order for databases prepared with ``group_by``). Use a mapping for
    custom indices. Pass ``query_index`` for batched results and pass
    ``indices`` to select result rows in the desired output order.
    """
    if scores.transform is None:
        raise ValueError("write_aligned_sdf requires scores with transforms")

    if scores.shape_tanimoto.ndim == 2:
        if query_index is None:
            raise ValueError("query_index is required for batched scores")
        query_index = range(scores.shape_tanimoto.shape[0])[index(query_index)]
    elif query_index is not None:
        raise ValueError("query_index is only used with batched scores")

    count = scores.shape_tanimoto.shape[-1]
    rows = slice(None)
    if indices is not None:
        selection = np.asarray(indices)
        if selection.shape == (0,):
            selection = selection.astype(np.intp)
        rows = _as_int_array(selection, "indices")
        if np.any(rows >= count) or np.any(rows < -count):
            raise IndexError("SDF result row index out of bounds")

    if isinstance(scores, Scores):
        if count != len(database):
            raise ValueError("database length does not match scores length")
        db_rows = rows
    else:
        key = rows if query_index is None else (query_index, rows)
        db_rows = scores.conf_index[key]
        if not (
            np.array_equal(database.mol_index[db_rows], scores.mol_index[rows])
            and np.array_equal(database.conf_id[db_rows], scores.conf_id[key])
        ):
            raise ValueError("database does not match molecule scores")

    selected = scores._select_rows(query_index, rows)
    transforms = selected.transform
    assert transforms is not None
    properties = {
        "shape_tanimoto": selected.shape_tanimoto,
        "color_tanimoto": selected.color_tanimoto,
        "tanimoto_combo": selected.combo,
        "overlap": selected.overlap,
    }
    if selected.color_overlap is not None:
        properties["color_overlap"] = selected.color_overlap
    if selected.clash_overlap is not None:
        properties["clash_overlap"] = selected.clash_overlap
    if selected._self_overlaps is not None:
        properties.update(
            ref_tversky=selected.ref_tversky,
            ref_color_tversky=selected.ref_color_tversky,
            ref_tversky_combo=selected.ref_tversky_combo,
            fit_tversky=selected.fit_tversky,
            fit_color_tversky=selected.fit_color_tversky,
            fit_tversky_combo=selected.fit_tversky_combo,
            scaled_color=selected.scaled_color,
        )

    atom_counts = database.offsets[1:][db_rows] - database.offsets[:-1][db_rows]
    record_indices = database._record_index[db_rows] if database._record_index is not None else None

    def conformers():
        for k, (mol_index, conf_id, atom_count, transform) in enumerate(
            zip(database.mol_index[db_rows], database.conf_id[db_rows], atom_counts, transforms)
        ):
            mol_index, conf_id = int(mol_index), int(conf_id)
            if record_indices is not None:
                lookup_index = int(record_indices[k])
                if lookup_index < 0:
                    raise ValueError(
                        "cannot export aligned conformers from concatenated grouped sources; "
                        "export each source separately or use transforms=True"
                    )
                src_conf_id: int | None = -1
            else:
                lookup_index = mol_index
                src_conf_id = None
            try:
                mol = None if lookup_index < 0 and not isinstance(molecules, Mapping) else molecules[lookup_index]
            except (IndexError, KeyError) as exc:
                if record_indices is not None:
                    raise ValueError(f"missing molecule for source record {lookup_index}") from exc
                raise ValueError(f"missing molecule for mol_index {mol_index}") from exc
            yield _AlignedConformer(
                mol, mol_index, conf_id, int(atom_count), database.molecule_names.get(mol_index),
                transform, {prop: float(values[k]) for prop, values in properties.items()},
                source_conf_id=src_conf_id,
            )

    _write_aligned_conformers(Path(path), conformers())


def _write_aligned_conformers(target: Path, conformers: Iterable[_AlignedConformer]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".moloverlay-") as tmp:
        staging = Path(tmp) / "aligned.sdf"
        with staging.open("w", encoding="utf-8") as channel:
            _emit_aligned_conformers(channel, conformers)
        os.replace(staging, target)


def _emit_aligned_conformers(channel: TextIO, conformers: Iterable[_AlignedConformer]) -> None:
    from rdkit import Chem

    with Chem.SDWriter(channel) as writer:
        for record in conformers:
            mol, mol_index, conf_id = record.molecule, record.mol_index, record.conf_id
            if mol is None:
                raise ValueError(f"missing molecule for mol_index {mol_index}")
            src_conf = conf_id if record.source_conf_id is None else record.source_conf_id
            if src_conf == -1:
                if not mol.GetNumConformers():
                    raise ValueError(f"molecule for mol_index {mol_index} has no conformers")
                src_conf = mol.GetConformer().GetId()
            if mol.GetNumHeavyAtoms() != record.atom_count:
                raise ValueError(f"heavy-atom count for mol_index {mol_index} does not match database")
            aligned = Chem.Mol(mol, confId=src_conf)
            apply_transform(aligned, record.transform, src_conf, copy=False)
            name = record.name
            if name is not None:
                if "\n" in name or "\r" in name:
                    raise ValueError(f"molecule name for mol_index {mol_index} must fit on one SDF line")
                aligned.SetProp("_Name", name)
            aligned.SetIntProp("mol_index", mol_index)
            aligned.SetIntProp("conf_id", conf_id)
            for prop, value in record.properties.items():
                aligned.SetDoubleProp(prop, value)
            writer.write(aligned, confId=src_conf)

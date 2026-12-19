from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import time
import urllib.request

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.ML.Scoring import Scoring

import moloverlay
from moloverlay import (
    ColorForceField,
    ShapeQuery,
    ShapeSet,
    electrostatic_score,
    overlay,
    overlay_batch,
)
from moloverlay._shapeset import BONDI_RADII

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).parent
DUDE_TARGETS = ("akt1", "ampc", "cp3a4", "cxcr4", "gcr", "hivpr", "hivrt", "kif11")
LIT_PCBA_COMPACT = ("ESR1_ago", "ESR1_ant", "PPARG", "TP53", "MTORC1", "MAPK1")
LIT_PCBA_ALL = (
    "ADRB2", "ALDH1", "ESR1_ago", "ESR1_ant", "FEN1", "GBA", "IDH1",
    "KAT2A", "MAPK1", "MTORC1", "OPRK1", "PKM2", "PPARG", "TP53", "VDR",
)
LIT_PCBA_URL = "https://drugdesign.unistra.fr/LIT-PCBA/Files/full_data.tgz"
DUDE_URL = "https://dude.docking.org/targets/{target}/{filename}"
DUDE_FIGSHARE_URL = "https://ndownloader.figshare.com/files/54762323"
DUDE_AMPC_WAYBACK_URL = "https://web.archive.org/web/2024id_/https://dude.docking.org/targets/ampc/actives_final.ism"
DUDE_REQUIRED_FILES = ("crystal_ligand.mol2", "receptor.pdb", "actives_final.ism", "decoys_final.ism")
SEED = 0xF00D
DEFAULT_CONFS = 10
BEDROC_ALPHA = 20.0
EF_FRACTIONS = (0.01, 0.05)
CHUNK_MOLS = 4000
CLASH_WEIGHT = 0.25
RECEPTOR_CUTOFF = 6.0
ESP_WEIGHT = 0.5
RRF_K = 60.0
ETKDG_MAX_ITERS = 30
ETKDG_FALLBACK_MAX_ITERS = 50

DUDE_METHODS = (
    "pubchem_opt1",
    "pubchem_opt05",
    "pubchem_color_grad",
    "mills_dean_opt1",
    "mills_dean_opt05",
    "mills_dean_color_grad",
    "exclusions",
    "esp_rescore",
)
LIT_PCBA_METHODS = (
    "pubchem_opt1",
    "pubchem_opt05",
    "pubchem_color_grad",
    "mills_dean_opt1",
    "mills_dean_opt05",
    "mills_dean_color_grad",
    "exclusions",
    "consensus",
    "multiquery_rrf",
    "esp_rescore",
)

ATOMIC_NUM_BY_SYMBOL = {
    "H": 1, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9,
    "Si": 14, "P": 15, "S": 16, "Cl": 17, "As": 33, "Se": 34, "Br": 35, "I": 53,
}


def enrichment_metrics(scores: np.ndarray, is_active: np.ndarray) -> dict[str, float]:
    tie_order = np.random.default_rng(SEED).permutation(len(scores))
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), int(tie_order[i])))
    ranked = [(float(scores[i]), int(is_active[i])) for i in order]
    ef1, ef5 = Scoring.CalcEnrichment(ranked, 1, list(EF_FRACTIONS))
    return {
        "roc_auc": float(Scoring.CalcAUC(ranked, 1)),
        "bedroc_20": float(Scoring.CalcBEDROC(ranked, 1, BEDROC_ALPHA)),
        "ef_1pct": float(ef1),
        "ef_5pct": float(ef5),
    }


def reciprocal_rank_fusion(score_matrix: np.ndarray, k: float = RRF_K) -> np.ndarray:
    n_templates, n_mols = score_matrix.shape
    tie_order = np.random.default_rng(SEED).permutation(n_mols)
    fused = np.zeros(n_mols, dtype=np.float64)
    for t in range(n_templates):
        row = score_matrix[t]
        order = sorted(range(n_mols), key=lambda i: (-float(row[i]), int(tie_order[i])))
        for rank, mol_idx in enumerate(order, start=1):
            fused[mol_idx] += 1.0 / (k + rank)
    return fused


def _parse_mol2_heavy_atoms(text: str) -> tuple[np.ndarray, np.ndarray]:
    coords = []
    radii = []
    in_atom = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("@<TRIPOS>"):
            in_atom = stripped == "@<TRIPOS>ATOM"
            continue
        if not in_atom or not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 6:
            continue
        sym_raw = parts[5].split(".")[0]
        sym = sym_raw[0].upper() + (sym_raw[1:].lower() if len(sym_raw) > 1 else "")
        z = ATOMIC_NUM_BY_SYMBOL.get(sym)
        if z is None or z <= 1 or z not in BONDI_RADII:
            continue
        try:
            x, y, z_pos = float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        coords.append((x, y, z_pos))
        radii.append(BONDI_RADII[z])
    if not coords:
        return np.empty((0, 3), dtype=np.float64), np.empty((0,), dtype=np.float64)
    return np.asarray(coords, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def _transformed_mol(mol: Chem.Mol, transform: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer()
    pos = np.asarray(conf.GetPositions(), dtype=np.float64)
    rot = transform[:3, :3].astype(np.float64)
    trans = transform[:3, 3].astype(np.float64)
    moved = pos @ rot.T + trans
    for idx, xyz in enumerate(moved):
        conf.SetAtomPosition(idx, xyz.tolist())
    return out


def _embed_one(task: tuple[str, int, int]) -> tuple[str, bytes | None]:
    RDLogger.DisableLog("rdApp.*")
    smiles, n_confs, seed = task
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "skipped_parse", None
    mol = Chem.AddHs(mol)
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not heavy:
        return "skipped_empty", None
    if any(a.GetAtomicNum() not in BONDI_RADII for a in heavy):
        return "skipped_element", None

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    params.maxIterations = ETKDG_MAX_ITERS
    AllChem.EmbedMultipleConfs(mol, n_confs, params)
    if mol.GetNumConformers() == 0:
        params.useRandomCoords = True
        params.maxIterations = ETKDG_FALLBACK_MAX_ITERS
        AllChem.EmbedMultipleConfs(mol, n_confs, params)
    if mol.GetNumConformers() == 0:
        return "skipped_embed", None
    return "ok", mol.ToBinary()


def _gasteiger_charges(mol: Chem.Mol) -> tuple[np.ndarray, np.ndarray] | None:
    work = Chem.Mol(mol)
    if any(atom.GetTotalNumHs(includeNeighbors=False) > 0 for atom in work.GetAtoms()):
        work = Chem.AddHs(work, addCoords=True)
    try:
        AllChem.ComputeGasteigerCharges(work, throwOnParamFailure=True)
    except Exception:
        return None
    charges = np.array([float(a.GetProp("_GasteigerCharge")) for a in work.GetAtoms()], dtype=np.float64)
    if not np.isfinite(charges).all():
        return None
    coords = np.asarray(work.GetConformer().GetPositions(), dtype=np.float64)
    return coords, charges


def _gasteiger_for_blob(task: tuple[bytes, int]) -> tuple[np.ndarray, np.ndarray] | None:
    RDLogger.DisableLog("rdApp.*")
    blob, conf_id = task
    mol = Chem.Mol(blob)
    work = Chem.Mol(mol, confId=int(conf_id))
    if any(atom.GetTotalNumHs(includeNeighbors=False) > 0 for atom in work.GetAtoms()):
        work = Chem.AddHs(work, addCoords=True)
    try:
        AllChem.ComputeGasteigerCharges(work, throwOnParamFailure=True)
    except Exception:
        return None
    charges = np.array([float(a.GetProp("_GasteigerCharge")) for a in work.GetAtoms()], dtype=np.float64)
    if not np.isfinite(charges).all():
        return None
    coords = np.asarray(work.GetConformer().GetPositions(), dtype=np.float64)
    return coords, charges


def _mol_max(values: np.ndarray, mol_index: np.ndarray, n_mols: int) -> np.ndarray:
    best = np.full(n_mols, -np.inf, dtype=np.float64)
    np.maximum.at(best, mol_index, values.astype(np.float64))
    return best


def _mol_argmax_combo(
    combo: np.ndarray, mol_index: np.ndarray, n_mols: int
) -> tuple[np.ndarray, np.ndarray]:
    best_scores = np.full(n_mols, -np.inf, dtype=np.float64)
    best_conf = np.zeros(n_mols, dtype=np.int32)
    for conf_i, (m_i, val) in enumerate(zip(mol_index, combo)):
        m = int(m_i)
        v = float(val)
        if v > best_scores[m]:
            best_scores[m] = v
            best_conf[m] = conf_i
    return best_scores, best_conf


def _build_exclusion_query(
    query_shape: ShapeSet,
    query_mol: Chem.Mol,
    *,
    receptor_mol: Chem.Mol | None = None,
    receptor_mol2_text: str | None = None,
) -> ShapeQuery:
    base = ShapeQuery(query_shape)
    if receptor_mol is not None:
        return base.with_receptor(receptor_mol, cutoff=RECEPTOR_CUTOFF)
    if receptor_mol2_text is not None:
        coords, radii = _parse_mol2_heavy_atoms(receptor_mol2_text)
        if len(coords):
            q_pos = np.asarray(query_mol.GetConformer().GetPositions(), dtype=np.float64)
            q_heavy = np.array(
                [q_pos[a.GetIdx()] for a in query_mol.GetAtoms() if a.GetAtomicNum() > 1],
                dtype=np.float64,
            )
            diff = coords[:, None, :] - q_heavy[None, :, :]
            min_dist = np.sqrt(np.min(np.sum(diff * diff, axis=2), axis=1))
            keep = min_dist <= RECEPTOR_CUTOFF
            if np.any(keep):
                return base.with_exclusions(coords[keep], radii[keep])
    return base


def _build_consensus_query(templates: list[Chem.Mol]) -> tuple[ShapeQuery, ShapeSet]:
    q0_cid = templates[0].GetConformer().GetId()
    q0_shape = ShapeSet.from_rdkit([templates[0]], conf_ids=[q0_cid])
    aligned_shapes = [q0_shape]
    raw_shapes = [q0_shape]
    for tmpl in templates[1:]:
        cid = tmpl.GetConformer().GetId()
        t_shape = ShapeSet.from_rdkit([tmpl], conf_ids=[cid])
        raw_shapes.append(t_shape)
        res = overlay(q0_shape, t_shape, opt_param=0.5)
        moved = _transformed_mol(tmpl, res.transform[0])
        aligned_shapes.append(ShapeSet.from_rdkit([moved], conf_ids=[moved.GetConformer().GetId()]))
    consensus = ShapeQuery.from_consensus(aligned_shapes)
    multi = ShapeSet.from_rdkit(templates, conf_ids=[m.GetConformer().GetId() for m in templates])
    return consensus, multi


def evaluate_target(
    target: str,
    templates: list[Chem.Mol],
    active_smiles: list[str],
    inactive_smiles: list[str],
    *,
    n_confs: int,
    workers: int,
    pool=None,
    receptor_mol: Chem.Mol | None = None,
    receptor_mol2_text: str | None = None,
    include_multitemplate: bool = False,
) -> dict:
    t0 = time.perf_counter()
    query_mol = templates[0]
    q_cid = query_mol.GetConformer().GetId()
    ff_md = ColorForceField.mills_dean()

    q_pub = ShapeSet.from_rdkit([query_mol], conf_ids=[q_cid])
    q_md = ShapeSet.from_rdkit([query_mol], conf_ids=[q_cid], force_field=ff_md)
    q_excl = _build_exclusion_query(
        q_pub, query_mol, receptor_mol=receptor_mol, receptor_mol2_text=receptor_mol2_text
    )
    n_exclusions = 0 if q_excl.exclusions is None else len(q_excl.exclusions)
    ref_self = float(q_pub.self_overlap[0])

    q_consensus = q_multi = None
    if include_multitemplate and len(templates) > 1:
        q_consensus, q_multi = _build_consensus_query(templates)

    q_esp = _gasteiger_charges(query_mol)
    query_net_charge = int(Chem.GetFormalCharge(query_mol))

    all_smiles = [(s, 1, SEED + i) for i, s in enumerate(active_smiles)] + [
        (s, 0, SEED + i) for i, s in enumerate(inactive_smiles)
    ]
    prep_stats = {
        "actives": {"input": len(active_smiles), "kept": 0, "skipped_parse": 0, "skipped_empty": 0, "skipped_element": 0, "skipped_embed": 0},
        "inactives": {"input": len(inactive_smiles), "kept": 0, "skipped_parse": 0, "skipped_empty": 0, "skipped_element": 0, "skipped_embed": 0},
    }

    method_lists: dict[str, list[np.ndarray]] = {
        "pubchem_opt1": [],
        "pubchem_opt05": [],
        "pubchem_color_grad": [],
        "mills_dean_opt1": [],
        "mills_dean_opt05": [],
        "mills_dean_color_grad": [],
        "exclusions": [],
        "esp_rescore": [],
    }
    if q_consensus is not None:
        method_lists["consensus"] = []
    multi_chunks: list[np.ndarray] = []

    labels_parts: list[np.ndarray] = []
    total_confs = 0
    esp_skipped = 0

    own_pool = pool is None
    if own_pool:
        pool = multiprocessing.get_context("spawn").Pool(processes=workers)
    try:
        for start in range(0, len(all_smiles), CHUNK_MOLS):
            batch = all_smiles[start : start + CHUNK_MOLS]
            tasks = [(smi, n_confs, seed) for smi, _, seed in batch]
            embedded = pool.map(_embed_one, tasks, chunksize=8)

            blobs: list[bytes] = []
            mols: list[Chem.Mol] = []
            lbls: list[int] = []
            for (_, is_act, _), (status, blob) in zip(batch, embedded):
                bucket = prep_stats["actives" if is_act else "inactives"]
                if status == "ok" and blob is not None:
                    bucket["kept"] += 1
                    blobs.append(blob)
                    mols.append(Chem.Mol(blob))
                    lbls.append(is_act)
                else:
                    bucket[status] += 1

            if not mols:
                continue

            n_mols = len(mols)
            labels_parts.append(np.asarray(lbls, dtype=np.int32))
            db_pub = ShapeSet.from_rdkit(mols)
            db_md = ShapeSet.from_rdkit(mols, force_field=ff_md)
            total_confs += len(db_pub)
            mol_idx = db_pub.mol_index.astype(np.int32)

            r_pub1 = overlay(q_pub, db_pub, opt_param=1.0, scores_only=True)
            method_lists["pubchem_opt1"].append(_mol_max(r_pub1.combo, mol_idx, n_mols))

            r_pub05 = overlay(q_pub, db_pub, opt_param=0.5, scores_only=False)
            pub05_scores, best_conf_pos = _mol_argmax_combo(r_pub05.combo, mol_idx, n_mols)
            method_lists["pubchem_opt05"].append(pub05_scores)

            r_pub_cg = overlay(q_pub, db_pub, opt_param=0.5, color_gradient=True, scores_only=True)
            method_lists["pubchem_color_grad"].append(_mol_max(r_pub_cg.combo, mol_idx, n_mols))

            r_md1 = overlay(q_md, db_md, opt_param=1.0, scores_only=True)
            method_lists["mills_dean_opt1"].append(_mol_max(r_md1.combo, mol_idx, n_mols))

            r_md05 = overlay(q_md, db_md, opt_param=0.5, scores_only=True)
            method_lists["mills_dean_opt05"].append(_mol_max(r_md05.combo, mol_idx, n_mols))

            r_md_cg = overlay(q_md, db_md, opt_param=0.5, color_gradient=True, scores_only=True)
            method_lists["mills_dean_color_grad"].append(_mol_max(r_md_cg.combo, mol_idx, n_mols))

            clash_w = CLASH_WEIGHT if q_excl.exclusions is not None else 0.0
            r_excl = overlay(q_excl, db_pub, opt_param=0.5, clash_weight=clash_w, scores_only=True)
            clash = np.zeros_like(r_excl.combo) if r_excl.clash_overlap is None else r_excl.clash_overlap
            excl_metric = r_excl.combo - clash_w * (clash / ref_self)
            method_lists["exclusions"].append(_mol_max(excl_metric, mol_idx, n_mols))

            if q_consensus is not None and q_multi is not None:
                r_cons = overlay(q_consensus, db_pub, opt_param=0.5, scores_only=True)
                method_lists["consensus"].append(_mol_max(r_cons.combo, mol_idx, n_mols))

                r_multi = overlay_batch(q_multi, db_pub, opt_param=0.5, scores_only=True)
                t_best = np.empty((len(q_multi), n_mols), dtype=np.float64)
                for ti in range(len(q_multi)):
                    t_best[ti] = _mol_max(r_multi.combo[ti], mol_idx, n_mols)
                multi_chunks.append(t_best)

            esp_vals = np.zeros(n_mols, dtype=np.float64)
            if q_esp is not None:
                best_cids = db_pub.conf_id[best_conf_pos]
                charge_tasks = [(blobs[i], int(best_cids[i])) for i in range(n_mols)]
                charged = pool.map(_gasteiger_for_blob, charge_tasks, chunksize=32)
                valid_idx = []
                coords_parts = []
                charge_parts = []
                sizes = []
                tfms = []
                for i, pair in enumerate(charged):
                    if pair is None:
                        esp_skipped += 1
                        continue
                    c_xyz, c_q = pair
                    valid_idx.append(i)
                    coords_parts.append(c_xyz)
                    charge_parts.append(c_q)
                    sizes.append(len(c_xyz))
                    tfms.append(r_pub05.transform[best_conf_pos[i]])
                if valid_idx:
                    offsets = np.concatenate([[0], np.cumsum(sizes, dtype=np.uint32)]).astype(np.uint32)
                    gpu_esp = electrostatic_score(
                        q_esp[0], q_esp[1],
                        np.concatenate(coords_parts),
                        np.concatenate(charge_parts),
                        fit_offsets=offsets,
                        transform=np.asarray(tfms, dtype=np.float32),
                    )
                    for out_i, score_val in zip(valid_idx, gpu_esp):
                        esp_vals[out_i] = float(score_val)
            method_lists["esp_rescore"].append(pub05_scores + ESP_WEIGHT * esp_vals)
    finally:
        if own_pool:
            pool.close()
            pool.join()

    is_active = np.concatenate(labels_parts)
    metrics_by_method: dict[str, dict[str, float]] = {}
    for name, parts in method_lists.items():
        scores = np.concatenate(parts)
        metrics_by_method[name] = enrichment_metrics(scores, is_active)

    if multi_chunks:
        full_multi = np.concatenate(multi_chunks, axis=1)
        rrf_scores = reciprocal_rank_fusion(full_multi, k=RRF_K)
        metrics_by_method["multiquery_rrf"] = enrichment_metrics(rrf_scores, is_active)

    elapsed = time.perf_counter() - t0
    n_kept = len(is_active)
    n_act = int(is_active.sum())
    print(
        f"{target:10s} | {n_kept:6,d} mols ({n_act:4,d} act, {total_confs:7,d} confs, {len(templates):2d} tmpl, {n_exclusions:3d} excl) "
        f"| pub1={metrics_by_method['pubchem_opt1']['roc_auc']:.4f} "
        f"md05={metrics_by_method['mills_dean_opt05']['roc_auc']:.4f} "
        f"cg={metrics_by_method['pubchem_color_grad']['roc_auc']:.4f} "
        f"excl={metrics_by_method['exclusions']['roc_auc']:.4f} "
        f"esp={metrics_by_method['esp_rescore']['roc_auc']:.4f} "
        + (f"cons={metrics_by_method['consensus']['roc_auc']:.4f} rrf={metrics_by_method['multiquery_rrf']['roc_auc']:.4f} " if "consensus" in metrics_by_method else "")
        + f"({elapsed:.1f}s)",
        flush=True,
    )
    act_same_sign, act_exact = _formal_charge_match_fracs(active_smiles, query_net_charge)
    inact_same_sign, inact_exact = _formal_charge_match_fracs(inactive_smiles, query_net_charge)
    return {
        "target": target,
        "templates": len(templates),
        "query_net_charge": query_net_charge,
        "active_same_sign_charge_frac": act_same_sign,
        "inactive_same_sign_charge_frac": inact_same_sign,
        "active_exact_charge_frac": act_exact,
        "inactive_exact_charge_frac": inact_exact,
        "exclusion_atoms": n_exclusions,
        "molecules": n_kept,
        "actives": n_act,
        "inactives": n_kept - n_act,
        "conformers": total_confs,
        "esp_skipped": esp_skipped,
        "prep_stats": prep_stats,
        "methods": metrics_by_method,
    }


def _formal_charge_match_fracs(smiles_list: list[str], query_charge: int) -> tuple[float, float]:
    total = 0
    same_sign = 0
    exact = 0
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        q = int(Chem.GetFormalCharge(mol))
        total += 1
        if q == query_charge:
            exact += 1
        if (q == 0 and query_charge == 0) or (q * query_charge > 0):
            same_sign += 1
    if total == 0:
        return 0.0, 0.0
    return same_sign / total, exact / total


def _parse_smi_lines(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        parts = line.split()
        if parts:
            out.append(parts[0])
    return out


def _git_revision() -> str:
    proc = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=HERE
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"


def _ensure_lit_pcba_tarball(archive: Path | None = None) -> Path:
    if archive is not None:
        if not archive.exists() or archive.stat().st_size == 0:
            raise FileNotFoundError(f"LIT-PCBA archive not found: {archive}")
        return archive
    cache_path = HERE / ".cache" / "lit_pcba" / "full_data.tgz"
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    part = cache_path.with_suffix(".tgz.tmp")
    with urllib.request.urlopen(LIT_PCBA_URL, timeout=120) as resp:
        part.write_bytes(resp.read())
    part.replace(cache_path)
    return cache_path


def _ensure_dude_targets(targets: list[str], cache_root: Path | None = None) -> None:
    import gzip

    root = cache_root if cache_root is not None else HERE / ".cache" / "dude"
    missing: dict[str, tuple[str, str]] = {}
    for target in targets:
        tdir = root / target
        for fname in DUDE_REQUIRED_FILES:
            dest = tdir / fname
            if not (dest.exists() and dest.stat().st_size > 0):
                missing[f"targets/{target}/{fname}"] = (target, fname)
    if not missing:
        return

    still_missing: dict[str, tuple[str, str]] = {}
    for member_name, (target, fname) in missing.items():
        dest = root / target / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = DUDE_URL.format(target=target, filename=fname)
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                data = resp.read()
            if data and b"<html" not in data[:200].lower():
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                continue
        except Exception:
            pass
        still_missing[member_name] = (target, fname)

    if not still_missing:
        return

    req = urllib.request.Request(DUDE_FIGSHARE_URL)
    with urllib.request.urlopen(req, timeout=60) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if member.name in still_missing:
                    target, fname = still_missing.pop(member.name)
                    dest = root / target / fname
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        tmp = dest.with_suffix(dest.suffix + ".tmp")
                        tmp.write_bytes(extracted.read())
                        tmp.replace(dest)
                    if not still_missing:
                        break

    ampc_key = "targets/ampc/actives_final.ism"
    if ampc_key in still_missing:
        dest = root / "ampc" / "actives_final.ism"
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(DUDE_AMPC_WAYBACK_URL, timeout=30) as resp:
            raw = resp.read()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        if raw and b"<html" not in raw[:200].lower():
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(raw)
            tmp.replace(dest)
            still_missing.pop(ampc_key, None)

    if still_missing:
        names = ", ".join(sorted(still_missing))
        raise FileNotFoundError(f"Could not download required DUD-E files: {names}")


def _checkpoint_path(
    study: str,
    target: str,
    n_confs: int,
    *,
    clash_weight: float = CLASH_WEIGHT,
    receptor_cutoff: float = RECEPTOR_CUTOFF,
    esp_weight: float = ESP_WEIGHT,
    rrf_k: float = RRF_K,
    revision: str | None = None,
) -> Path:
    rev = _git_revision() if revision is None else revision
    safe_rev = "".join(c if c.isalnum() or c in "-_." else "_" for c in rev)
    return (
        HERE
        / ".cache"
        / "validation_checkpoints"
        / (
            f"{study}-{target}-c{n_confs}-s{SEED}-m{ETKDG_MAX_ITERS}"
            f"-cw{clash_weight:g}-rc{receptor_cutoff:g}-ew{esp_weight:g}-rk{rrf_k:g}"
            f"-mr{safe_rev}-rd{rdkit.__version__}.json"
        )
    )


def _load_checkpoint(study: str, target: str, n_confs: int, *, recompute: bool) -> dict | None:
    if recompute:
        return None
    path = _checkpoint_path(study, target, n_confs)
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save_checkpoint(study: str, target: str, n_confs: int, row: dict) -> None:
    path = _checkpoint_path(study, target, n_confs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_lit_pcba(
    targets: list[str],
    n_confs: int,
    workers: int,
    *,
    recompute: bool = False,
    archive: Path | None = None,
) -> dict:
    tar_path = _ensure_lit_pcba_tarball(archive)
    rows = []
    with multiprocessing.get_context("spawn").Pool(processes=workers) as pool:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = {m.name: m for m in tf.getmembers() if m.isfile()}
            for target in targets:
                cached = _load_checkpoint("lit-pcba", target, n_confs, recompute=recompute)
                if cached is not None:
                    print(f"{target:10s} | loaded from checkpoint", flush=True)
                    rows.append(cached)
                    continue
                act_text = tf.extractfile(members[f"{target}/actives.smi"]).read().decode("utf-8", "replace")
                inact_text = tf.extractfile(members[f"{target}/inactives.smi"]).read().decode("utf-8", "replace")
                lig_names = sorted(k for k in members if k.startswith(f"{target}/") and k.endswith("_ligand.mol2"))
                templates = []
                primary_protein_name = None
                for lname in lig_names:
                    ltxt = tf.extractfile(members[lname]).read().decode("utf-8", "replace")
                    mol = Chem.MolFromMol2Block(ltxt, sanitize=True, removeHs=False)
                    if mol is None or mol.GetNumConformers() == 0:
                        continue
                    if primary_protein_name is None:
                        cand = lname.replace("_ligand.mol2", "_protein.mol2")
                        if cand in members:
                            primary_protein_name = cand
                    templates.append(mol)
                if not templates:
                    raise RuntimeError(f"{target}: no valid ligand MOL2 files")
                prot_text = (
                    tf.extractfile(members[primary_protein_name]).read().decode("utf-8", "replace")
                    if primary_protein_name
                    else None
                )
                prot_mol = (
                    Chem.MolFromMol2Block(prot_text, sanitize=False, removeHs=False)
                    if prot_text is not None
                    else None
                )
                row = evaluate_target(
                    target,
                    templates,
                    _parse_smi_lines(act_text),
                    _parse_smi_lines(inact_text),
                    n_confs=n_confs,
                    workers=workers,
                    pool=pool,
                    receptor_mol=prot_mol,
                    receptor_mol2_text=prot_text,
                    include_multitemplate=True,
                )
                _save_checkpoint("lit-pcba", target, n_confs, row)
                rows.append(row)

    present_methods = [m for m in LIT_PCBA_METHODS if any(m in r["methods"] for r in rows)]
    return _package_report("LIT-PCBA", "lit-pcba", present_methods, rows, n_confs)


def _load_dude_actives_smiles(target_dir: Path) -> list[str]:
    ism = target_dir / "actives_final.ism"
    if ism.exists() and ism.stat().st_size > 0:
        return _parse_smi_lines(ism.read_text(encoding="utf-8", errors="replace"))
    sdf_gz = target_dir / "actives_final.sdf.gz"
    if sdf_gz.exists() and sdf_gz.stat().st_size > 0:
        import gzip

        smiles = []
        with gzip.open(sdf_gz, "rb") as fh:
            suppl = Chem.ForwardSDMolSupplier(fh, sanitize=True, removeHs=True)
            for mol in suppl:
                if mol is not None:
                    smiles.append(Chem.MolToSmiles(mol))
        return smiles
    raise FileNotFoundError(f"No actives file found in {target_dir}")


def run_dude(targets: list[str], n_confs: int, workers: int, *, recompute: bool = False) -> dict:
    _ensure_dude_targets(targets)
    rows = []
    with multiprocessing.get_context("spawn").Pool(processes=workers) as pool:
        for target in targets:
            cached = _load_checkpoint("dude-ablations", target, n_confs, recompute=recompute)
            if cached is not None:
                print(f"{target:10s} | loaded from checkpoint", flush=True)
                rows.append(cached)
                continue
            tdir = HERE / ".cache" / "dude" / target
            mol2_path = tdir / "crystal_ligand.mol2"
            pdb_path = tdir / "receptor.pdb"
            dec_path = tdir / "decoys_final.ism"
            if not (mol2_path.exists() and pdb_path.exists() and dec_path.exists()):
                raise FileNotFoundError(f"Missing cached DUD-E files for {target} under {tdir}")
            query_mol = Chem.MolFromMol2Block(mol2_path.read_text(encoding="utf-8", errors="replace"), sanitize=True, removeHs=False)
            if query_mol is None or query_mol.GetNumConformers() == 0:
                raise ValueError(f"{target}: invalid crystal_ligand.mol2")
            receptor_mol = Chem.MolFromPDBFile(str(pdb_path), sanitize=False, removeHs=False)
            if receptor_mol is None:
                raise ValueError(f"{target}: invalid receptor.pdb")
            act_smiles = _load_dude_actives_smiles(tdir)
            dec_smiles = _parse_smi_lines(dec_path.read_text(encoding="utf-8", errors="replace"))
            row = evaluate_target(
                target,
                [query_mol],
                act_smiles,
                dec_smiles,
                n_confs=n_confs,
                workers=workers,
                pool=pool,
                receptor_mol=receptor_mol,
                include_multitemplate=False,
            )
            _save_checkpoint("dude-ablations", target, n_confs, row)
            rows.append(row)
    return _package_report("DUD-E", "dude-ablations", list(DUDE_METHODS), rows, n_confs)


def _package_report(dataset: str, study: str, methods: list[str], rows: list[dict], n_confs: int) -> dict:
    commit = _git_revision()
    return {
        "kind": "validation",
        "dataset": dataset,
        "study": study,
        "date": datetime.date.today().isoformat(),
        "confs_per_mol": n_confs,
        "seed": SEED,
        "etkdg_max_iterations": ETKDG_MAX_ITERS,
        "etkdg_fallback_max_iterations": ETKDG_FALLBACK_MAX_ITERS,
        "bedroc_alpha": BEDROC_ALPHA,
        "ef_fractions": list(EF_FRACTIONS),
        "clash_weight": CLASH_WEIGHT,
        "receptor_cutoff_angstrom": RECEPTOR_CUTOFF,
        "esp_weight": ESP_WEIGHT,
        "rrf_k": RRF_K,
        "methods": methods,
        "versions": {
            "moloverlay": commit,
            "rdkit": rdkit.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "machine": {
            "gpu": moloverlay.device_name(),
            "macos": platform.mac_ver()[0],
        },
        "targets": rows,
    }


def markdown(report: dict) -> str:
    dataset = report["dataset"]
    methods = report["methods"]
    targets = report["targets"]
    baseline = "pubchem_opt1" if "pubchem_opt1" in methods else methods[0]
    subset_note = ""
    if report.get("study") == "lit-pcba" and len(targets) < len(LIT_PCBA_ALL):
        names = [r["target"] for r in targets]
        subset_note = (
            f" Covers {len(targets)} of {len(LIT_PCBA_ALL)} LIT-PCBA targets ({', '.join(names)})"
            " with zero molecule subsampling per target; pass `--lit-pcba-targets all` for all 15 targets."
        )
    lines = [
        f"# {dataset} virtual screening validation and ablations, {report['date']}",
        "",
        f"moloverlay `{report['versions']['moloverlay']}` with RDKit {report['versions']['rdkit']} on {len(targets)} {dataset} targets.",
        f"Each target embeds all molecules with zero subsampling ({report['confs_per_mol']} ETKDGv3 conformers/mol, seed `0x{report['seed']:X}`).{subset_note}",
        "This report evaluates deterministic virtual screening enrichment only. Host throughput timings are omitted.",
        "",
        "## Dataset coverage",
        "",
        "| Target | Templates | Query charge | Exclusion atoms | Molecules | Actives | Inactives | Conformers | ESP skipped |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in targets:
        lines.append(
            f"| {row['target']} | {row['templates']} | {row.get('query_net_charge', 0):+d} | {row['exclusion_atoms']} | {row['molecules']:,}"
            f" | {row['actives']:,} | {row['inactives']:,} | {row['conformers']:,} | {row['esp_skipped']:,} |"
        )

    lines.extend([
        "",
        "## Mean enrichment across targets",
        "",
        f"Deltas are relative to `{baseline}` (default shape-only optimization, ranked by best TanimotoCombo per molecule).",
        "",
        "| Method | Targets | Mean ROC-AUC | Delta ROC-AUC | Mean BEDROC(20) | Delta BEDROC(20) | Mean EF1% | Delta EF1% | Mean EF5% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for m in methods:
        valid = [r for r in targets if m in r["methods"] and baseline in r["methods"]]
        if not valid:
            continue
        auc = float(np.mean([r["methods"][m]["roc_auc"] for r in valid]))
        d_auc = float(np.mean([r["methods"][m]["roc_auc"] - r["methods"][baseline]["roc_auc"] for r in valid]))
        bed = float(np.mean([r["methods"][m]["bedroc_20"] for r in valid]))
        d_bed = float(np.mean([r["methods"][m]["bedroc_20"] - r["methods"][baseline]["bedroc_20"] for r in valid]))
        ef1 = float(np.mean([r["methods"][m]["ef_1pct"] for r in valid]))
        d_ef1 = float(np.mean([r["methods"][m]["ef_1pct"] - r["methods"][baseline]["ef_1pct"] for r in valid]))
        ef5 = float(np.mean([r["methods"][m]["ef_5pct"] for r in valid]))
        lines.append(
            f"| `{m}` | {len(valid)} | {auc:.4f} | {d_auc:+.4f} | {bed:.4f} | {d_bed:+.4f} | {ef1:.2f} | {d_ef1:+.2f} | {ef5:.2f} |"
        )

    for metric_key, heading, fmt in (
        ("roc_auc", "Per-target ROC-AUC", "{:.4f}"),
        ("bedroc_20", "Per-target BEDROC(20)", "{:.4f}"),
        ("ef_1pct", "Per-target EF1%", "{:.2f}"),
    ):
        lines.extend([
            "",
            f"## {heading}",
            "",
            "| Target | " + " | ".join(f"`{m}`" for m in methods) + " |",
            "| --- | " + " | ".join("---" for _ in methods) + " |",
        ])
        for row in targets:
            cells = [
                fmt.format(row["methods"][m][metric_key]) if m in row["methods"] else "-"
                for m in methods
            ]
            lines.append(f"| {row['target']} | " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "## Methodology notes",
        "",
        f"- **Receptor exclusions (`exclusions`):** built with `ShapeQuery.with_receptor(..., cutoff={report['receptor_cutoff_angstrom']:g})` (falling back to heavy-atom MOL2 parsing when RDKit rejects a protein file), optimized with `opt_param=0.5, clash_weight={report['clash_weight']:g}`, and ranked by `combo - {report['clash_weight']:g} * clash_overlap / query_self_overlap`.",
        f"- **Electrostatic rescoring (`esp_rescore`):** evaluates GPU-transformed `electrostatic_score` (Gasteiger charges, verified against `espsim` within `4e-6`) on each molecule's best `pubchem_opt05` pose and ranks by `combo + {report['esp_weight']:g} * esp_tanimoto`. Because unscreened Coulomb-Gaussian ESP includes the net monopole term, formal-charge differences between input queries, actives, and inactives can strongly shift scores without uniform pH protonation standardization; on neutral queries, ESP rescoring varies by target.",
    ])
    if "consensus" in methods:
        lines.append(
            f"- **Multi-template queries (`consensus` vs `multiquery_rrf`):** `consensus` aligns all valid co-crystal templates onto template 0 with `overlay(..., opt_param=0.5)` and combines them into one `ShapeQuery.from_consensus` (single-query screening cost), while `multiquery_rrf` screens all templates independently and fuses ranks with `k={report['rrf_k']:g}`."
        )
    if any("active_same_sign_charge_frac" in row for row in targets):
        lines.extend([
            "",
            "## Input formal-charge alignment (raw input protonation)",
            "",
            "Share of input molecules whose formal charge matches the query's charge sign (`0` for neutral queries, same sign for charged queries) or exact formal charge.",
            "",
            "| Target | Query charge | Actives same sign | Actives exact | Inactives same sign | Inactives exact |",
            "| --- | --- | --- | --- | --- | --- |",
        ])
        for row in targets:
            if "active_same_sign_charge_frac" not in row:
                continue
            lines.append(
                f"| {row['target']} | {row.get('query_net_charge', 0):+d}"
                f" | {row['active_same_sign_charge_frac']:.1%} | {row['active_exact_charge_frac']:.1%}"
                f" | {row['inactive_same_sign_charge_frac']:.1%} | {row['inactive_exact_charge_frac']:.1%} |"
            )
    return "\n".join(lines) + "\n"


def run_self_test() -> None:
    labels = np.array([1] * 20 + [0] * 180, dtype=np.int32)
    perfect = np.linspace(1.0, 0.0, 200)
    m = enrichment_metrics(perfect, labels)
    assert abs(m["roc_auc"] - 1.0) < 1e-12
    assert abs(m["ef_1pct"] - 10.0) < 1e-12

    mat = np.array([[0.9, 0.5, 0.1], [0.8, 0.7, 0.2]], dtype=np.float64)
    rrf = reciprocal_rank_fusion(mat, k=60.0)
    assert rrf[0] > rrf[1] > rrf[2]
    assert abs(rrf[0] - 2.0 / 61.0) < 1e-12

    mol2_sample = "\n".join([
        "@<TRIPOS>MOLECULE",
        "test",
        "@<TRIPOS>ATOM",
        "1 CA 1.0 2.0 3.0 C.3 1 ALA 0.0",
        "2 H1 1.5 2.5 3.5 H 1 ALA 0.0",
        "3 O1 4.0 5.0 6.0 O.2 1 ALA 0.0",
        "@<TRIPOS>BOND",
    ])
    coords, radii = _parse_mol2_heavy_atoms(mol2_sample)
    assert coords.shape == (2, 3)
    assert np.allclose(radii, [BONDI_RADII[6], BONDI_RADII[8]])
    print("self-test passed")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic Stage 2 virtual screening validation and ablations.")
    parser.add_argument("--study", choices=("dude", "lit-pcba", "all"), default="all")
    parser.add_argument("--dude-targets", nargs="+", default=list(DUDE_TARGETS), choices=DUDE_TARGETS)
    parser.add_argument("--lit-pcba-targets", nargs="+", default=list(LIT_PCBA_COMPACT), choices=(*LIT_PCBA_ALL, "all"))
    parser.add_argument("--lit-pcba-archive", type=Path, default=None)
    parser.add_argument("--confs", type=int, default=DEFAULT_CONFS)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    def _write_study(suffix: str, report: dict) -> None:
        if args.no_write:
            return
        out = HERE / "results" / f"{report['date']}-{suffix}"
        out.parent.mkdir(exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}", flush=True)

    if args.study in ("lit-pcba", "all"):
        lit_targets = list(LIT_PCBA_ALL) if "all" in args.lit_pcba_targets else args.lit_pcba_targets
        _write_study(
            "lit-pcba-validation",
            run_lit_pcba(lit_targets, args.confs, args.workers, recompute=args.recompute, archive=args.lit_pcba_archive),
        )
    if args.study in ("dude", "all"):
        _write_study("dude-ablations", run_dude(args.dude_targets, args.confs, args.workers, recompute=args.recompute))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

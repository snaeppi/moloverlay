from __future__ import annotations

import argparse
import datetime
import json
import multiprocessing
import os
import pickle
import platform
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem, rdShapeAlign
from rdkit.ML.Scoring import Scoring

import moloverlay
from moloverlay import ShapeSet, overlay
from moloverlay._rdkit_io import BONDI_RADII

DIVERSE_TARGETS = ("akt1", "ampc", "cp3a4", "cxcr4", "gcr", "hivpr", "hivrt", "kif11")
DEFAULT_CONFS = 10
SEED = 0xF00D
BEDROC_ALPHA = 20.0
EF_FRACTIONS = (0.01, 0.05)
MOL_BATCH = 4000
RDKIT_CHUNK = 128
HERE = Path(__file__).parent
DUDE_URL = "https://dude.docking.org/targets/{target}/{filename}"
MEASURES = ("shape", "color", "combo")
ABLATION_OPT_PARAMS = (0.5,)
ABS_DELTA_EDGES = (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 2.0)


def _fetch(target: str, filename: str, cache_dir: Path) -> Path:
    dest = cache_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = DUDE_URL.format(target=target, filename=filename)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    tmp.replace(dest)
    return dest


def _parse_ism(path: Path) -> list[str]:
    smiles = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if parts:
            smiles.append(parts[0])
    return smiles


def _embed_one(task: tuple[str, int, int]) -> tuple[str, bytes | None]:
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
    AllChem.EmbedMultipleConfs(mol, n_confs, params)
    if mol.GetNumConformers() == 0:
        params.useRandomCoords = True
        AllChem.EmbedMultipleConfs(mol, n_confs, params)
    if mol.GetNumConformers() == 0:
        return "skipped_embed", None
    return "ok", mol.ToBinary()


def _embed_list(smiles_list: list[str], n_confs: int, pool) -> tuple[list[bytes], dict[str, int]]:
    tasks = [(s, n_confs, SEED + i) for i, s in enumerate(smiles_list)]
    results = pool.map(_embed_one, tasks, chunksize=32) if pool else [_embed_one(t) for t in tasks]
    counts = {
        "input": len(smiles_list),
        "kept": 0,
        "skipped_parse": 0,
        "skipped_empty": 0,
        "skipped_element": 0,
        "skipped_embed": 0,
    }
    blobs = []
    for status, blob in results:
        if status == "ok":
            counts["kept"] += 1
            blobs.append(blob)
        else:
            counts[status] += 1
    return blobs, counts


def load_target(target: str, n_confs: int, workers: int) -> tuple[Chem.Mol, list[Chem.Mol], np.ndarray, dict]:
    cache_dir = HERE / ".cache" / "dude" / target
    mol2_path = _fetch(target, "crystal_ligand.mol2", cache_dir)
    act_path = _fetch(target, "actives_final.ism", cache_dir)
    dec_path = _fetch(target, "decoys_final.ism", cache_dir)

    query_mol = Chem.MolFromMol2Block(mol2_path.read_text(), sanitize=True, removeHs=False)
    if query_mol is None or query_mol.GetNumConformers() == 0 or not query_mol.GetConformer().Is3D():
        raise ValueError(f"{target}: invalid crystal_ligand.mol2")

    embed_cache = cache_dir / f"embedded-c{n_confs}-s{SEED}-rd{rdkit.__version__}.pkl"
    if embed_cache.exists():
        payload = pickle.loads(embed_cache.read_bytes())
        act_blobs, dec_blobs, stats = payload["actives"], payload["decoys"], payload["stats"]
    else:
        act_smiles = _parse_ism(act_path)
        dec_smiles = _parse_ism(dec_path)
        with multiprocessing.Pool(workers) as pool:
            act_blobs, act_stats = _embed_list(act_smiles, n_confs, pool)
            dec_blobs, dec_stats = _embed_list(dec_smiles, n_confs, pool)
        stats = {"actives": act_stats, "decoys": dec_stats}
        embed_cache.write_bytes(pickle.dumps({"actives": act_blobs, "decoys": dec_blobs, "stats": stats}))

    mols = [Chem.Mol(b) for b in act_blobs] + [Chem.Mol(b) for b in dec_blobs]
    is_active = np.array([1] * len(act_blobs) + [0] * len(dec_blobs), dtype=np.int32)
    return query_mol, mols, is_active, stats


def score_metal(
    query_mol: Chem.Mol, mols: list[Chem.Mol], opt_param: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    query = ShapeSet.from_rdkit([query_mol], conf_ids=[query_mol.GetConformer().GetId()])
    mol_indices, shape_parts, color_parts = [], [], []
    for start in range(0, len(mols), MOL_BATCH):
        chunk = mols[start : start + MOL_BATCH]
        db = ShapeSet.from_rdkit(chunk)
        res = overlay(query, db, opt_param=opt_param, scores_only=True)
        mol_indices.append(db.mol_index.astype(np.int32) + start)
        shape_parts.append(res.shape_tanimoto.astype(np.float64))
        color_parts.append(res.color_tanimoto.astype(np.float64))
    return (
        np.concatenate(mol_indices),
        np.column_stack([np.concatenate(shape_parts), np.concatenate(color_parts)]),
    )


_RDKIT_QUERY = None


def _rdkit_init(query_blob: bytes) -> None:
    global _RDKIT_QUERY
    _RDKIT_QUERY = Chem.Mol(query_blob)


def _rdkit_chunk(mol_blobs: list[bytes]) -> list[tuple[float, float]]:
    q_cid = _RDKIT_QUERY.GetConformer().GetId()
    reference = rdShapeAlign.PrepareConformer(_RDKIT_QUERY, q_cid)
    scores = []
    for blob in mol_blobs:
        mol = Chem.Mol(blob)
        for conf in mol.GetConformers():
            probe = rdShapeAlign.PrepareConformer(mol, conf.GetId())
            s, c = rdShapeAlign.AlignShapes(reference, probe)[:2]
            scores.append((float(s), float(c)))
    return scores


def score_rdkit(
    target: str, query_mol: Chem.Mol, mols: list[Chem.Mol], n_confs: int, workers: int, recompute: bool = False
) -> np.ndarray:
    cache = HERE / ".cache" / "dude" / target / f"rdkit-c{n_confs}-s{SEED}-rd{rdkit.__version__}.npy"
    if not recompute and cache.exists():
        return np.load(cache)
    blobs = [m.ToBinary() for m in mols]
    tasks = [blobs[i : i + RDKIT_CHUNK] for i in range(0, len(blobs), RDKIT_CHUNK)]
    with multiprocessing.Pool(workers, initializer=_rdkit_init, initargs=(query_mol.ToBinary(),)) as pool:
        chunks = pool.map(_rdkit_chunk, tasks, chunksize=1)
    scores = np.array([row for chunk in chunks for row in chunk], dtype=np.float64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, scores)
    return scores


def aggregate_molecule_max(
    conf_scores: np.ndarray, mol_index: np.ndarray, n_mols: int
) -> dict[str, np.ndarray]:
    shape_c = conf_scores[:, 0]
    color_c = conf_scores[:, 1]
    combo_c = shape_c + color_c
    out = {}
    for name, vals in (("shape", shape_c), ("color", color_c), ("combo", combo_c)):
        best = np.full(n_mols, -np.inf, dtype=np.float64)
        np.maximum.at(best, mol_index, vals)
        out[name] = best
    return out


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


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=r)
    return (sums / counts)[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def abs_delta_histogram(delta: np.ndarray) -> list[int]:
    """Count absolute per-conformer differences in the decade bins of ``ABS_DELTA_EDGES``.

    Bin ``i`` holds differences in ``[edge[i], edge[i + 1])``, and the last bin is closed.
    """
    counts, _ = np.histogram(np.abs(delta), bins=list(ABS_DELTA_EDGES))
    counts = counts.astype(np.int64)
    counts[-1] += int(np.sum(np.abs(delta) > ABS_DELTA_EDGES[-1]))
    return [int(c) for c in counts]


def ablate_opt_param(
    query_mol: Chem.Mol,
    mols: list[Chem.Mol],
    mol_index: np.ndarray,
    is_active: np.ndarray,
    baseline_rdkit: np.ndarray,
    opt_params: Sequence[float],
) -> list[dict]:
    """Enrichment at each ``opt_param``, against RDKit's default ``opt_param = 1.0``.

    RDKit at its default is the reference every row compares with, because that
    is what a user gets from `rdShapeAlign.AlignShapes` without arguments.
    """
    n_mols = len(mols)
    reference = aggregate_molecule_max(baseline_rdkit, mol_index, n_mols)
    rows = []
    for opt_param in opt_params:
        _, conf_scores = score_metal(query_mol, mols, opt_param)
        ours = aggregate_molecule_max(conf_scores, mol_index, n_mols)
        measures = {}
        for name in MEASURES:
            ours_metrics = enrichment_metrics(ours[name], is_active)
            base_metrics = enrichment_metrics(reference[name], is_active)
            measures[name] = {
                "moloverlay": ours_metrics,
                "rdkit_default": base_metrics,
                "delta": {k: ours_metrics[k] - base_metrics[k] for k in ours_metrics},
            }
        rows.append({"opt_param": opt_param, "enrichment": measures})
    return rows


def compare_target(
    target: str,
    query_mol: Chem.Mol,
    mols: list[Chem.Mol],
    mol_index: np.ndarray,
    is_active: np.ndarray,
    stats: dict,
    ours_conf: np.ndarray,
    theirs_conf: np.ndarray,
) -> dict:
    n_mols = len(mols)
    ours_mol = aggregate_molecule_max(ours_conf, mol_index, n_mols)
    theirs_mol = aggregate_molecule_max(theirs_conf, mol_index, n_mols)

    conf_ids = np.array([c.GetId() for m in mols for c in m.GetConformers()], dtype=np.int32)
    metrics = {}
    conformer_agreement = {}
    for idx, name in enumerate(MEASURES):
        m_ours = enrichment_metrics(ours_mol[name], is_active)
        m_theirs = enrichment_metrics(theirs_mol[name], is_active)
        metrics[name] = {
            "moloverlay": m_ours,
            "rdkit": m_theirs,
            "delta": {k: m_ours[k] - m_theirs[k] for k in m_ours},
            "molecule_spearman": spearman(ours_mol[name], theirs_mol[name]),
        }
        if name == "combo":
            a = ours_conf[:, 0] + ours_conf[:, 1]
            b = theirs_conf[:, 0] + theirs_conf[:, 1]
            upper = 2.0
        else:
            a = ours_conf[:, idx]
            b = theirs_conf[:, idx]
            upper = 1.0
        delta = a - b
        bad = int(np.sum(~np.isfinite(a) | (a < 0) | (a > upper)))
        worst = np.argsort(-np.abs(delta), kind="stable")[:5]
        top_outliers = [
            {
                "mol_index": int(mol_index[k]),
                "conf_id": int(conf_ids[k]),
                "is_active": bool(is_active[int(mol_index[k])]),
                "smiles": Chem.MolToSmiles(Chem.RemoveHs(mols[int(mol_index[k])])),
                "moloverlay": float(a[k]),
                "rdkit": float(b[k]),
                "delta": float(delta[k]),
            }
            for k in worst
        ]
        conformer_agreement[name] = {
            "pairs": len(delta),
            "mean_abs_error": float(np.abs(delta).mean()),
            "within_1e-4": float(np.mean(np.abs(delta) < 1e-4)),
            "within_0.01": float(np.mean(np.abs(delta) <= 0.01)),
            "within_0.02": float(np.mean(np.abs(delta) <= 0.02)),
            "min_delta": float(delta.min()),
            "max_delta": float(delta.max()),
            "abs_delta_edges": list(ABS_DELTA_EDGES),
            "abs_delta_histogram": abs_delta_histogram(delta),
            "bad_scores": bad,
            "top_outliers": top_outliers,
        }

    return {
        "target": target,
        "query_heavy_atoms": int(sum(1 for a in query_mol.GetAtoms() if a.GetAtomicNum() > 1)),
        "molecules": n_mols,
        "actives": int(is_active.sum()),
        "decoys": int((1 - is_active).sum()),
        "conformers": len(ours_conf),
        "prep_stats": stats,
        "enrichment": metrics,
        "conformer_agreement": conformer_agreement,
    }


def run_self_test() -> None:
    n_act, n_dec = 50, 450
    labels = np.array([1] * n_act + [0] * n_dec, dtype=np.int32)
    perfect = np.concatenate([np.linspace(0.99, 0.50, n_act), np.linspace(0.49, 0.05, n_dec)])
    m_perf = enrichment_metrics(perfect, labels)
    assert abs(m_perf["roc_auc"] - 1.0) < 1e-12, m_perf
    assert abs(m_perf["bedroc_20"] - 1.0) < 1e-12, m_perf
    assert abs(m_perf["ef_1pct"] - 10.0) < 1e-12, m_perf
    assert abs(m_perf["ef_5pct"] - 10.0) < 1e-12, m_perf

    inverted = -perfect
    m_inv = enrichment_metrics(inverted, labels)
    assert abs(m_inv["roc_auc"] - 0.0) < 1e-12, m_inv
    assert m_inv["bedroc_20"] < 1e-6, m_inv
    assert m_inv["ef_1pct"] == 0.0 and m_inv["ef_5pct"] == 0.0, m_inv

    tied = np.full(len(labels), 0.5)
    m_tied = enrichment_metrics(tied, labels)
    assert 0.40 <= m_tied["roc_auc"] <= 0.60, m_tied

    mixed_labels = np.zeros(200, dtype=np.int32)
    active_ranks = [0, 2, 5, 19, 30, 50, 80, 120, 150, 190]
    mixed_labels[active_ranks] = 1
    mixed_scores = np.linspace(1.0, 0.01, 200)
    m_mix = enrichment_metrics(mixed_scores, mixed_labels)
    order = np.argsort(-mixed_scores, kind="stable")
    ranked_labels = mixed_labels[order]
    decoys_below = 0
    total_pairs = 0
    seen_decoys_from_bottom = 0
    for lbl in ranked_labels[::-1]:
        if lbl == 0:
            seen_decoys_from_bottom += 1
        else:
            decoys_below += seen_decoys_from_bottom
            total_pairs += 190
    expected_auc = decoys_below / total_pairs
    assert abs(m_mix["roc_auc"] - expected_auc) < 1e-12, (m_mix["roc_auc"], expected_auc)

    conf_scores = np.array([[0.9, 0.1], [0.7, 0.8], [0.6, 0.6]], dtype=np.float64)
    mol_idx = np.array([0, 0, 1], dtype=np.int32)
    agg = aggregate_molecule_max(conf_scores, mol_idx, 2)
    assert agg["shape"].tolist() == [0.9, 0.6]
    assert agg["color"].tolist() == [0.8, 0.6]
    assert abs(agg["combo"][0] - 1.5) < 1e-12

    delta = np.array([0.0, -5e-8, 2e-6, -2e-6, 0.03, -0.5, 2.0])
    assert abs_delta_histogram(delta) == [2, 0, 2, 0, 0, 0, 1, 2]
    print("self-test passed")


def markdown(report: dict) -> str:
    targets = report["targets"]
    names = [row["target"] for row in targets]
    cmd = "uv run python benchmarks/enrichment.py"
    if tuple(names) != DIVERSE_TARGETS:
        cmd += " --targets " + " ".join(names)
    missing = [t for t in DIVERSE_TARGETS if t not in names]
    subset_note = (
        f" This run covers {len(names)} of the {len(DIVERSE_TARGETS)} DUD-E diverse targets"
        f" ({', '.join(names)}) with zero molecule subsampling."
        f" The remaining targets ({', '.join(missing)}) are runnable with `--targets`."
        if missing
        else ""
    )
    lines = [
        f"# Virtual screening enrichment against RDKit on DUD-E, {report['date']}",
        "",
        f"moloverlay `{report['versions']['moloverlay']}` against RDKit {report['versions']['rdkit']} `rdShapeAlign.AlignShapes` on {len(targets)} DUD-E diverse targets.",
        f"Generated by `{cmd}`. Each target scores {report['confs_per_mol']} ETKDGv3 conformers per molecule against the crystal ligand.{subset_note}",
        "This report measures virtual screening enrichment and ranking equivalence only. Host throughput timings are omitted because the machine ran under background load.",
        "",
        "## Dataset",
        "",
        "| Target | Query heavy atoms | Molecules | Actives | Decoys | Conformers | Skipped |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in targets:
        p = row["prep_stats"]
        skipped = sum(
            p[k][m]
            for k in ("actives", "decoys")
            for m in ("skipped_parse", "skipped_empty", "skipped_element", "skipped_embed")
        )
        lines.append(
            f"| {row['target']} | {row['query_heavy_atoms']} | {row['molecules']:,} | {row['actives']:,}"
            f" | {row['decoys']:,} | {row['conformers']:,} | {skipped:,} |"
        )

    for measure in MEASURES:
        lines.extend([
            "",
            f"## Enrichment by {measure} score",
            "",
            "| Target | AUC moloverlay | AUC RDKit | Delta AUC | BEDROC(20) moloverlay | BEDROC(20) RDKit | Delta BEDROC | EF1% moloverlay | EF1% RDKit | EF5% moloverlay | EF5% RDKit | Molecule Spearman |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for row in targets:
            e = row["enrichment"][measure]
            o, r, d = e["moloverlay"], e["rdkit"], e["delta"]
            lines.append(
                f"| {row['target']} | {o['roc_auc']:.5f} | {r['roc_auc']:.5f} | {d['roc_auc']:+.5f}"
                f" | {o['bedroc_20']:.5f} | {r['bedroc_20']:.5f} | {d['bedroc_20']:+.5f}"
                f" | {o['ef_1pct']:.2f} | {r['ef_1pct']:.2f} | {o['ef_5pct']:.2f} | {r['ef_5pct']:.2f}"
                f" | {e['molecule_spearman']:.6f} |"
            )

    lines.extend([
        "",
        "## Per-conformer agreement",
        "",
        "| Target | Measure | Pairs | Mean abs diff | Within 1e-4 | Within 0.02 | Bad scores |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in targets:
        for measure in MEASURES:
            a = row["conformer_agreement"][measure]
            lines.append(
                f"| {row['target']} | {measure} | {a['pairs']:,} | {a['mean_abs_error']:.2e}"
                f" | {a['within_1e-4']:.2%} | {a['within_0.02']:.2%} | {a['bad_scores']} |"
            )

    edges = targets[0]["conformer_agreement"]["combo"]["abs_delta_edges"]
    bins = [f"{lo:g} to {hi:g}" for lo, hi in zip(edges, edges[1:])]
    lines.extend([
        "",
        "## Residual histogram of the combo score",
        "",
        "Each cell counts conformer pairs whose absolute moloverlay minus RDKit combo difference falls in that range.",
        "",
        "| Target | " + " | ".join(bins) + " |",
        "| --- |" + " --- |" * len(bins),
    ])
    for row in targets:
        counts = row["conformer_agreement"]["combo"]["abs_delta_histogram"]
        lines.append(f"| {row['target']} | " + " | ".join(f"{c:,}" for c in counts) + " |")

    ablations = report.get("ablation_opt_params") or []
    if ablations:
        lines.extend([
            "",
            "## Ablation: joint shape and color optimization",
            "",
            f"Each row ranks molecules by their best conformer under moloverlay at the `opt_param` in"
            " the second column, against RDKit `AlignShapes` at its default `opt_param = 1.0`, which"
            " optimizes shape alone. A lower `opt_param` spends the search on color too, so conformers"
            " land in different poses. `tests/test_diverse_molecules.py` gates parity with RDKit at the"
            " same `opt_param`, so these deltas measure the scoring change, not a disagreement.",
            "",
            "| Target | opt_param | AUC combo | Delta AUC | BEDROC(20) combo | Delta BEDROC | EF1% combo | Delta EF1% |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for row in targets:
            for ablation in row.get("ablation", []):
                e = ablation["enrichment"]["combo"]
                o, d = e["moloverlay"], e["delta"]
                lines.append(
                    f"| {row['target']} | {ablation['opt_param']:g} | {o['roc_auc']:.5f}"
                    f" | {d['roc_auc']:+.5f} | {o['bedroc_20']:.5f} | {d['bedroc_20']:+.5f}"
                    f" | {o['ef_1pct']:.2f} | {d['ef_1pct']:+.2f} |"
                )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure DUD-E virtual screening enrichment against RDKit.")
    parser.add_argument("--targets", nargs="+", default=list(DIVERSE_TARGETS), choices=DIVERSE_TARGETS)
    parser.add_argument("--confs", type=int, default=DEFAULT_CONFS)
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--recompute-rdkit", action="store_true")
    parser.add_argument(
        "--opt-params",
        nargs="*",
        type=float,
        default=list(ABLATION_OPT_PARAMS),
        metavar="P",
        help="extra opt_param values to ablate against RDKit's default, 1.0 (pass none to skip)",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    rows = []
    for target in args.targets:
        t0 = time.perf_counter()
        query_mol, mols, is_active, stats = load_target(target, args.confs, args.workers)
        mol_index, ours_conf = score_metal(query_mol, mols)
        theirs_conf = score_rdkit(target, query_mol, mols, args.confs, args.workers, args.recompute_rdkit)
        row = compare_target(target, query_mol, mols, mol_index, is_active, stats, ours_conf, theirs_conf)
        row["ablation"] = ablate_opt_param(
            query_mol, mols, mol_index, is_active, theirs_conf, args.opt_params
        )
        rows.append(row)
        combo = row["enrichment"]["combo"]
        elapsed = time.perf_counter() - t0
        print(
            f"{target}: {row['molecules']} mols ({row['conformers']} confs) in {elapsed:.1f}s | "
            f"combo AUC {combo['moloverlay']['roc_auc']:.5f} vs {combo['rdkit']['roc_auc']:.5f} "
            f"(delta {combo['delta']['roc_auc']:+.5f}, spearman {combo['molecule_spearman']:.6f})",
            flush=True,
        )

    report = {
        "date": datetime.date.today().isoformat(),
        "confs_per_mol": args.confs,
        "seed": SEED,
        "bedroc_alpha": BEDROC_ALPHA,
        "ef_fractions": list(EF_FRACTIONS),
        "ablation_opt_params": list(args.opt_params),
        "versions": {
            "moloverlay": subprocess.run(
                ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=HERE
            ).stdout.strip(),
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

    if not args.no_write:
        stem = f"{report['date']}-dude-enrichment"
        out, n = HERE / "results" / stem, 2
        while out.with_suffix(".json").exists():
            out, n = HERE / "results" / f"{stem}-{n}", n + 1
        out.parent.mkdir(exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        out.with_suffix(".md").write_text(markdown(report))
        print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

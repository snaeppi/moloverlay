from __future__ import annotations

import argparse
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

import moloverlay
from moloverlay import ShapeSet, electrostatic_score_rdkit, overlay, overlay_batch, score_batch
from moloverlay._shapeset import BONDI_RADII

HERE = Path(__file__).parent
HARDNESS_EXACT = 2.7


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=r)
    return (sums / counts)[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def summarize_diff(ours: np.ndarray, theirs: np.ndarray) -> dict[str, float | int]:
    delta = np.asarray(ours, dtype=np.float64) - np.asarray(theirs, dtype=np.float64)
    abs_d = np.abs(delta)
    return {
        "pairs": int(delta.size),
        "max_abs_diff": float(abs_d.max()),
        "mean_abs_diff": float(abs_d.mean()),
        "mean_signed_diff": float(delta.mean()),
        "within_1e-5": float(np.mean(abs_d <= 1e-5)),
        "within_0.01": float(np.mean(abs_d <= 0.01)),
        "spearman": spearman(ours, theirs),
    }


def _heavy_coords_radii(mol: Chem.Mol, conf_id: int = 0) -> tuple[np.ndarray, np.ndarray]:
    pos = np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)
    coords = []
    radii = []
    for atom in mol.GetAtoms():
        z = atom.GetAtomicNum()
        if z > 1:
            coords.append(pos[atom.GetIdx()])
            radii.append(BONDI_RADII[z])
    return np.asarray(coords, dtype=np.float64), np.asarray(radii, dtype=np.float64)


def _cdpl_shape(coords: np.ndarray, radii: np.ndarray, shape_mod, math_mod):
    gs = shape_mod.GaussianShape()
    for xyz, r in zip(coords, radii):
        gs.addElement(math_mod.Vector3D(np.asarray(xyz, dtype=np.float64)), float(r), 0, HARDNESS_EXACT)
    return gs


def _cdpl_fn(gs, shape_mod, *, max_order: int | None):
    fn = shape_mod.GaussianShapeFunction()
    if max_order is not None:
        fn.setMaxOrder(max_order)
    fn.setShape(gs)
    return fn


def run_cdpl_comparison(query_mols: list[Chem.Mol], fit_mols: list[Chem.Mol], align_mols: int) -> dict:
    import CDPL
    import CDPL.Math as Math
    import CDPL.Shape as Shape

    q_set = ShapeSet.from_rdkit(query_mols, conf_ids=[0] * len(query_mols), gaussian="exact")
    f_set = ShapeSet.from_rdkit(fit_mols, conf_ids=[0] * len(fit_mols), gaussian="exact")
    fixed_ours = score_batch(q_set, f_set, scores_only=True)

    q_shapes = [_cdpl_shape(*_heavy_coords_radii(m, 0), Shape, Math) for m in query_mols]
    f_shapes = [_cdpl_shape(*_heavy_coords_radii(m, 0), Shape, Math) for m in fit_mols]

    q_fn1 = [_cdpl_fn(gs, Shape, max_order=1) for gs in q_shapes]
    f_fn1 = [_cdpl_fn(gs, Shape, max_order=1) for gs in f_shapes]
    cdpl_ov1 = np.empty((len(query_mols), len(fit_mols)), dtype=np.float64)
    cdpl_tan1 = np.empty_like(cdpl_ov1)
    for qi, qf in enumerate(q_fn1):
        for fi, ff in enumerate(f_fn1):
            ov = Shape.FastGaussianShapeOverlapFunction(qf, ff)
            ov.fastExpFunction(False)
            ov.proximityOptimization(False)
            ov.radiusScalingFactor = 1.0
            s_q = ov.calcSelfOverlap(True)
            s_f = ov.calcSelfOverlap(False)
            cross = ov.calcOverlap()
            cdpl_ov1[qi, fi] = cross
            cdpl_tan1[qi, fi] = cross / (s_q + s_f - cross)

    q_fn_ho = [_cdpl_fn(gs, Shape, max_order=None) for gs in q_shapes]
    f_fn_ho = [_cdpl_fn(gs, Shape, max_order=None) for gs in f_shapes]
    cdpl_tan_ho = np.empty_like(cdpl_tan1)
    for qi, qf in enumerate(q_fn_ho):
        for fi, ff in enumerate(f_fn_ho):
            ex = Shape.ExactGaussianShapeOverlapFunction(qf, ff)
            s_q = ex.calcSelfOverlap(True)
            s_f = ex.calcSelfOverlap(False)
            cross = ex.calcOverlap()
            cdpl_tan_ho[qi, fi] = cross / (s_q + s_f - cross)

    ours_ov = fixed_ours.overlap.astype(np.float64)
    rel_ov = np.abs(ours_ov - cdpl_ov1) / np.maximum(np.abs(cdpl_ov1), 1e-12)

    sub_fits = fit_mols[:align_mols]
    f_sub = ShapeSet.from_rdkit(sub_fits, conf_ids=[0] * len(sub_fits), gaussian="exact")
    aligned_ours = overlay_batch(q_set, f_sub, opt_param=1.0, scores_only=True)
    cdpl_aligned_tan = np.empty((len(query_mols), len(sub_fits)), dtype=np.float64)
    for qi, q_gs in enumerate(q_shapes):
        ov_fn = Shape.FastGaussianShapeOverlapFunction()
        ov_fn.fastExpFunction(False)
        ov_fn.proximityOptimization(False)
        ov_fn.radiusScalingFactor = 1.0
        aln = Shape.GaussianShapeAlignment()
        aln.setOverlapFunction(ov_fn)
        aln.setResultSelectionMode(Shape.AlignmentResultSelectionMode.BEST_OVERALL)
        aln.addReferenceShape(q_gs)
        for fi, f_gs in enumerate(f_shapes[:align_mols]):
            aln.align(f_gs)
            res = aln.getResult(0)
            s_q = res.getReferenceSelfOverlap()
            s_f = res.getAlignedSelfOverlap()
            cross = res.getOverlap()
            cdpl_aligned_tan[qi, fi] = cross / (s_q + s_f - cross)

    return {
        "cdpkit_version": getattr(CDPL, "__version__", "unknown"),
        "hardness": HARDNESS_EXACT,
        "fixed_pose_shape_tanimoto": summarize_diff(fixed_ours.shape_tanimoto.ravel(), cdpl_tan1.ravel()),
        "fixed_pose_overlap": {
            "pairs": int(rel_ov.size),
            "max_rel_diff": float(rel_ov.max()),
            "mean_rel_diff": float(rel_ov.mean()),
        },
        "higher_order_shape_tanimoto": summarize_diff(fixed_ours.shape_tanimoto.ravel(), cdpl_tan_ho.ravel()),
        "aligned_shape_tanimoto": summarize_diff(aligned_ours.shape_tanimoto.ravel(), cdpl_aligned_tan.ravel()),
    }


def _transformed_mol(mol: Chem.Mol, transform: np.ndarray) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = out.GetConformer(0)
    pos = np.asarray(conf.GetPositions(), dtype=np.float64)
    rot = transform[:3, :3].astype(np.float64)
    trans = transform[:3, 3].astype(np.float64)
    moved = pos @ rot.T + trans
    for idx, xyz in enumerate(moved):
        conf.SetAtomPosition(idx, xyz.tolist())
    return out


def _has_valid_charges(mol: Chem.Mol, scheme: str) -> bool:
    work = Chem.AddHs(Chem.Mol(mol), addCoords=True)
    if scheme == "gasteiger":
        try:
            AllChem.ComputeGasteigerCharges(work, throwOnParamFailure=True)
        except Exception:
            return False
        vals = [float(a.GetProp("_GasteigerCharge")) for a in work.GetAtoms()]
        return all(np.isfinite(vals))
    props = AllChem.MMFFGetMoleculeProperties(work)
    if props is None:
        return False
    vals = [float(props.GetMMFFPartialCharge(i)) for i in range(work.GetNumAtoms())]
    return all(np.isfinite(vals))


def run_espsim_comparison(query_mol: Chem.Mol, fit_mols: list[Chem.Mol]) -> dict:
    import espsim

    q_set = ShapeSet.from_rdkit([query_mol], conf_ids=[0])
    f_set = ShapeSet.from_rdkit(fit_mols, conf_ids=[0] * len(fit_mols))
    aligned = overlay(q_set, f_set, opt_param=1.0)
    q_h = Chem.AddHs(Chem.Mol(query_mol), addCoords=True)

    summary: dict[str, object] = {"espsim_version": getattr(espsim, "__version__", "0.0.1")}
    for scheme in ("gasteiger", "mmff"):
        if not _has_valid_charges(query_mol, scheme):
            continue
        valid_mols = []
        valid_transforms = []
        skipped = 0
        for mol, tfm in zip(fit_mols, aligned.transform):
            if _has_valid_charges(mol, scheme):
                valid_mols.append(mol)
                valid_transforms.append(tfm)
            else:
                skipped += 1
        transforms = np.asarray(valid_transforms, dtype=np.float32)
        ours = electrostatic_score_rdkit(
            query_mol,
            valid_mols,
            charges=scheme,
            query_conf_id=0,
            fit_conf_ids=[0] * len(valid_mols),
            transform=transforms,
        )
        theirs = []
        for mol, tfm in zip(valid_mols, transforms):
            fit_h = _transformed_mol(Chem.AddHs(Chem.Mol(mol), addCoords=True), tfm)
            theirs.append(float(espsim.GetEspSim(q_h, fit_h, metric="tanimoto", partialCharges=scheme)))
        row = summarize_diff(ours, np.asarray(theirs, dtype=np.float64))
        row["skipped"] = skipped
        summary[scheme] = row
    return summary


def run_self_test() -> None:
    a = np.array([0.2, 0.5, 0.8, 1.0])
    b = np.array([0.2 + 1e-7, 0.5 - 2e-7, 0.8 + 1e-7, 1.0])
    s = summarize_diff(a, b)
    assert s["pairs"] == 4
    assert s["max_abs_diff"] < 3e-7
    assert s["within_1e-5"] == 1.0
    assert abs(s["spearman"] - 1.0) < 1e-12
    print("self-test passed")


def markdown(report: dict) -> str:
    cdpl = report["exact_gaussian_cdpl"]
    esp = report["esp_espsim"]
    fp = cdpl["fixed_pose_shape_tanimoto"]
    ov = cdpl["fixed_pose_overlap"]
    ho = cdpl["higher_order_shape_tanimoto"]
    al = cdpl["aligned_shape_tanimoto"]
    lines = [
        f"# External exact Gaussian and ESP engine comparison, {report['date']}",
        "",
        f"moloverlay `{report['versions']['moloverlay']}` compared against CDPKit `{cdpl['cdpkit_version']}` (`CDPL.Shape`) and `espsim` `{esp['espsim_version']}` on prepared NCI conformers.",
        "This report checks numerical agreement where model settings match and documents structural differences where they differ. Host timing numbers are omitted.",
        "",
        "## Exact Gaussian shape comparison (`gaussian=\"exact\"` vs `CDPL.Shape`)",
        "",
        "| Comparison | Pairs | Max abs diff | Mean abs diff | Within 1e-5 | Within 0.01 | Spearman |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| Fixed pose, matched first-order (`maxOrder=1`, `hardness=2.7`) | {fp['pairs']:,} | {fp['max_abs_diff']:.2e} | {fp['mean_abs_diff']:.2e} | {fp['within_1e-5']:.2%} | {fp['within_0.01']:.2%} | {fp['spearman']:.6f} |",
        f"| Fixed pose, first-order vs CDPL higher-order (`ExactGaussianShapeOverlapFunction`) | {ho['pairs']:,} | {ho['max_abs_diff']:.4f} | {ho['mean_abs_diff']:.4f} | {ho['within_1e-5']:.2%} | {ho['within_0.01']:.2%} | {ho['spearman']:.6f} |",
        f"| Aligned overlay (`opt_param=1.0`, `maxOrder=1`, `hardness=2.7`) | {al['pairs']:,} | {al['max_abs_diff']:.4f} | {al['mean_abs_diff']:.4f} | {al['within_1e-5']:.2%} | {al['within_0.01']:.2%} | {al['spearman']:.6f} |",
        "",
        f"Matched first-order raw overlap relative error across {ov['pairs']:,} pairs: max `{ov['max_rel_diff']:.2e}`, mean `{ov['mean_rel_diff']:.2e}`.",
        "",
        "## Electrostatic similarity comparison (`electrostatic_score_rdkit` vs `espsim`)",
        "",
        "Both engines evaluate the same aligned poses (`moloverlay` applies `transform` on the GPU inside `esp_score`).",
        "",
        "| Charge model | Pairs | Skipped | Max abs diff | Mean abs diff | Within 1e-5 | Spearman |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for scheme in ("gasteiger", "mmff"):
        if scheme not in esp:
            continue
        row = esp[scheme]
        lines.append(
            f"| {scheme} | {row['pairs']:,} | {row['skipped']} | {row['max_abs_diff']:.2e} | {row['mean_abs_diff']:.2e} | {row['within_1e-5']:.2%} | {row['spearman']:.6f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare moloverlay exact Gaussian and ESP scoring with CDPKit and espsim.")
    parser.add_argument("--fixed-mols", type=int, default=200)
    parser.add_argument("--align-mols", type=int, default=50)
    parser.add_argument("--esp-mols", type=int, default=200)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    sys.path.insert(0, str(HERE))
    import conformers

    query_mols = conformers.load("queries")
    db_mols = conformers.load("database")
    cdpl = run_cdpl_comparison(query_mols, db_mols[:args.fixed_mols], min(args.align_mols, args.fixed_mols))
    esp = run_espsim_comparison(query_mols[0], db_mols[:args.esp_mols])

    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, cwd=HERE
    ).stdout.strip()
    report = {
        "kind": "external-comparison",
        "date": datetime.date.today().isoformat(),
        "versions": {
            "moloverlay": commit,
            "cdpkit": cdpl["cdpkit_version"],
            "espsim": esp["espsim_version"],
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "machine": {
            "gpu": moloverlay.device_name(),
            "macos": platform.mac_ver()[0],
        },
        "exact_gaussian_cdpl": cdpl,
        "esp_espsim": esp,
    }
    print(json.dumps(report, indent=2))
    if not args.no_write:
        stem = f"{report['date']}-external-exact-comparison"
        out = HERE / "results" / stem
        out.parent.mkdir(exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        out.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
        print(f"wrote {out.with_suffix('.json')} and {out.with_suffix('.md')}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

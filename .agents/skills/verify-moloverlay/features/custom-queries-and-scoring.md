# Customize queries, force fields, and electrostatics

Python callers can customize pharmacophore color force fields, evaluate exact Gaussians, build consensus or receptor-excluded `ShapeQuery` objects persisted as `.sq` archives, and rescore poses by 3D electrostatics.

## Sub-features

- `custom-forcefield` builds `ColorForceField.mills_dean()` and custom force fields with JSON round-tripping (`save`/`load`/`to_json`/`from_json`), `gaussian="exact"`, and RDKit `ShapeInputOptions` (`shape_options`).
- `custom-query` builds `ShapeQuery.from_consensus`, edits features (`with_feature_weight`, `add_feature`), adds exclusions (`with_exclusions`, `with_receptor`), applies `clash_weight`, and persists `.sq` archives (`ShapeQuery.save`/`load`, rejected by `ShapeSet.load`).
- `custom-electrostatics` scores aligned poses with GPU-side transforms in `electrostatic_score` and `electrostatic_score_rdkit` (`gasteiger`, `mmff`, and `charge_prop`) without mutating input RDKit molecules.

## How to get to it (user POV)

- Import `ColorForceField`, `ShapeQuery`, `electrostatic_score`, and `electrostatic_score_rdkit` from `moloverlay`.
- Save custom force fields with `field.save("field.json")` (`ColorForceField.load`) for Python and `moloverlay prepare --force-field`.
- Save queries with `query.save("query.sq")` (`ShapeQuery.load`) for Python, `moloverlay screen`, and base64 `sq` requests on `moloverlay serve`.

## Driving it with Python

Use the Launch SDF inputs (`query.sdf` and `library.sdf`) and run one Python verification script covering `ShapeQuery`, `ColorForceField`, `gaussian="exact"`, `ShapeInputOptions`, and electrostatics.

```bash
record custom-queries-and-scoring "$MO_PY" -c '
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdShapeAlign
from rdkit.Geometry import Point3D
from moloverlay import (
    ColorForceField,
    ShapeQuery,
    ShapeSet,
    electrostatic_score,
    electrostatic_score_rdkit,
    overlay,
    score,
)

work, evidence = map(Path, sys.argv[1:])
query = ShapeSet.from_sdf(work / "query.sdf")
library = ShapeSet.load(work / "library.shapes", mmap=True)
query_mol = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
lib_mols = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
q_pos = query_mol.GetConformer().GetPositions()
row = 1

consensus = ShapeQuery.from_consensus([query, library[0]], weights=[2.0, 1.0])
assert score(consensus, query, scores_only=True).overlap[0] > 0.0

rec = Chem.RWMol()
c_near, o_far = rec.AddAtom(Chem.Atom(6)), rec.AddAtom(Chem.Atom(8))
r_conf = Chem.Conformer(2)
outward = q_pos[0] - q_pos.mean(axis=0)
near_pt = q_pos[0] + 0.6 * outward / np.linalg.norm(outward)
direct_excl = ShapeQuery(query).with_exclusions([near_pt], [1.7], weights=[1.5])
assert score(direct_excl, query, scores_only=True).clash_overlap[0] > 0.0
r_conf.SetAtomPosition(c_near, Point3D(*near_pt.tolist()))
r_conf.SetAtomPosition(o_far, Point3D(*(q_pos[0] + [20.0, 0.0, 0.0]).tolist()))
r_conf.Set3D(True)
rec.AddConformer(r_conf, assignId=True)

edited_q = (
    ShapeQuery(query)
    .with_feature_weight(0, 0.0)
    .add_feature(q_pos[0], "donor", weight=2.0)
    .with_receptor(rec.GetMol(), cutoff=6.0, weight=1.5)
)
assert edited_q.exclusions is not None and len(edited_q.exclusions) == 1
sq_path = evidence / "query.sq"
edited_q.save(sq_path)
try:
    ShapeSet.load(sq_path)
except ValueError:
    pass
else:
    raise AssertionError("ShapeSet.load must reject ShapeQuery archives")

reloaded_q = ShapeQuery.load(sq_path, mmap=True)
assert reloaded_q.shape.feature_weights[0] == 0.0 and reloaded_q.shape.feature_weights[-1] == 2.0
clashed = score(reloaded_q, query)
pushed = overlay(reloaded_q, query, starts="current", clash_weight=2.0)
assert clashed.clash_overlap is not None and clashed.clash_overlap[0] > 0.0
assert pushed.clash_overlap is not None and pushed.clash_overlap[0] < clashed.clash_overlap[0]

ff = ColorForceField.mills_dean()
ff_path = evidence / "mills-dean.json"
ff.save(ff_path)
assert ColorForceField.load(ff_path) == ColorForceField.from_json(ff.to_json()) == ColorForceField.from_dict(ff.to_dict()) == ff
custom_ff = ColorForceField({"oh": "[O;H1]", "c": "[#6]"}, radii=[1.1, 1.3], interactions=[[1.0, 0.3], [0.3, 1.0]])
assert custom_ff.type_id("c") == 2 and ColorForceField.from_json(custom_ff.to_json()) == custom_ff
q_md = ShapeSet.from_sdf(work / "query.sdf", force_field=ff, gaussian="exact")
lib_md = ShapeSet.from_sdf(work / "library.sdf", force_field=ff, gaussian="exact")
assert len(library[2].features) == 0 and len(lib_md[2].features) == 3
md_fit = overlay(q_md, lib_md, opt_param=0.5, scores_only=True)
np.testing.assert_allclose([md_fit.shape_tanimoto[row], md_fit.color_tanimoto[row]], [1.0, 1.0], atol=1e-4)

opts = rdShapeAlign.ShapeInputOptions()
opts.useColors = False
no_color = ShapeSet.from_rdkit([query_mol], shape_options=opts)
assert len(no_color.features) == 0

fitted = overlay(query, library)
fit_pos = lib_mols[row].GetConformer().GetPositions()
q_chg = np.array([0.5, -0.5] + [0.0] * (len(q_pos) - 2))
np.testing.assert_allclose(electrostatic_score(q_pos, q_chg, fit_pos, q_chg, transform=fitted.transform[row]), [1.0], atol=1e-3)
np.testing.assert_allclose(electrostatic_score(q_pos, q_chg, fit_pos, -q_chg, transform=fitted.transform[row]), [-1.0 / 3.0], atol=1e-3)

atoms_before = query_mol.GetNumAtoms()
esp_gast = electrostatic_score_rdkit(query_mol, lib_mols, charges="gasteiger", transform=fitted.transform)
esp_mmff = electrostatic_score_rdkit(query_mol, lib_mols[row], charges="mmff", transform=fitted.transform[row])
assert query_mol.GetNumAtoms() == atoms_before
assert not any(atom.HasProp("_GasteigerCharge") for atom in query_mol.GetAtoms())
assert esp_gast.shape == (3,) and esp_gast[row] > 0.99 and esp_mmff[0] > 0.99

q_prop, f_prop = Chem.Mol(query_mol), Chem.Mol(lib_mols[row])
for idx, (qa, fa) in enumerate(zip(q_prop.GetAtoms(), f_prop.GetAtoms(), strict=True)):
    qa.SetDoubleProp("q", float(q_chg[idx]))
    fa.SetDoubleProp("q", float(q_chg[idx]))
np.testing.assert_allclose(
    electrostatic_score_rdkit(q_prop, f_prop, charge_prop="q", transform=fitted.transform[row]), [1.0], atol=1e-3
)
print(
    f"custom ok: clash={clashed.clash_overlap[0]:.2f}->{pushed.clash_overlap[0]:.2f}, "
    f"md_propane_feats={len(lib_md[2].features)}, esp_gast={esp_gast[row]:.4f}, esp_mmff={esp_mmff[0]:.4f}"
)
' "$MO_WORK" "$MO_EVIDENCE"
cat "$MO_EVIDENCE/custom-queries-and-scoring.stdout"
```

## Gotchas

- `ColorForceField.interactions` must be symmetric and positive semidefinite with a strictly positive diagonal.
- `ShapeQuery.with_receptor` takes a receptor molecule in the query's input coordinate frame (`ShapeQuery.load` opens `.sq` archives; `ShapeSet.load` raises `ValueError` on `.sq`).
- `electrostatic_score_rdkit` expects `charges="gasteiger"` or `charges="mmff"` (not `"mmff94"`); `add_hs=True` cannot be combined with `charge_prop`.

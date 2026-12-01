# Export and inspect aligned hits

Write aligned coordinates and score properties to SDF, then inspect the best pose alongside the original query in a molecular viewer.

## Sub-features

- `aligned-cli` exports ranked poses from a terminal screen.
- `aligned-python` exports selected score rows through `write_aligned_sdf`.
- `aligned-http` requests aligned records from the resident library.
- `aligned-pymol` screens and displays the query and two hits in PyMOL.
- `aligned-chimerax` screens and displays the query and two hits in ChimeraX.
- `aligned-notebook` displays the original query and first exported hit with py3Dmol.

## How to get to it (user POV)

- Add `--sdf` and `--source` to `metalrocs screen` or call `write_aligned_sdf` in Python.
- Send `aligned_sdf: true` to a server started with `--source`.
- In PyMOL, register and run `metalrocs_screen`. In ChimeraX, use `runscript`. In a notebook, load the query and first exported SDF record into `py3Dmol`.

## Driving it with the CLI, Python, and a molecular viewer

Use the Launch archive and its original library SDF. Export through the CLI and Python, then parse both output files and compare their poses and properties.

```bash
record aligned-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2 \
  --csv "$MR_EVIDENCE/aligned.csv" --sdf "$MR_EVIDENCE/aligned-cli.sdf" --source "$MR_WORK/library.sdf"
record aligned-python "$MR_PY" -c '
import sys
from pathlib import Path
from rdkit import Chem
from metalrocs import ShapeSet, overlay, write_aligned_sdf

work, evidence = map(Path, sys.argv[1:])
query = ShapeSet.from_sdf(work / "query.sdf")
molecules = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
library = ShapeSet.from_rdkit(molecules)
scores = overlay(query, library)
top = scores.combo.argsort()[::-1][:2]
write_aligned_sdf(evidence / "aligned-python.sdf", molecules, library, scores, indices=top)
' "$MR_WORK" "$MR_EVIDENCE"
record aligned-readback "$MR_PY" -c '
import csv
import sys
from pathlib import Path
import numpy as np
from rdkit import Chem

evidence = Path(sys.argv[1])
with (evidence / "aligned.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 2 and rows[0]["name"] == "matched-diol"
query = Chem.SDMolSupplier(str(evidence / "query.sdf"), removeHs=False)[0]
source = Chem.SDMolSupplier(str(evidence / "library.sdf"), removeHs=False)[1]
expected = query.GetConformer().GetPositions()
assert np.linalg.norm(source.GetConformer().GetPositions()[0] - expected[0]) > 8.0
for name in ("aligned-cli.sdf", "aligned-python.sdf"):
    molecules = list(Chem.SDMolSupplier(str(evidence / name), removeHs=False))
    assert len(molecules) == len(rows)
    for row, mol in zip(rows, molecules):
        assert mol.GetProp("_Name") == row["name"]
        np.testing.assert_allclose(mol.GetDoubleProp("tanimoto_combo"), float(row["tanimoto_combo"]), atol=1e-5)
        if name == "aligned-cli.sdf":
            assert mol.GetDoubleProp("rank") == int(row["rank"])
            assert mol.GetDoubleProp("score") == float(row["score"])
    result = molecules[0].GetConformer().GetPositions()
    np.testing.assert_allclose(result, expected, atol=1e-3)
    print(f"{name} has {len(molecules)} ranked records, max top-pose coordinate error {np.max(np.abs(result - expected)):.6g} A")
' "$MR_EVIDENCE"
```

For `aligned-http`, run the [HTTP journey](resident-http.md), which reopens the returned SDF and checks the same coordinates. Keep the service running for PyMOL and ChimeraX. Paste the commands emitted by the following `printf` calls into the named application.

```bash
"$MR_PY" -c '
import sys

script, query, url = sys.argv[1:]
print(f"/cmd.run({script!r})")
print(f"metalrocs_screen {query!r}, 2, {url}")
' "$MR_REPO/scripts/metalrocs_viewer.py" "$MR_WORK/query.sdf" "$MR_URL"  # PyMOL
printf 'runscript "%s" "%s" 2 "%s"\n' \
  "$MR_REPO/scripts/metalrocs_viewer.py" "$MR_WORK/query.sdf" "$MR_URL"  # ChimeraX
```

- **PyMOL.** Require the three objects `metalrocs_query`, `metalrocs_hit_001`, and `metalrocs_hit_002`. To automate, put the two commands in `$MR_EVIDENCE/pymol.pml` and run `pymol -ck "$MR_EVIDENCE/pymol.pml"`. Read the query and top hit coordinates with `cmd.get_coords` and compare within `0.001 Å`. Use query sticks and hit spheres so both are visible in the saved PNG. Retain the command file, object and coordinate readback, and image.
- **ChimeraX.** In a fresh session, require `query-diol` followed by `matched-diol` and `cyclohexane` in hit rank order. Hide the second hit and check the first hit superimposes on the query. To automate, put the command in `$MR_EVIDENCE/chimerax.cxc` and run `ChimeraX --exit --script "\"$MR_EVIDENCE/chimerax.cxc\""` with the app's executable. Read `session.models.list(type=AtomicStructure)` from a `runscript` check and compare the query and top hit `atoms.coords` within `0.001 Å`. Use `save` to capture the overlay and retain the command log and model readback. The UCSF desktop app requires its own license. [ChimeraX downloads](https://www.rbvi.ucsf.edu/chimerax/download.html)
- **Notebook.** Copy the retained query and CLI export into a disposable notebook directory as `query.sdf` and `hits.sdf`. Execute the py3Dmol recipe in a kernel with RDKit and py3Dmol. Check that the first record is `matched-diol` and its coordinates match the query within `0.001 Å`. Open the executed notebook in JupyterLab and check that its canvas shows blue query bonds and orange hit atoms. Retain the executed `.ipynb` and browser screenshot. [Notebook recipe](../../../../docs/cookbook.md#view-the-top-hit-in-a-notebook)

## Gotchas

- `--source` must preserve the order and atom counts used to prepare the archive. Aligning an atom subset requires applying the transform to the original molecule in Python.
- PyMOL's `run` command can treat surrounding quotes as part of the path. The generated Python console command passes the literal path to `cmd.run`.
- Viewer integration needs a real PyMOL, ChimeraX, or notebook session. Record the unavailable application when it blocks a requested journey.
- Close the viewer session opened for the run or remove the models it loaded before cleanup.

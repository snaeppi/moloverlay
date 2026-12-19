# Export and inspect aligned hits

Write aligned coordinates and score properties to SDF from CLI, Python, or HTTP `POST /screen`, then inspect the best pose alongside the original query in a molecular viewer.

## Sub-features

- `aligned-cli` exports ranked poses from `metalrocs screen --sdf --source` using embedded `0x80000010`/`0x80000011` source spans and fingerprint metadata or fallback linear scanning across plain SDF, legacy span-less archives, gzipped SDF, FIFOs, 3D CXSMILES, grouped sharded SDF, and `.sq` clash queries.
- `aligned-python` exports selected rows (`Scores` or `MoleculeScores`) through `write_aligned_sdf`, including grouped concatenated archives sharing a source identity (section `0x80000013` in `.mrocs` or the `source_id` key in `.npz`).
- `aligned-http` requests `"aligned_sdf": true` (including exclusions / `clash_overlap`) from a running `metalrocs serve` instance configured with `--source`.
- `aligned-pymol` screens and displays the query and hits in PyMOL via `scripts/metalrocs_viewer.py`.
- `aligned-chimerax` screens and displays the query and hits in ChimeraX via `scripts/metalrocs_viewer.py`.
- `aligned-notebook` displays the original query and first exported hit with `py3Dmol` in JupyterLab.

## How to get to it (user POV)

- Pass `--sdf` and `--source` (one shared source or one per shard) to `metalrocs screen`, or call `write_aligned_sdf` in Python.
- Send `"aligned_sdf": true` in JSON `POST /screen` to a server started with `--source`.
- In PyMOL, register and run `metalrocs_screen`. In ChimeraX, use `runscript`. In a notebook, load the query and first exported SDF record into `py3Dmol`.

## Driving it with the CLI, Python, and a molecular viewer

Use the Launch archive and query SDF. Drive CLI exports (embedded spans, span-less fallback, gzipped `--source`, FIFO `--source`, CXSMILES `--source`, grouped sharded SDF, and `.sq` clash queries), Python `write_aligned_sdf` (`MoleculeScores` + grouped concat), HTTP `aligned_sdf`, and probe desktop/notebook prerequisites.

```bash
record aligned-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" --top-k 2 \
  --csv "$MR_EVIDENCE/aligned.csv" --sdf "$MR_EVIDENCE/aligned-cli.sdf" --source "$MR_WORK/library.sdf"

record aligned-fixtures "$MR_PY" -c '
import gzip
import sys
from pathlib import Path
from rdkit import Chem
from metalrocs import ShapeQuery, ShapeSet

work = Path(sys.argv[1])
ShapeSet.load(work / "library.mrocs").save(work / "aligned-legacy.mrocs")
(work / "aligned-lib.sdf.gz").write_bytes(gzip.compress((work / "library.sdf").read_bytes()))
(work / "aligned-lib.cxsmiles").write_text(
    "# header\nCCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\nCC |(0,0,0;1.5,0,0.5)| ethane\n",
    encoding="utf-8",
)
(work / "aligned-cx-query.cxsmiles").write_text(
    "CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n",
    encoding="utf-8",
)
mols = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
distorted = Chem.Mol(mols[1])
p0 = distorted.GetConformer().GetPositions()[0]
distorted.GetConformer().SetAtomPosition(0, (float(p0[0] + 3.0), float(p0[1]), float(p0[2])))
with Chem.SDWriter(str(work / "aligned-grouped.sdf")) as writer:
    for rec in (mols[0], distorted, mols[1]):
        writer.write(rec)
q_shape = ShapeSet.from_sdf(work / "query.sdf")
q0 = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0].GetConformer().GetPositions()[0]
ShapeQuery(q_shape).with_exclusions([q0], [1.5], weights=[1.0]).save(work / "aligned-query.sq")
' "$MR_WORK"

record aligned-prep-grouped "$MR_CLI" prepare "$MR_WORK/aligned-grouped.sdf" "$MR_WORK/aligned-grouped-shards" \
  --shard-size 2 --group-by _Name
record aligned-prep-cx "$MR_CLI" prepare "$MR_WORK/aligned-lib.cxsmiles" "$MR_WORK/aligned-cx.mrocs"
record aligned-grouped-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK"/aligned-grouped-shards/*.mrocs \
  --per-conformer --top-k 1 --sdf "$MR_EVIDENCE/aligned-grouped.sdf" --source "$MR_WORK/aligned-grouped.sdf"
record aligned-legacy-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/aligned-legacy.mrocs" \
  --top-k 2 --sdf "$MR_EVIDENCE/aligned-legacy.sdf" --source "$MR_WORK/library.sdf"
record aligned-gz-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" \
  --top-k 2 --sdf "$MR_EVIDENCE/aligned-gz.sdf" --source "$MR_WORK/aligned-lib.sdf.gz"
record aligned-cx-cli "$MR_CLI" screen "$MR_WORK/aligned-cx-query.cxsmiles" "$MR_WORK/aligned-cx.mrocs" \
  --by shape --top-k 1 --sdf "$MR_EVIDENCE/aligned-cx.sdf" --source "$MR_WORK/aligned-lib.cxsmiles"
record aligned-clash-cli "$MR_CLI" screen "$MR_WORK/aligned-query.sq" "$MR_WORK/library.mrocs" \
  --top-k 2 --clash-weight 0.5 --csv "$MR_EVIDENCE/aligned-clash.csv" \
  --sdf "$MR_EVIDENCE/aligned-clash.sdf" --source "$MR_WORK/library.sdf"

mkfifo "$MR_WORK/aligned-lib.fifo"
cat "$MR_WORK/library.sdf" > "$MR_WORK/aligned-lib.fifo" &
MR_FIFO_PID=$!
record aligned-fifo-cli "$MR_CLI" screen "$MR_WORK/query.sdf" "$MR_WORK/library.mrocs" \
  --top-k 2 --sdf "$MR_EVIDENCE/aligned-fifo.sdf" --source "$MR_WORK/aligned-lib.fifo"
wait "$MR_FIFO_PID" || true
unset MR_FIFO_PID

if [[ -z ${MR_URL:-} || -z ${MR_SERVER_PID:-} ]] || ! jobs -pr | grep -Fx "$MR_SERVER_PID" >/dev/null; then
  if [[ -n ${MR_SERVER_PID:-} ]]; then
    stop_child "$MR_SERVER_PID" || true
    unset MR_SERVER_PID
  fi
  MR_URL=
  MR_SERVE=("$MR_CLI" serve "$MR_WORK/library.mrocs" --source "$MR_WORK/library.sdf" --host 127.0.0.1 --port 0)
  printf '%q ' "${MR_SERVE[@]}" > "$MR_EVIDENCE/serve-aligned.command"
  printf '\n' >> "$MR_EVIDENCE/serve-aligned.command"
  "${MR_SERVE[@]}" > "$MR_EVIDENCE/serve-aligned.stdout" 2> "$MR_EVIDENCE/serve-aligned.stderr" &
  MR_SERVER_PID=$!
  for ((attempt = 0; attempt < 100; attempt++)); do
    MR_URL=$(sed -n 's/^metalrocs listening on //p' "$MR_EVIDENCE/serve-aligned.stderr")
    if [[ -n $MR_URL ]]; then break; fi
    if ! kill -0 "$MR_SERVER_PID" 2>/dev/null; then break; fi
    sleep 0.1
  done
  if [[ ! $MR_URL =~ ^http://127\.0\.0\.1:[1-9][0-9]*$ ]]; then
    cat "$MR_EVIDENCE/serve-aligned.stderr" >&2
    exit 1
  fi
fi

record aligned-python-and-readback "$MR_PY" -c '
import csv
import json
import sys
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from rdkit import Chem
from metalrocs import ShapeQuery, ShapeSet, overlay, write_aligned_sdf

work, evidence, url = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
query_mol = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
expected = query_mol.GetConformer().GetPositions()
lib_mols = list(Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False))
assert np.linalg.norm(lib_mols[1].GetConformer().GetPositions()[0] - expected[0]) > 8.0

q_shape = ShapeSet.from_sdf(work / "query.sdf")
q_excl = ShapeQuery(q_shape).with_exclusions([expected[0]], [1.5], weights=[1.0])
lib = ShapeSet.from_rdkit(lib_mols)
best = overlay(q_excl, lib).best_per_molecule(lib)
top = best.combo.argsort()[::-1][:2]
write_aligned_sdf(evidence / "aligned-python.sdf", lib_mols, lib, best, indices=top)

py_mols = list(Chem.SDMolSupplier(str(evidence / "aligned-python.sdf"), removeHs=False))
assert len(py_mols) == 2 and py_mols[0].GetProp("_Name") == "matched-diol"
for tag in (
    "shape_tanimoto", "color_tanimoto", "tanimoto_combo", "overlap", "color_overlap",
    "clash_overlap", "ref_tversky", "ref_color_tversky", "ref_tversky_combo",
    "fit_tversky", "fit_color_tversky", "fit_tversky_combo", "scaled_color",
):
    assert py_mols[0].HasProp(tag), f"missing {tag}"
assert py_mols[0].GetIntProp("mol_index") == 1 and py_mols[0].GetIntProp("conf_id") == 0
assert py_mols[0].GetDoubleProp("clash_overlap") > 0.0
np.testing.assert_allclose(py_mols[0].GetConformer().GetPositions(), expected, atol=1e-3)

shards = sorted((work / "aligned-grouped-shards").glob("*.mrocs"))
grouped_concat = ShapeSet.concat([ShapeSet.load(p) for p in shards])
grouped_mols = list(Chem.SDMolSupplier(str(work / "aligned-grouped.sdf"), removeHs=False))
write_aligned_sdf(
    evidence / "aligned-grouped-py.sdf", grouped_mols, grouped_concat,
    overlay(q_shape, grouped_concat), indices=[2],
)

with (evidence / "aligned.csv").open(newline="") as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 2 and rows[0]["name"] == "matched-diol"
for fname in ("aligned-cli.sdf", "aligned-legacy.sdf", "aligned-gz.sdf", "aligned-fifo.sdf"):
    mols = list(Chem.SDMolSupplier(str(evidence / fname), removeHs=False))
    assert len(mols) == 2
    for row, mol in zip(rows, mols):
        assert mol.GetProp("_Name") == row["name"]
        assert mol.GetIntProp("mol_index") == int(row["mol_index"])
        assert mol.GetIntProp("conf_id") == int(row["conf_id"])
        for tag in ("rank", "score", "query_index", "shard_index", "shape_tanimoto", "color_tanimoto", "tanimoto_combo"):
            np.testing.assert_allclose(mol.GetDoubleProp(tag), float(row[tag]), atol=1e-5)
    np.testing.assert_allclose(mols[0].GetConformer().GetPositions(), expected, atol=1e-3)

for fname in ("aligned-grouped.sdf", "aligned-grouped-py.sdf"):
    [gm] = list(Chem.SDMolSupplier(str(evidence / fname), removeHs=False))
    assert gm.GetProp("_Name") == "matched-diol" and gm.GetIntProp("conf_id") == 1
    np.testing.assert_allclose(gm.GetConformer().GetPositions(), expected, atol=1e-3)

[cx_hit] = list(Chem.SDMolSupplier(str(evidence / "aligned-cx.sdf"), removeHs=False))
assert cx_hit.GetProp("_Name") == "propane"

with (evidence / "aligned-clash.csv").open(newline="") as handle:
    clash_rows = list(csv.DictReader(handle))
clash_mols = list(Chem.SDMolSupplier(str(evidence / "aligned-clash.sdf"), removeHs=False))
assert float(clash_rows[0]["clash_overlap"]) > 0.0
np.testing.assert_allclose(clash_mols[0].GetDoubleProp("clash_overlap"), float(clash_rows[0]["clash_overlap"]), atol=1e-5)

req_body = json.dumps({
    "sdf": (work / "query.sdf").read_text(), "top_k": 2, "aligned_sdf": True,
    "exclusions": [[*map(float, expected[0]), 1.5, 1.0]], "clash_weight": 0.0,
}).encode()
parsed = urlparse(url)
conn = HTTPConnection(parsed.hostname, parsed.port, timeout=15)
try:
    conn.request("POST", "/screen", body=req_body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    assert resp.status == 200, (resp.status, raw.decode(errors="replace"))
    http_data = json.loads(raw)
finally:
    conn.close()
(evidence / "aligned-http.sdf").write_text(http_data["aligned_sdf"])
http_mols = list(Chem.ForwardSDMolSupplier(BytesIO(http_data["aligned_sdf"].encode()), removeHs=False))
assert len(http_mols) == 2 and http_mols[0].GetProp("_Name") == "matched-diol"
assert http_mols[0].GetDoubleProp("clash_overlap") > 0.0
np.testing.assert_allclose(http_mols[0].GetConformer().GetPositions(), expected, atol=1e-3)
print("aligned-python-and-readback ok: CLI(indexed/legacy/gz/fifo/grouped/cxsmiles/clash), Python, and HTTP")
' "$MR_WORK" "$MR_EVIDENCE" "${MR_URL:?}"
cat "$MR_EVIDENCE/aligned-python-and-readback.stdout"
```

Probe external desktop and notebook prerequisites cleanly, then keep the service running while running PyMOL or ChimeraX using the printed commands (for `aligned-pymol`, `aligned-chimerax`, and `aligned-notebook`):

```bash
chx=$(ls -d /Applications/ChimeraX*.app/Contents/MacOS/ChimeraX 2>/dev/null | head -n 1 || command -v chimerax || true)
nb_prereqs=$("$MR_PY" -c '
import json, shlex, shutil, subprocess, sys
from pathlib import Path

work, log_path = Path(sys.argv[1]), Path(sys.argv[2])
log_lines = []

def _as_text(data):
    if not data:
        return ""
    if isinstance(data, (bytes, bytearray)):
        return data.decode("utf-8", errors="replace")
    return data if isinstance(data, str) else str(data)

def log_output(label, stdout, stderr):
    for stream_name, raw in (("stdout", stdout), ("stderr", stderr)):
        text = _as_text(raw).rstrip()
        if text.strip():
            log_lines.append(f"--- {label} {stream_name} ---")
            log_lines.extend(text.splitlines())

def probe_jlab(jupyter):
    candidates = []
    jlab_bin = shutil.which("jupyter-lab")
    if jlab_bin:
        candidates.append((jlab_bin, [jlab_bin, "--version"], "jupyter-lab --version", True))
    if jupyter:
        candidates.append((f"{jupyter} lab", [jupyter, "lab", "--version"], "jupyter lab --version", False))
    if not candidates:
        log_lines.append("cmd: command -v jupyter-lab -> not found")
        return "MISSING prerequisite (docs/cookbook.md notebook recipe)"
    summaries = []
    had_blocked = False
    for display, lab_cmd, label, is_direct in candidates:
        try:
            lab = subprocess.run(lab_cmd, capture_output=True, timeout=10)
        except subprocess.TimeoutExpired as exc:
            log_lines.append(f"cmd: {shlex.join(lab_cmd)} -> timeout after 10s")
            log_output(f"{label} timeout", exc.stdout, exc.stderr)
            summaries.append(f"{label}: timeout after 10s")
            had_blocked = True
            continue
        except Exception as exc:
            log_lines.append(f"cmd: {shlex.join(lab_cmd)} -> error: {exc}")
            log_output(label, getattr(exc, "stdout", None), getattr(exc, "stderr", None))
            summaries.append(f"{label}: {exc}")
            had_blocked = True
            continue
        if lab.returncode == 0:
            lab_out = (_as_text(lab.stdout).strip() or _as_text(lab.stderr).strip()).splitlines()
            log_lines.append(f"cmd: {shlex.join(lab_cmd)} -> ok ({lab_out[-1] if lab_out else lab.returncode})")
            return f"available ({display})"
        detail = (_as_text(lab.stderr).strip() or _as_text(lab.stdout).strip()).splitlines()
        msg = detail[-1] if detail else f"exit {lab.returncode}"
        log_lines.append(f"cmd: {shlex.join(lab_cmd)} -> rc={lab.returncode}: {msg}")
        log_output(label, lab.stdout, lab.stderr)
        summaries.append(f"{label}: {msg}")
        if is_direct:
            had_blocked = True
    summary = "; ".join(summaries)
    if had_blocked:
        return f"BLOCKED: jupyter lab check failed ({summary}; see notebook-probe.log)"
    return f"MISSING prerequisite: jupyter lab unavailable ({summary}; docs/cookbook.md notebook recipe; see notebook-probe.log)"

def probe_kernel(jupyter):
    if not jupyter:
        log_lines.append("cmd: command -v jupyter -> not found")
        return "MISSING prerequisite: jupyter executable not found (docs/cookbook.md notebook recipe; see notebook-probe.log)"

    ver_cmd = [jupyter, "nbconvert", "--version"]
    try:
        ver = subprocess.run(ver_cmd, capture_output=True, timeout=10)
    except subprocess.TimeoutExpired as exc:
        log_lines.append(f"cmd: {shlex.join(ver_cmd)} -> timeout after 10s")
        log_output("nbconvert --version timeout", exc.stdout, exc.stderr)
        return "BLOCKED: jupyter nbconvert check failed (timeout after 10s; see notebook-probe.log)"
    except Exception as exc:
        log_lines.append(f"cmd: {shlex.join(ver_cmd)} -> error: {exc}")
        log_output("nbconvert --version", getattr(exc, "stdout", None), getattr(exc, "stderr", None))
        return f"BLOCKED: jupyter nbconvert check failed ({exc}; see notebook-probe.log)"
    if ver.returncode != 0:
        detail = (_as_text(ver.stderr).strip() or _as_text(ver.stdout).strip()).splitlines()
        msg = detail[-1] if detail else f"exit {ver.returncode}"
        log_lines.append(f"cmd: {shlex.join(ver_cmd)} -> rc={ver.returncode}: {msg}")
        log_output("nbconvert --version", ver.stdout, ver.stderr)
        return f"MISSING prerequisite: jupyter nbconvert unavailable ({msg}; see notebook-probe.log)"
    ver_out = (_as_text(ver.stdout).strip() or _as_text(ver.stderr).strip()).splitlines()
    log_lines.append(f"cmd: {shlex.join(ver_cmd)} -> ok ({ver_out[-1] if ver_out else ver.returncode})")

    spec_cmd = [jupyter, "kernelspec", "list", "--json"]
    sp = None
    try:
        sp = subprocess.run(spec_cmd, capture_output=True, timeout=10)
        if sp.returncode != 0:
            detail = (_as_text(sp.stderr).strip() or _as_text(sp.stdout).strip()).splitlines()
            msg = detail[-1] if detail else f"exit {sp.returncode}"
            log_lines.append(f"cmd: {shlex.join(spec_cmd)} -> rc={sp.returncode}: {msg}")
            log_output("kernelspec list", sp.stdout, sp.stderr)
            return f"BLOCKED: jupyter kernelspec list failed ({msg}; see notebook-probe.log)"
        specs = json.loads(sp.stdout)
        kernelspecs = specs.get("kernelspecs") if isinstance(specs, dict) else None
        if not isinstance(kernelspecs, dict):
            raise ValueError("missing kernelspecs object")
        py_kernels = [
            name for name, entry in sorted(kernelspecs.items())
            if isinstance(entry, dict)
            and isinstance(entry.get("spec"), dict)
            and str(entry["spec"].get("language") or "").lower() == "python"
        ]
    except subprocess.TimeoutExpired as exc:
        log_lines.append(f"cmd: {shlex.join(spec_cmd)} -> timeout after 10s")
        log_output("kernelspec list timeout", exc.stdout, exc.stderr)
        return "BLOCKED: jupyter kernelspec list failed (timeout after 10s; see notebook-probe.log)"
    except Exception as exc:
        log_lines.append(f"cmd: {shlex.join(spec_cmd)} -> error: {exc}")
        if sp is not None:
            log_output("kernelspec list", sp.stdout, sp.stderr)
        else:
            log_output("kernelspec list", getattr(exc, "stdout", None), getattr(exc, "stderr", None))
        return f"BLOCKED: jupyter kernelspec list failed ({exc}; see notebook-probe.log)"

    if not py_kernels:
        log_lines.append(f"cmd: {shlex.join(spec_cmd)} -> 0 Python kernelspecs")
        log_output("kernelspec list", sp.stdout, sp.stderr)
        return "MISSING prerequisite: no Python kernelspecs registered (see notebook-probe.log)"
    log_lines.append(f"cmd: {shlex.join(spec_cmd)} -> ok ({len(py_kernels)} Python kernelspecs: {py_kernels})")

    probe = work / "probe-kernel.ipynb"
    probe.write_text(
        json.dumps({
            "cells": [{
                "id": "probe-imports",
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "try:\n",
                    "    import py3Dmol, rdkit\n",
                    "except ImportError as exc:\n",
                    "    raise RuntimeError(\"METALROCS_PROBE_\" + \"IMPORT_ERROR: \" + str(exc)) from None\n",
                ],
            }],
            "metadata": {},
            "nbformat": 4,
            "nbformat_minor": 5,
        }),
        encoding="utf-8",
    )
    summaries = []
    had_non_import_error = False
    for name in py_kernels:
        cmd = [
            jupyter, "nbconvert", "--to", "notebook", "--execute",
            f"--ExecutePreprocessor.kernel_name={name}",
            "--ExecutePreprocessor.timeout=15",
            "--ExecutePreprocessor.force_raise_errors=True",
            "--stdout", str(probe),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired as exc:
            log_lines.append(f"cmd: {shlex.join(cmd)} -> timeout after 30s")
            log_output(f"{name} timeout", exc.stdout, exc.stderr)
            summaries.append(f"{name}: timeout after 30s")
            had_non_import_error = True
            continue
        except Exception as exc:
            log_lines.append(f"cmd: {shlex.join(cmd)} -> error: {exc}")
            log_output(name, getattr(exc, "stdout", None), getattr(exc, "stderr", None))
            summaries.append(f"{name}: {exc}")
            had_non_import_error = True
            continue
        if res.returncode == 0:
            log_lines.append(f"cmd: {shlex.join(cmd)} -> ok")
            return f"available ({name})"
        stderr_text = _as_text(res.stderr)
        stdout_text = _as_text(res.stdout)
        combined = "\n".join(part for part in (stderr_text, stdout_text) if part)
        detail = (stderr_text.strip() or stdout_text.strip()).splitlines()
        msg = detail[-1] if detail else f"exit {res.returncode}"
        log_lines.append(f"cmd: {shlex.join(cmd)} -> rc={res.returncode}: {msg}")
        log_output(name, stdout_text, stderr_text)
        is_import_err = "METALROCS_PROBE_IMPORT_ERROR:" in combined
        if not is_import_err:
            had_non_import_error = True
        summaries.append(f"{name}: {msg}")

    summary = "; ".join(summaries)
    if had_non_import_error:
        return f"BLOCKED: Python kernel probe failed ({summary}; see notebook-probe.log)"
    return f"MISSING prerequisite: no Python kernel passed import py3Dmol, rdkit ({summary}; see notebook-probe.log)"

jupyter = shutil.which("jupyter")
jlab_status = probe_jlab(jupyter)
nb_status = probe_kernel(jupyter)
log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print(f"jupyter-lab: {jlab_status}")
print(f"py3Dmol+rdkit kernel: {nb_status}")
' "$MR_WORK" "$MR_EVIDENCE/notebook-probe.log")
{
  command -v pymol >/dev/null && echo "pymol: available ($(command -v pymol))" || echo "pymol: MISSING prerequisite (scripts/metalrocs_viewer.py)"
  [[ -n $chx ]] && echo "chimerax: available ($chx)" || echo "chimerax: MISSING prerequisite (scripts/metalrocs_viewer.py)"
  printf '%s\n' "$nb_prereqs"
} | tee "$MR_EVIDENCE/viewer-prereqs.txt"

if [[ -n ${MR_CHX_STAGE:-} && ${MR_CHX_STAGE_OWNER:-} == "$MR_WORK" && ! -L $MR_CHX_STAGE && -f $MR_CHX_STAGE/.metalrocs-verify-stage ]]; then
  rm -rf -- "$MR_CHX_STAGE"
fi
unset MR_CHX_STAGE MR_CHX_STAGE_OWNER
MR_CHX_STAGE=$(mktemp -d /tmp/metalrocs-chx.XXXXXXXX)
: > "$MR_CHX_STAGE/.metalrocs-verify-stage"
MR_CHX_STAGE_OWNER=$MR_WORK
cp "$MR_REPO/scripts/metalrocs_viewer.py" "$MR_CHX_STAGE/metalrocs_viewer.py"
cp "$MR_WORK/query.sdf" "$MR_CHX_STAGE/query.sdf"
if [[ -n ${chx:-} ]]; then
  cat > "$MR_CHX_STAGE/chimerax_verify.py" <<'PY'
import os
import shutil
from pathlib import Path
import numpy as np
from chimerax.atomic import AtomicStructure
from chimerax.core.commands import run

os.chdir(os.environ["MR_CHX_STAGE"])
url = os.environ["MR_CHX_URL"]
Path("chimerax.cxc").write_text(
    f"runscript metalrocs_viewer.py query.sdf 2 {url}\nhide #3 models\nview\n",
    encoding="utf-8",
)
run(session, "open chimerax.cxc")
models = session.models.list(type=AtomicStructure)
names = [m.name for m in models]
assert names == ["query-diol", "matched-diol", "cyclohexane"], names
err = float(np.max(np.abs(models[1].atoms.coords - models[0].atoms.coords)))
assert err < 0.001, err
run(session, "save chimerax-overlay.png width 640 height 420")
shutil.copy2("chimerax.cxc", os.environ["MR_CHX_CXC"])
shutil.copy2("chimerax-overlay.png", os.environ["MR_CHX_PNG"])
Path(os.environ["MR_CHX_LOG"]).write_text(
    f"models={names}\nmax_coord_err={err:.6f} A\n", encoding="utf-8"
)
PY
  (
    cd "$MR_CHX_STAGE"
    record aligned-chimerax env \
      TMPDIR="$MR_CHX_STAGE" \
      NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" \
      no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" \
      MR_CHX_STAGE="$MR_CHX_STAGE" \
      MR_CHX_URL="${MR_URL:?}" \
      MR_CHX_CXC="$MR_EVIDENCE/chimerax.cxc" \
      MR_CHX_PNG="$MR_EVIDENCE/chimerax-overlay.png" \
      MR_CHX_LOG="$MR_EVIDENCE/chimerax-readback.txt" \
      "$chx" --exit chimerax_verify.py
  )
  test -s "$MR_EVIDENCE/chimerax-readback.txt"
  test -s "$MR_EVIDENCE/chimerax-overlay.png"
  cat "$MR_EVIDENCE/chimerax-readback.txt"
fi

"$MR_PY" -c '
import os, shlex, sys
script, stage, url = sys.argv[1:4]
no_proxy_upper = "127.0.0.1,localhost" + ("," + os.environ["NO_PROXY"] if os.environ.get("NO_PROXY") else "")
no_proxy_lower = "127.0.0.1,localhost" + ("," + os.environ["no_proxy"] if os.environ.get("no_proxy") else "")
print(f"/cmd.run({script!r})")
print(f"metalrocs_screen {stage}/query.sdf, 2, {url}")
print(
    f"# Start ChimeraX from {stage} with "
    f"TMPDIR={shlex.quote(stage)} "
    f"NO_PROXY={shlex.quote(no_proxy_upper)} "
    f"no_proxy={shlex.quote(no_proxy_lower)}, then run:"
)
print(f"runscript metalrocs_viewer.py query.sdf 2 {url}")
' "$MR_REPO/scripts/metalrocs_viewer.py" "$MR_CHX_STAGE" "${MR_URL:?}"
```

- **PyMOL.** Require the three objects `metalrocs_query`, `metalrocs_hit_001`, and `metalrocs_hit_002`. To automate, put the two commands in `$MR_EVIDENCE/pymol.pml` and run `env NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}" no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}" pymol -ck "$MR_EVIDENCE/pymol.pml"`. Read the query and top hit coordinates with `cmd.get_coords` and compare within `0.001 Å`. Use query sticks and hit spheres so both are visible in the saved PNG. Retain the command file, object and coordinate readback, and image.
- **ChimeraX.** In a fresh session, require `query-diol` followed by `matched-diol` and `cyclohexane` in hit rank order. Hide the second hit (`#3`) and check the first hit superimposes on the query. Note that the automated verification stages `metalrocs_viewer.py`, `query.sdf`, and `chimerax_verify.py` inside a clean `/tmp/metalrocs-chx.XXXXXXXX` directory (`MR_CHX_STAGE`) and runs ChimeraX from `$MR_CHX_STAGE` with `TMPDIR="$MR_CHX_STAGE"` and loopback `NO_PROXY`/`no_proxy` exemptions so the unquoted `runscript metalrocs_viewer.py query.sdf 2 {url}` command (and the printed PyMOL comma-argument command) stay free of spaces, commas, and quotes even when the caller's `TMPDIR` or repository path contains them, then copies retained artifacts to `$MR_EVIDENCE` via `MR_CHX_*` environment variables and removes `$MR_CHX_STAGE` during `Cleanup` (`--offscreen` on macOS lacks EGL for `save` PNG capture). The UCSF desktop app requires its own license. [ChimeraX downloads](https://www.rbvi.ucsf.edu/chimerax/download.html)
- **Notebook.** Copy the retained query and CLI export into a disposable notebook directory as `query.sdf` and `hits.sdf`. Execute the py3Dmol recipe in a kernel with RDKit and py3Dmol. Check that the first record is `matched-diol` and its coordinates match the query within `0.001 Å`. Open the executed notebook in JupyterLab and check that its canvas shows blue query bonds and orange hit atoms. Retain the executed `.ipynb` and browser screenshot. [Notebook recipe](../../../../docs/cookbook.md#view-the-top-hit-in-a-notebook)

## Gotchas

- `--source` must preserve the record order and heavy-atom counts used to prepare each archive (for `--group-by` archives, pass the flat input SDF used for each archive; CLI and HTTP export resolve `_record_index` against each shard's supplied source, while a matching source identity (section `0x80000013` in `.mrocs` or the `source_id` key in `.npz`) is required when combining grouped shards through `ShapeSet.concat` to preserve `_record_index`). Aligning an atom subset requires applying the transform to the original molecule in Python.
- All three aligned-SDF paths (`write_aligned_sdf`, CLI `--sdf`, and HTTP `aligned_sdf`) emit `mol_index`, `conf_id`, shape/color/combo Tanimotos, and (when exclusions are present) `clash_overlap`. `write_aligned_sdf` additionally writes `overlap`, `color_overlap`, Tversky, and `scaled_color` tags, whereas CLI and HTTP exports additionally write `rank`, `score`, `query_index`, and `shard_index`.
- PyMOL's `run` command can treat surrounding quotes as part of the path. The generated Python console command passes the literal path to `cmd.run`.
- Viewer integration needs a real PyMOL, ChimeraX, or `py3Dmol` + JupyterLab installation (not installed by `uv sync --extra rdkit --extra parquet`). Record missing applications in `$MR_EVIDENCE/viewer-prereqs.txt`.
- Close any viewer session opened for the run before cleanup.

# Query a resident library over HTTP

Start `metalrocs serve` with a prepared archive and rank incoming 3D SDF queries without reloading the library for each request.

## Sub-features

- `http-health` reports the resident library size.
- `http-screen` returns ranked hits for a JSON request.
- `http-aligned` includes transforms and aligned SDF when requested.

## How to get to it (user POV)

- Run `metalrocs serve DATABASE` in a terminal.
- Send `GET /health` or a JSON `POST /screen` with `sdf` and `top_k` from an HTTP client.
- Supply `--source` when starting the service to enable aligned SDF responses.

## Driving it with the CLI and curl

Use the archive and original SDF from Launch. Bind to loopback with port `0` and read the assigned URL from the startup log. The cleanup trap owns the server PID. The service has no authentication.

```bash
MR_SERVE=("$MR_CLI" serve "$MR_WORK/library.mrocs" --source "$MR_WORK/library.sdf" --host 127.0.0.1 --port 0)
printf '%q ' "${MR_SERVE[@]}" > "$MR_EVIDENCE/serve.command"
printf '\n' >> "$MR_EVIDENCE/serve.command"
"${MR_SERVE[@]}" > "$MR_EVIDENCE/serve.stdout" 2> "$MR_EVIDENCE/serve.stderr" &
MR_SERVER_PID=$!
MR_URL=
for ((attempt = 0; attempt < 100; attempt++)); do
  MR_URL=$(sed -n 's/^metalrocs listening on //p' "$MR_EVIDENCE/serve.stderr")
  if [[ -n $MR_URL ]]; then break; fi
  if ! kill -0 "$MR_SERVER_PID" 2>/dev/null; then break; fi
  sleep 0.1
done
if [[ ! $MR_URL =~ ^http://127\.0\.0\.1:[1-9][0-9]*$ ]]; then
  cat "$MR_EVIDENCE/serve.stderr" >&2
  exit 1
fi
printf '%s\n' "$MR_URL" > "$MR_EVIDENCE/serve.url"

record http-listener /usr/sbin/lsof -nP -a -p "$MR_SERVER_PID" \
  -iTCP@"${MR_URL#http://}" -sTCP:LISTEN
MR_CURL=(curl --noproxy '*' --silent --show-error --fail-with-body --max-time 15)
record http-health "${MR_CURL[@]}" --dump-header "$MR_EVIDENCE/http-health.headers" "$MR_URL/health"
record http-health-check "$MR_PY" -c '
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
assert report == {"conformers": 3}, report
print(report)
' "$MR_EVIDENCE/http-health.stdout"
```

Run the listener and health checks as the service Doctor. Require the owned listener and three loaded conformers, then drive the service with real SDF queries to verify it can use that library.

```bash
record http-requests "$MR_PY" -c '
import json
import sys
from pathlib import Path

work, evidence = map(Path, sys.argv[1:])
request = {"sdf": (work / "query.sdf").read_text(), "top_k": 2}
(evidence / "http-screen.request.json").write_text(json.dumps(request))
request.update(aligned_sdf=True, transforms=True)
(evidence / "http-aligned.request.json").write_text(json.dumps(request))
' "$MR_WORK" "$MR_EVIDENCE"
for label in http-screen http-aligned; do
  record "$label" "${MR_CURL[@]}" --dump-header "$MR_EVIDENCE/$label.headers" \
    --json "@$MR_EVIDENCE/$label.request.json" "$MR_URL/screen"
done
record http-readback "$MR_PY" -c '
import json
import sys
from io import BytesIO
from pathlib import Path
import numpy as np
from rdkit import Chem
from metalrocs import apply_transform

work, evidence = map(Path, sys.argv[1:])
plain = json.loads((evidence / "http-screen.stdout").read_text())
aligned = json.loads((evidence / "http-aligned.stdout").read_text())
assert set(plain) == {"hits"}
rows = plain["hits"]
assert len(rows) == len(aligned["hits"]) == 2
assert rows[0]["name"] == "matched-diol" and rows[0]["mol_index"] == 1
assert [row["rank"] for row in rows] == [1, 2]
assert rows[0]["score"] > rows[1]["score"]
for row, hit in zip(rows, aligned["hits"]):
    assert row == {key: value for key, value in hit.items() if key != "transform"}
    assert np.asarray(hit["transform"]).shape == (4, 4)

sdf = aligned["aligned_sdf"]
(evidence / "http-aligned.sdf").write_text(sdf)
molecules = list(Chem.ForwardSDMolSupplier(BytesIO(sdf.encode()), removeHs=False))
assert len(molecules) == len(rows)
for row, mol in zip(rows, molecules):
    assert mol.GetProp("_Name") == row["name"]
    assert mol.GetDoubleProp("score") == row["score"]
    assert mol.GetDoubleProp("rank") == row["rank"]
query = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
source = Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False)[1]
expected = query.GetConformer().GetPositions()
transform = np.asarray(aligned["hits"][0]["transform"])
transformed = apply_transform(source, transform).GetConformer().GetPositions()
np.testing.assert_allclose(transformed, expected, atol=1e-3)
np.testing.assert_allclose(molecules[0].GetConformer().GetPositions(), expected, atol=1e-3)
name = rows[0]["name"]
print(f"{len(rows)} ranked hits with matching SDF properties, top hit {name}")
' "$MR_WORK" "$MR_EVIDENCE"
```

The response headers and bodies show successful ranking in both modes. `http-readback.stdout` confirms the exported poses and metadata match the ranked response. After running Cleanup in the same shell, confirm the socket closed.

```bash
if record http-closed "${MR_CURL[@]}" "$MR_URL/health"; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/http-closed.exit")" -eq 7
```

## Gotchas

- Take the URL from this run's startup line. The default `8765` might serve a different library.
- `aligned_sdf` requires the original records in archive order via `--source`. `transforms` independently controls whether transforms are returned in JSON.
- Health confirms the library loaded. Use a real `POST /screen` to verify Metal screening and SDF serialization.

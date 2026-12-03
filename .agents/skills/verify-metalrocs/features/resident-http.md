# Query a library over HTTP

Start `metalrocs serve` with one resident archive or multiple shards on disk and answer concurrent JSON `GET /health` and `POST /screen` requests without blocking health checks during GPU work.

## Sub-features

- `http-resident` keeps a single prepared archive resident in memory (`shard_path: null`) and rejects `aligned_sdf: true` (`400`) when `--source` is omitted.
- `http-health` responds on `GET /health` without blocking on GPU work, refreshes multi-shard metadata on atomic replacement, and returns `503` if any shard becomes corrupt or incompatible.
- `http-screen` supports `sdf` (auto-matching the served `force_field` and `gaussian` mode), base64 binary `sq`, `exclusions`, Track B scoring/search parameters (`by`, `fusion`, `rrf_k`, `opt_param`, `w_shape`, `w_color`, `starts`, `clash_weight`, `max_preiters`, `max_postiters`, `per_molecule`), `transforms`, and `aligned_sdf`, plus `400`/`404`/`415`/`503` error semantics.

## How to get to it (user POV)

- Run `metalrocs serve DATABASE [DATABASE ...] [--source PATH]... [--host HOST] [--port PORT] [--no-mmap]`. Supply one `--source` shared across all shards or repeat `--source` once per shard.
- Send `GET /health` or JSON `POST /screen` with `sdf` (or base64 `sq`), `top_k`, and optional Track B flags, `"transforms": true`, and `"aligned_sdf": true`.

## Driving it with the CLI, curl, and Python

First verify a single resident archive started without `--source` (confirming `shard_path: null` and `400` on `aligned_sdf: true`), tear it down cleanly, then start a multi-shard server with `--source` and run health, screening, `.sq`/exclusion, error-code, live-refresh, and `503`-recovery checks. Bind to loopback port `0` so the OS chooses an unused port.

```bash
if [[ -n ${MR_SERVER_PID:-} ]]; then
  if jobs -pr | grep -Fx "$MR_SERVER_PID" >/dev/null; then
    kill "$MR_SERVER_PID" 2>/dev/null || true
  fi
  wait "$MR_SERVER_PID" 2>/dev/null || true
  unset MR_SERVER_PID MR_URL
fi
MR_RESIDENT=("$MR_CLI" serve "$MR_WORK/library.mrocs" --host 127.0.0.1 --port 0)
printf '%q ' "${MR_RESIDENT[@]}" > "$MR_EVIDENCE/serve-resident.command"
printf '\n' >> "$MR_EVIDENCE/serve-resident.command"
"${MR_RESIDENT[@]}" > "$MR_EVIDENCE/serve-resident.stdout" 2> "$MR_EVIDENCE/serve-resident.stderr" &
MR_SERVER_PID=$!
MR_URL=
for ((attempt = 0; attempt < 100; attempt++)); do
  MR_URL=$(sed -n 's/^metalrocs listening on //p' "$MR_EVIDENCE/serve-resident.stderr")
  if [[ -n $MR_URL ]]; then break; fi
  if ! kill -0 "$MR_SERVER_PID" 2>/dev/null; then break; fi
  sleep 0.1
done
if [[ ! $MR_URL =~ ^http://127\.0\.0\.1:[1-9][0-9]*$ ]]; then
  cat "$MR_EVIDENCE/serve-resident.stderr" >&2
  exit 1
fi
MR_CURL=(curl --noproxy '*' --silent --show-error --fail-with-body --max-time 15)
record http-resident-listener /usr/sbin/lsof -nP -a -p "$MR_SERVER_PID" \
  -iTCP@"${MR_URL#http://}" -sTCP:LISTEN
record http-resident-health "${MR_CURL[@]}" "$MR_URL/health"
record http-resident-verify "$MR_PY" -c '
import json
import sys
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlparse

work, evidence = Path(sys.argv[1]), Path(sys.argv[2])
parsed = urlparse(sys.argv[3])
assert json.loads((evidence / "http-resident-health.stdout").read_text()) == {"conformers": 3}

def post(payload):
    conn = HTTPConnection(parsed.hostname, parsed.port, timeout=15)
    try:
        conn.request("POST", "/screen", body=json.dumps(payload), headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.load(resp)
    finally:
        conn.close()

sdf_text = (work / "query.sdf").read_text()
st, ok = post({"sdf": sdf_text, "top_k": 2})
assert st == 200 and ok["hits"][0]["name"] == "matched-diol" and ok["hits"][0]["shard_path"] is None
st400, err = post({"sdf": sdf_text, "aligned_sdf": True})
assert st400 == 400 and "source" in err["error"].lower()
print("resident single-archive HTTP verified")
' "$MR_WORK" "$MR_EVIDENCE" "$MR_URL"

kill "$MR_SERVER_PID" 2>/dev/null || true
wait "$MR_SERVER_PID" 2>/dev/null || true
unset MR_SERVER_PID
if record http-resident-closed "${MR_CURL[@]}" "$MR_URL/health"; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/http-resident-closed.exit")" -eq 7

record http-prepare-shards "$MR_CLI" prepare "$MR_WORK/library.sdf" "$MR_WORK/http-shards" \
  --shard-size 1 --force-field mills-dean --gaussian exact
MR_SERVE=(
  "$MR_CLI" serve "$MR_WORK"/http-shards/part-*.mrocs
  --source "$MR_WORK/library.sdf" --host 127.0.0.1 --port 0
)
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
record http-health "${MR_CURL[@]}" --dump-header "$MR_EVIDENCE/http-health.headers" "$MR_URL/health"
record http-verify "$MR_PY" -c '
import base64
import json
import os
import shutil
import sys
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
import numpy as np
from rdkit import Chem
from metalrocs import ColorForceField, ShapeQuery, ShapeSet, apply_transform

work, evidence = Path(sys.argv[1]), Path(sys.argv[2])
parsed = urlparse(sys.argv[3])
assert json.loads((evidence / "http-health.stdout").read_text()) == {"conformers": 3}

def req(method, path, payload=None, content_type="application/json"):
    conn = HTTPConnection(parsed.hostname, parsed.port, timeout=15)
    try:
        body = None if payload is None else (json.dumps(payload) if isinstance(payload, dict) else payload)
        headers = {"Content-Type": content_type} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.load(resp)
    finally:
        conn.close()

query_text = (work / "query.sdf").read_text()
query_mol = Chem.SDMolSupplier(str(work / "query.sdf"), removeHs=False)[0]
source_mol = Chem.SDMolSupplier(str(work / "library.sdf"), removeHs=False)[1]
expected = query_mol.GetConformer().GetPositions()

st, plain = req("POST", "/screen", {"sdf": query_text, "top_k": 2})
assert st == 200 and set(plain) == {"hits"} and len(plain["hits"]) == 2
(evidence / "http-screen.stdout").write_text(json.dumps(plain))
top = plain["hits"][0]
assert top["name"] == "matched-diol" and top["shard_index"] == 1 and top["mol_index"] == 1
assert Path(top["shard_path"]).name == "part-00000002.mrocs" and "clash_overlap" not in top

st, aligned = req("POST", "/screen", {"sdf": query_text, "top_k": 2, "transforms": True, "aligned_sdf": True})
assert st == 200 and set(aligned) == {"hits", "aligned_sdf"}
(evidence / "http-aligned.stdout").write_text(json.dumps(aligned))
(evidence / "http-aligned.sdf").write_text(aligned["aligned_sdf"])
mols = list(Chem.ForwardSDMolSupplier(BytesIO(aligned["aligned_sdf"].encode()), removeHs=False))
assert len(mols) == 2 and mols[0].GetProp("_Name") == "matched-diol"
assert mols[0].GetDoubleProp("shard_index") == 1.0 and mols[0].GetDoubleProp("rank") == 1.0
tf = np.asarray(aligned["hits"][0]["transform"])
assert tf.shape == (4, 4)
np.testing.assert_allclose(apply_transform(source_mol, tf).GetConformer().GetPositions(), expected, atol=1e-3)
np.testing.assert_allclose(mols[0].GetConformer().GetPositions(), expected, atol=1e-3)

excl = [expected[0].tolist() + [1.5, 0.1]]
st, excl_body = req("POST", "/screen", {
    "sdf": query_text, "top_k": 2, "fusion": "rrf", "rrf_k": 20,
    "w_shape": 1.5, "w_color": 0.5, "starts": "features",
    "max_preiters": 5, "max_postiters": 15, "per_molecule": True,
    "exclusions": excl, "clash_weight": 0.05, "aligned_sdf": True,
})
assert st == 200 and excl_body["hits"][0]["name"] == "matched-diol"
assert excl_body["hits"][0]["clash_overlap"] > 0.0
excl_mols = list(Chem.ForwardSDMolSupplier(BytesIO(excl_body["aligned_sdf"].encode()), removeHs=False))
assert excl_mols[0].GetDoubleProp("clash_overlap") > 0.0

ff = ColorForceField.mills_dean()
q_sq = work / "http-query.sq"
ShapeQuery(ShapeSet.from_sdf(work / "query.sdf", force_field=ff, gaussian="exact")).with_exclusions(
    [expected[0]], [1.5], weights=[0.1]
).save(q_sq)
sq_b64 = base64.b64encode(q_sq.read_bytes()).decode("ascii")
st, sq_body = req("POST", "/screen", {"sq": sq_b64, "starts": "atoms", "clash_weight": 0.05, "top_k": 2})
assert st == 200 and sq_body["hits"][0]["name"] == "matched-diol" and sq_body["hits"][0]["clash_overlap"] > 0.0

assert req("POST", "/screen", {"sdf": query_text, "format": "sdf"})[0] == 400
assert req("POST", "/screen", {"sq": sq_b64, "exclusions": excl})[0] == 400
assert req("POST", "/screen", {"sdf": query_text, "clash_weight": 0.5})[0] == 400
assert req("POST", "/screen", "{}", content_type="text/plain")[0] == 415
assert req("GET", "/unknown")[0] == 404

shard3 = work / "http-shards" / "part-00000003.mrocs"
backup = work / "part-3.bak.mrocs"
shutil.copy2(shard3, backup)
try:
    two = work / "two.mrocs"
    ShapeSet.from_rdkit([query_mol, query_mol], force_field=ff, gaussian="exact").save(two)
    os.replace(two, shard3)
    assert req("GET", "/health") == (200, {"conformers": 4})

    bad = work / "bad.mrocs"
    ShapeSet.from_rdkit([query_mol]).save(bad)
    os.replace(bad, shard3)
    assert req("GET", "/health")[0] == 503
    assert req("POST", "/screen", {"sdf": query_text})[0] == 503
finally:
    os.replace(backup, shard3)
assert req("GET", "/health") == (200, {"conformers": 3})
print("multi-shard HTTP verified: auto-prep, aligned_sdf, exclusions, sq, 4xx, live refresh, 503 + recovery")
' "$MR_WORK" "$MR_EVIDENCE" "$MR_URL"
cat "$MR_EVIDENCE/http-verify.stdout"
```

After running `Cleanup` in the same shell (at the end of the pass, after any `aligned-hits` step that uses `$MR_URL`), confirm the owned server socket closed:

```bash
if record http-closed "${MR_CURL[@]}" "$MR_URL/health"; then
  exit 1
fi
test "$(cat "$MR_EVIDENCE/http-closed.exit")" -eq 7
```

## Gotchas

- Request fields accept JSON `sdf` or base64 binary `sq` (never both, max `1 MiB` body, up to `32` SDF records, `top_k` in `[1, 1000]`, `max_preiters`/`max_postiters` in `[0, 1000]`); aligned export is requested via `"aligned_sdf": true`, not `format`.
- Single-archive serving keeps one `ShapeSet` resident (`shard_path` is `null`); multi-shard serving keeps shard paths on disk (`shard_path` is a string), refreshes metadata on `/health` when shard files change atomically, and returns `503` if a shard is unreadable, incompatible, or replaced continuously across retries.
- `--source` supports one shared source across shards or one `--source` per archive in shard order (supporting `.sdf.gz`, 3D CXSMILES, and grouped `_record_index` archives).
- If launching a second server instance in the same shell, stop and verify closure of the first before overwriting `MR_SERVER_PID` and use a separate `serve.*.stderr` filename.

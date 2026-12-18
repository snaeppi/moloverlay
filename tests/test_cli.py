import base64
import csv
import json
import lzma
from dataclasses import replace
from http.client import HTTPConnection
from io import BytesIO
import os
from pathlib import Path
import struct
from threading import Event, Thread
import time
import zipfile

import numpy as np
import pytest
from rdkit import Chem

from metalrocs import ColorForceField, ShapeQuery, ShapeSet, screen
from metalrocs._cli import _SourceReader, _aligned_hits, main
from metalrocs._rdkit_io import _iter_byte_lines
from metalrocs._screen import _archive_id
from metalrocs._sdf import _write_aligned_conformers
from metalrocs._server import _ScreenServer
from metalrocs._shapeset_io import (
    _SOURCE_SPANS_ID,
    inspect_archive_metadata,
    read_binary_directory,
    read_source_spans,
    read_source_spans_file,
    source_fingerprint,
)


def _write_sdf(path, molecules):
    with Chem.SDWriter(str(path)) as writer:
        for name, molecule in molecules:
            molecule = Chem.Mol(molecule)
            molecule.SetProp("_Name", name)
            writer.write(molecule, confId=0)


def test_prepare_shards_and_export_ranked_hits(tmp_path, mols):
    source = tmp_path / "input.sdf"
    queries = tmp_path / "query.sdf"
    shards = tmp_path / "shards"
    table = tmp_path / "hits.csv"
    aligned = tmp_path / "aligned.sdf"
    _write_sdf(source, [("other", mols[1]), ("best", mols[0]), ("third", mols[2])])
    _write_sdf(queries, [("query", mols[0])])

    assert main(["prepare", str(source), str(shards), "--shard-size", "1"]) == 0
    archives = sorted(shards.glob("*.mrocs"))
    assert len(archives) == 3
    assert main(["screen", str(queries), *map(str, archives), "--top-k", "2",
                 "--csv", str(table), "--sdf", str(aligned), "--source", str(source)]) == 0

    with table.open(newline="") as channel:
        rows = list(csv.DictReader(channel))
    exported = list(Chem.SDMolSupplier(str(aligned), removeHs=False))
    assert len(rows) == len(exported) == 2
    assert rows[0]["name"] == "best"
    assert int(rows[0]["shard_index"]) == 1
    assert int(rows[0]["mol_index"]) == 1
    for row, molecule in zip(rows, exported):
        assert molecule.GetProp("_Name") == row["name"]
        assert molecule.GetDoubleProp("score") == float(row["score"])
        assert float(row["score"]) == float(row["tanimoto_combo"])
    np.testing.assert_allclose(exported[0].GetConformer().GetPositions(),
                               mols[0].GetConformer().GetPositions(), atol=1e-4)


def test_prepare_3d_cxsmiles_and_write_parquet(tmp_path):
    parquet = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "input.cxsmiles"
    archive = tmp_path / "database.mrocs"
    table = tmp_path / "hits.parquet"
    source.write_text("CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n", encoding="utf-8")
    assert main(["prepare", str(source), str(archive)]) == 0
    assert main(["screen", str(archive), str(archive), "--by", "shape", "--parquet", str(table)]) == 0
    [hit] = parquet.read_table(table).to_pylist()
    assert hit["name"] == "propane"
    assert hit["score"] == pytest.approx(1.0)


@pytest.mark.parametrize("gaussian", ["pubchem", "exact"])
def test_resident_http_server(tmp_path: Path, mols, gaussian):
    source = tmp_path / "queries.sdf"
    _write_sdf(source, [("query", mols[0])])
    force_field = ColorForceField.mills_dean() if gaussian == "exact" else None
    database = ShapeSet.from_rdkit(mols[:2], conf_ids=[0, 0], gaussian=gaussian, force_field=force_field)
    with _ScreenServer(("127.0.0.1", 0), database) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

        def call(method, path, body=None):
            headers = {"Content-Type": "application/json"} if body else {}
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            return response.status, json.load(response)

        try:
            assert call("GET", "/health") == (200, {"conformers": 2})
            request = {"sdf": source.read_text(), "top_k": 1, "transforms": True}
            status, response = call("POST", "/screen", json.dumps(request))
            assert status == 200
            [hit] = response["hits"]
            assert hit["mol_index"] == 0
            assert hit["score"] == pytest.approx(hit["tanimoto_combo"])
            np.testing.assert_allclose(hit["transform"], np.eye(4), atol=1e-4)
            assert call("POST", "/screen", json.dumps({**request, "top_k": 0}))[0] == 400
            assert call("POST", "/screen", json.dumps({**request, "opt_param": 10**400}))[0] == 400
            status, response = call("POST", "/screen", json.dumps({**request, "aligned_sdf": True}))
            assert status == 400
            assert "--source" in response["error"]
            assert call("POST", "/screen", json.dumps({**request, "aligned_sdf": "true"}))[0] == 400
            assert call("POST", "/screen", "[" * 1500 + "]" * 1500)[0] == 400
            assert call("POST", "/screen", json.dumps({**request, "sdf": "malformed"}))[0] == 400
            assert call("GET", "/health") == (200, {"conformers": 2})
        finally:
            connection.close()
            server.shutdown()
            thread.join(timeout=5)


def test_resident_http_server_exports_aligned_sdf(tmp_path, mols):
    source = tmp_path / "library.sdf"
    queries = tmp_path / "query.sdf"
    displaced = Chem.Mol(mols[0])
    conf = displaced.GetConformer()
    for i, xyz in enumerate(conf.GetPositions() + [8, -3, 2]):
        conf.SetAtomPosition(i, xyz)
    _write_sdf(source, [("other", mols[1]), ("best", displaced)])
    _write_sdf(queries, [("query", mols[0])])
    database = ShapeSet.from_sdf(source)
    with _ScreenServer(("127.0.0.1", 0), database, source) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

        def post(**options):
            request = {"sdf": queries.read_text(), "top_k": 2, **options}
            connection.request("POST", "/screen", json.dumps(request), {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 200
            return json.load(response)

        try:
            scores = post()
            result = post(aligned_sdf=True)
            assert set(scores) == {"hits"}
            assert result["hits"] == scores["hits"]
            assert all("transform" not in hit for hit in result["hits"])
            exported = list(Chem.ForwardSDMolSupplier(BytesIO(result["aligned_sdf"].encode()), removeHs=False))
            assert [m.GetProp("_Name") for m in exported] == ["best", "other"]
            for hit, molecule in zip(result["hits"], exported):
                assert molecule.GetDoubleProp("rank") == hit["rank"]
                assert molecule.GetDoubleProp("score") == hit["score"]
            np.testing.assert_allclose(exported[0].GetConformer().GetPositions(),
                                       mols[0].GetConformer().GetPositions(), atol=2e-4)
        finally:
            connection.close()
            server.shutdown()
            thread.join(timeout=5)


def test_grouped_sdf_source_export_selects_nonzero_conf_id(tmp_path, mols):
    source = tmp_path / "grouped.sdf"
    query_sdf = tmp_path / "query.sdf"
    shards_dir = tmp_path / "shards"
    displaced = Chem.Mol(mols[0], confId=1)
    conf = displaced.GetConformer(1)
    for idx, xyz in enumerate(conf.GetPositions() + [7.0, -4.0, 2.0]):
        conf.SetAtomPosition(idx, xyz)
    with Chem.SDWriter(str(source)) as writer:
        for mol, cid, name in ((mols[1], 0, "other"), (mols[0], 0, "target"), (displaced, 1, "target")):
            rec = Chem.Mol(mol, confId=cid)
            rec.SetProp("_Name", name)
            writer.write(rec, confId=cid)
    query_mol = Chem.Mol(displaced, confId=1)
    query_mol.GetConformer(1).SetId(0)
    _write_sdf(query_sdf, [("query", query_mol)])

    cx_path = tmp_path / "bad.cxsmiles"
    cx_path.write_text("CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        main(["prepare", str(cx_path), str(tmp_path / "bad.mrocs"), "--group-by", "_Name"])
    assert exc_info.value.code == 2

    assert main(["prepare", str(source), str(shards_dir), "--shard-size", "2", "--group-by", "_Name"]) == 0
    shards = sorted(shards_dir.glob("*.mrocs"))
    assert len(shards) == 2
    assert ShapeSet.load(shards[1], mmap=True).mol_index.tolist() == [1, 1]
    assert ShapeSet.load(shards[1], mmap=True).conf_id.tolist() == [0, 1]

    aligned = tmp_path / "aligned.sdf"
    assert main([
        "screen", str(query_sdf), *(str(p) for p in shards),
        "--per-conformer", "--top-k", "1", "--source", str(source), "--sdf", str(aligned),
    ]) == 0
    [exported] = list(Chem.SDMolSupplier(str(aligned), removeHs=False))
    assert exported.GetProp("_Name") == "target"
    assert exported.GetIntProp("mol_index") == 1
    assert exported.GetIntProp("conf_id") == 1
    np.testing.assert_allclose(
        exported.GetConformer().GetPositions(),
        displaced.GetConformer(1).GetPositions(),
        atol=2e-4,
    )

    rrf_aligned = tmp_path / "rrf_aligned.sdf"
    assert main([
        "screen", str(query_sdf), *(str(p) for p in shards),
        "--fusion", "rrf", "--top-k", "1", "--source", str(source), "--sdf", str(rrf_aligned),
    ]) == 0
    [rrf_exported] = list(Chem.SDMolSupplier(str(rrf_aligned), removeHs=False))
    assert rrf_exported.GetProp("_Name") == "target"
    assert rrf_exported.GetIntProp("mol_index") == 1
    assert rrf_exported.GetIntProp("conf_id") == 1
    np.testing.assert_allclose(
        rrf_exported.GetConformer().GetPositions(),
        displaced.GetConformer(1).GetPositions(),
        atol=2e-4,
    )

    reloaded_concat = ShapeSet.concat([ShapeSet.load(p) for p in shards])
    query = ShapeSet.from_sdf(query_sdf)
    concat_hits = screen(query, reloaded_concat, top_k=1, per_molecule=False, transforms=True)
    concat_out = tmp_path / "concat_aligned.sdf"
    _write_aligned_conformers(concat_out, _aligned_hits(concat_hits, [source]))
    [concat_mol] = list(Chem.SDMolSupplier(str(concat_out), removeHs=False))
    assert concat_mol.GetProp("_Name") == "target"
    np.testing.assert_allclose(
        concat_mol.GetConformer().GetPositions(),
        displaced.GetConformer(1).GetPositions(),
        atol=2e-4,
    )

    from metalrocs import overlay, write_aligned_sdf

    dup_db = ShapeSet.concat([reloaded_concat, reloaded_concat[2]])
    assert dup_db._record_index is not None and dup_db._record_index.tolist() == [0, 1, 2, 2]
    src_mols = list(Chem.SDMolSupplier(str(source), removeHs=False))
    dup_out = tmp_path / "dup_aligned.sdf"
    write_aligned_sdf(dup_out, src_mols, dup_db, overlay(query, dup_db), indices=[3])
    [dup_mol] = list(Chem.SDMolSupplier(str(dup_out), removeHs=False))
    assert dup_mol.GetProp("_Name") == "target"
    assert dup_mol.GetIntProp("mol_index") == 2
    assert dup_mol.GetIntProp("conf_id") == 1
    np.testing.assert_allclose(
        dup_mol.GetConformer().GetPositions(),
        displaced.GetConformer(1).GetPositions(),
        atol=2e-4,
    )

    legacy_hit = replace(concat_hits[0], _record_index=None)
    with pytest.raises(ValueError, match="without source record indices"):
        list(_aligned_hits([legacy_hit], [source]))


def test_cli_prepare_and_screen_track_b_options_and_sq(tmp_path, mols):
    source = tmp_path / "library.sdf"
    shards_dir = tmp_path / "shards"
    ff_path = tmp_path / "custom.json"
    query_sdf = tmp_path / "query.sdf"
    query_sq = tmp_path / "query.sq"
    table_csv = tmp_path / "hits.csv"
    aligned_sdf = tmp_path / "aligned.sdf"

    with Chem.SDWriter(str(source)) as writer:
        for mol, cid, name in ((mols[1], 0, "other"), (mols[0], 0, "target"), (mols[0], 1, "target")):
            rec = Chem.Mol(mol, confId=cid)
            rec.SetProp("_Name", name)
            writer.write(rec, confId=cid)
    _write_sdf(query_sdf, [("query", mols[0])])

    custom_ff = ColorForceField.mills_dean()
    custom_ff.save(ff_path)

    with pytest.raises(SystemExit) as exc_info:
        main(["prepare", str(source), str(tmp_path / "bad.mrocs"), "--shape-only", "--force-field", "mills-dean"])
    assert exc_info.value.code == 2

    cx_path = tmp_path / "bad.cxsmiles"
    cx_path.write_text("CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc_info:
        main(["prepare", str(cx_path), str(tmp_path / "bad_cx.mrocs"), "--group-by", "_Name"])
    assert exc_info.value.code == 2

    assert main([
        "prepare", str(source), str(shards_dir), "--shard-size", "1",
        "--force-field", str(ff_path), "--gaussian", "exact", "--group-by", "_Name",
    ]) == 0
    preset_db = tmp_path / "preset.mrocs"
    assert main(["prepare", str(source), str(preset_db), "--force-field", "mills-dean"]) == 0
    assert ShapeSet.load(preset_db).force_field == custom_ff
    archives = sorted(shards_dir.glob("*.mrocs"))
    assert len(archives) == 2
    shard0, shard1 = (ShapeSet.load(p, mmap=True) for p in archives)
    assert shard0.force_field == custom_ff and shard0.gaussian == "exact"
    assert shard1.mol_index.tolist() == [1, 1] and shard1.conf_id.tolist() == [0, 1]

    auto_csv = tmp_path / "auto.csv"
    assert main([
        "screen", str(query_sdf), *map(str, archives),
        "--fusion", "rrf", "--rrf-k", "10", "--w-shape", "2.0", "--w-color", "0.5",
        "--starts", "features", "--max-preiters", "4", "--max-postiters", "10",
        "--csv", str(auto_csv),
    ]) == 0
    with auto_csv.open(newline="") as channel:
        auto_rows = list(csv.DictReader(channel))
    assert auto_rows[0]["name"] == "target"
    assert "clash_overlap" not in auto_rows[0]

    q_shape = ShapeSet.from_sdf(query_sdf, force_field=custom_ff, gaussian="exact")
    ShapeQuery(q_shape).with_receptor(mols[0], conf_id=0, cutoff=4.0, weight=1.0).save(query_sq)
    assert main([
        "screen", str(query_sq), *map(str, archives),
        "--clash-weight", "0.5", "--starts", "current",
        "--csv", str(table_csv), "--sdf", str(aligned_sdf), "--source", str(source),
    ]) == 0
    with table_csv.open(newline="") as channel:
        rows = list(csv.DictReader(channel))
    exported = list(Chem.SDMolSupplier(str(aligned_sdf), removeHs=False))
    assert len(rows) == len(exported) == 2
    assert float(rows[0]["clash_overlap"]) > 0.0
    assert exported[0].GetDoubleProp("clash_overlap") == pytest.approx(float(rows[0]["clash_overlap"]))


def test_cli_screen_track_b_parquet(tmp_path, mols):
    parquet = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "library.sdf"
    db_path = tmp_path / "library.mrocs"
    query_sdf = tmp_path / "query.sdf"
    query_sq = tmp_path / "query.sq"
    table_csv = tmp_path / "hits.csv"
    table_parquet = tmp_path / "hits.parquet"
    _write_sdf(source, [("other", mols[1]), ("target", mols[0])])
    _write_sdf(query_sdf, [("query", mols[0])])
    assert main(["prepare", str(source), str(db_path)]) == 0
    ShapeQuery(ShapeSet.from_sdf(query_sdf)).with_receptor(mols[0], conf_id=0, cutoff=4.0, weight=1.0).save(query_sq)
    assert main([
        "screen", str(query_sq), str(db_path),
        "--clash-weight", "0.5", "--starts", "current",
        "--csv", str(table_csv), "--parquet", str(table_parquet),
    ]) == 0
    with table_csv.open(newline="") as channel:
        rows = list(csv.DictReader(channel))
    parquet_rows = parquet.read_table(table_parquet).to_pylist()
    assert len(rows) == len(parquet_rows) == 2
    assert parquet_rows[0]["clash_overlap"] == pytest.approx(float(rows[0]["clash_overlap"]))


def test_http_server_multishard_track_b_and_nonblocking_health(tmp_path, mols):
    source_a = tmp_path / "shard_a.sdf"
    source_b = tmp_path / "shard_b.sdf"
    shard_a = tmp_path / "shard_a.mrocs"
    shard_b = tmp_path / "shard_b.mrocs"
    query_sdf = tmp_path / "query.sdf"
    query_sq = tmp_path / "query.sq"
    _write_sdf(source_a, [("first", mols[1])])
    _write_sdf(source_b, [("target", mols[0])])
    _write_sdf(query_sdf, [("query", mols[0])])

    ff = ColorForceField.mills_dean()
    ShapeSet.from_sdf(source_a, force_field=ff, gaussian="exact").save(shard_a)
    ShapeSet.from_sdf(source_b, force_field=ff, gaussian="exact").save(shard_b)
    q_shape = ShapeSet.from_sdf(query_sdf, force_field=ff, gaussian="exact")
    ShapeQuery(q_shape).with_exclusions([[0.0, 0.0, 0.0]], [1.5], weights=[1.2]).save(query_sq)
    sq_b64 = base64.b64encode(query_sq.read_bytes()).decode("ascii")

    with _ScreenServer(("127.0.0.1", 0), [shard_a, shard_b], [source_a, source_b]) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)

        def call(method, path, payload=None):
            body = None if payload is None else json.dumps(payload)
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            return resp.status, json.load(resp)

        try:
            assert call("GET", "/health") == (200, {"conformers": 2})

            status, body = call("POST", "/screen", {
                "sdf": query_sdf.read_text(),
                "starts": "features",
                "w_shape": 1.5,
                "w_color": 0.5,
                "max_preiters": 5,
                "max_postiters": 15,
                "rrf_k": 20,
                "exclusions": [[0.0, 0.0, 0.0, 1.5, 1.2]],
                "clash_weight": 0.5,
                "aligned_sdf": True,
            })
            assert status == 200
            assert body["hits"][0]["name"] == "target"
            assert body["hits"][0]["shard_index"] == 1
            assert body["hits"][0]["clash_overlap"] > 0.0
            assert len(list(Chem.ForwardSDMolSupplier(BytesIO(body["aligned_sdf"].encode()), removeHs=False))) == 2

            status, sq_body = call("POST", "/screen", {
                "sq": sq_b64,
                "starts": "current",
                "clash_weight": 0.5,
            })
            assert status == 200
            assert sq_body["hits"][0]["name"] == "target"
            assert sq_body["hits"][0]["clash_overlap"] > 0.0

            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "sq": sq_b64})[0] == 400
            assert call("POST", "/screen", {"sq": sq_b64, "exclusions": [[0, 0, 0, 1.5, 1]]})[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "starts": "invalid"})[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "max_preiters": -1})[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "clash_weight": 1.0})[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "w_shape": True})[0] == 400

            npz_sq = tmp_path / "legacy_sq.npz"
            ShapeQuery(q_shape).save(npz_sq)
            npz_b64 = base64.b64encode(npz_sq.read_bytes()).decode("ascii")
            assert call("POST", "/screen", {"sq": npz_b64})[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "fusion": "rrf", "rrf_k": 10**400})[0] == 400
            assert call("POST", "/screen", {
                "sdf": query_sdf.read_text(),
                "exclusions": [[10**400, 0.0, 0.0, 1.5, 1.0]],
            })[0] == 400
            assert call("POST", "/screen", {"sdf": query_sdf.read_text(), "w_shape": 10**400})[0] == 400

            class _TrackedLock:
                def __init__(self, inner):
                    self._inner = inner
                    self.waiting = Event()

                def __enter__(self):
                    if not self._inner.acquire(blocking=False):
                        self.waiting.set()
                        self._inner.acquire()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    self._inner.release()

            orig_lock = server._gpu_lock
            tracked_lock = _TrackedLock(orig_lock)
            server._gpu_lock = tracked_lock
            locked = Event()
            release = Event()

            def hold_gpu():
                with orig_lock:
                    locked.set()
                    release.wait()

            blocker = Thread(target=hold_gpu, daemon=True)
            blocker.start()
            pending_result: dict[str, int] = {}

            def run_blocked_screen():
                conn2 = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                try:
                    conn2.request(
                        "POST", "/screen", json.dumps({"sdf": query_sdf.read_text()}),
                        {"Content-Type": "application/json"},
                    )
                    pending_result["status"] = conn2.getresponse().status
                finally:
                    conn2.close()

            screen_thread = Thread(target=run_blocked_screen, daemon=True)
            try:
                assert locked.wait(timeout=2)
                screen_thread.start()
                assert tracked_lock.waiting.wait(timeout=2)
                health_conn = HTTPConnection("127.0.0.1", server.server_port, timeout=2)
                try:
                    health_conn.request("GET", "/health")
                    health_resp = health_conn.getresponse()
                    assert health_resp.status == 200
                    assert json.load(health_resp) == {"conformers": 2}
                finally:
                    health_conn.close()
                assert not release.is_set()
                assert blocker.is_alive()
                assert "status" not in pending_result
            finally:
                release.set()
                blocker.join(timeout=5)
                if screen_thread.ident is not None:
                    screen_thread.join(timeout=5)
                server._gpu_lock = orig_lock
            assert pending_result["status"] == 200

            def run_queued_after(before_release):
                q_locked = Event()
                q_release = Event()
                q_tracked = _TrackedLock(orig_lock)
                server._gpu_lock = q_tracked

                def hold_again():
                    with orig_lock:
                        q_locked.set()
                        q_release.wait()

                holder = Thread(target=hold_again, daemon=True)
                holder.start()
                q_result: dict[str, int] = {}

                def send_req():
                    c = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        c.request(
                            "POST", "/screen", json.dumps({"sdf": query_sdf.read_text()}),
                            {"Content-Type": "application/json"},
                        )
                        q_result["status"] = c.getresponse().status
                    finally:
                        c.close()

                req_thread = Thread(target=send_req, daemon=True)
                try:
                    assert q_locked.wait(timeout=2)
                    req_thread.start()
                    assert q_tracked.waiting.wait(timeout=2)
                    before_release()
                finally:
                    q_release.set()
                    holder.join(timeout=5)
                    if req_thread.ident is not None:
                        req_thread.join(timeout=5)
                    server._gpu_lock = orig_lock
                return q_result["status"]

            def replace_both_pubchem():
                a_pub = tmp_path / "shard_a_pub.mrocs"
                b_pub = tmp_path / "shard_b_pub.mrocs"
                ShapeSet.from_sdf(source_a, force_field=ff, gaussian="pubchem").save(a_pub)
                ShapeSet.from_sdf(source_b, force_field=ff, gaussian="pubchem").save(b_pub)
                os.replace(a_pub, shard_a)
                os.replace(b_pub, shard_b)

            assert run_queued_after(replace_both_pubchem) == 200
            assert run_queued_after(lambda: shard_b.unlink()) == 503

            ShapeSet.from_rdkit([mols[0]], conf_ids=[0], force_field=ff, gaussian="pubchem").save(shard_b)

            shard_b_tmp = tmp_path / "shard_b_new.mrocs"
            ShapeSet.from_rdkit([mols[0], mols[1]], conf_ids=[0, 0], force_field=ff, gaussian="pubchem").save(shard_b_tmp)
            os.replace(shard_b_tmp, shard_b)
            assert call("GET", "/health") == (200, {"conformers": 3})

            shard_b_bad = tmp_path / "shard_b_bad.mrocs"
            ShapeSet.from_rdkit([mols[0]], conf_ids=[0], force_field=ff, gaussian="exact").save(shard_b_bad)
            os.replace(shard_b_bad, shard_b)
            assert call("GET", "/health")[0] == 503
            assert call("POST", "/screen", {"sdf": query_sdf.read_text()})[0] == 503

            def reset_shards(gauss: str) -> None:
                a_tmp = tmp_path / f"reset_a_{gauss}.mrocs"
                b_tmp = tmp_path / f"reset_b_{gauss}.mrocs"
                ShapeSet.from_sdf(source_a, force_field=ff, gaussian=gauss).save(a_tmp)
                ShapeSet.from_sdf(source_b, force_field=ff, gaussian=gauss).save(b_tmp)
                os.replace(a_tmp, shard_a)
                os.replace(b_tmp, shard_b)

            pub_sq_path = tmp_path / "query_pub.sq"
            ShapeQuery(ShapeSet.from_sdf(query_sdf, force_field=ff, gaussian="pubchem")).save(pub_sq_path)
            pub_sq_b64 = base64.b64encode(pub_sq_path.read_bytes()).decode("ascii")

            orig_snapshot = server._refresh_metadata_snapshot
            import metalrocs._screen as screen_mod
            import metalrocs._server as server_mod
            orig_server_screen = server_mod._run_screen
            snapshot_calls = 0
            screen_ffs: list[ColorForceField | None] = []

            def tracked_screen(queries, *args, **kwargs):
                q_shape = queries if isinstance(queries, ShapeSet) else queries.shape
                screen_ffs.append(q_shape.force_field)
                return orig_server_screen(queries, *args, **kwargs)

            server_mod._run_screen = tracked_screen

            def call_after_refresh(mutate, payload):
                nonlocal snapshot_calls
                snapshot_calls = 0
                screen_ffs.clear()
                triggered = False

                def wrapped_snapshot(*, force: bool = False):
                    nonlocal triggered, snapshot_calls
                    snapshot_calls += 1
                    res = orig_snapshot(force=force)
                    if not force and not triggered:
                        triggered = True
                        mutate()
                    return res

                server._refresh_metadata_snapshot = wrapped_snapshot
                try:
                    return call("POST", "/screen", payload)[0]
                finally:
                    server._refresh_metadata_snapshot = orig_snapshot

            try:
                reset_shards("pubchem")
                assert call_after_refresh(lambda: reset_shards("exact"), {"sdf": query_sdf.read_text()}) == 200
                reset_shards("pubchem")
                assert call_after_refresh(lambda: reset_shards("exact"), {"sq": pub_sq_b64}) == 400
                reset_shards("pubchem")
                assert call_after_refresh(lambda: shard_b.unlink(), {"sdf": query_sdf.read_text()}) == 503
                reset_shards("pubchem")
                assert call_after_refresh(lambda: shard_b.unlink(), {"sq": pub_sq_b64}) == 503
                reset_shards("pubchem")

                def corrupt_one_shard():
                    one_exact = tmp_path / "one_exact.mrocs"
                    ShapeSet.from_sdf(source_b, force_field=ff, gaussian="exact").save(one_exact)
                    os.replace(one_exact, shard_b)

                assert call_after_refresh(corrupt_one_shard, {"sdf": query_sdf.read_text()}) == 503
                reset_shards("pubchem")
                assert call_after_refresh(corrupt_one_shard, {"sq": pub_sq_b64}) == 503

                exact_sq_path = tmp_path / "query_exact.sq"
                ShapeQuery(ShapeSet.from_sdf(query_sdf, force_field=ff, gaussian="exact")).save(exact_sq_path)
                exact_sq_b64 = base64.b64encode(exact_sq_path.read_bytes()).decode("ascii")
                reset_shards("pubchem")
                assert call_after_refresh(lambda: reset_shards("exact"), {"sq": exact_sq_b64}) == 200

                featureless_sdf = tmp_path / "trisilane.sdf"
                featureless_mol = Chem.MolFromSmiles("[SiH3][SiH2][SiH3]")
                assert featureless_mol is not None
                from rdkit.Chem import AllChem
                featureless_mol = Chem.AddHs(featureless_mol)
                AllChem.EmbedMolecule(featureless_mol, randomSeed=1)
                featureless_mol = Chem.RemoveHs(featureless_mol)
                _write_sdf(featureless_sdf, [("trisilane", featureless_mol)])
                assert len(ShapeSet.from_sdf(featureless_sdf, force_field=ff).features) == 0

                featureless_sq_path = tmp_path / "trisilane_ff.sq"
                ShapeQuery(ShapeSet.from_sdf(featureless_sdf, force_field=ff, gaussian="pubchem")).save(featureless_sq_path)
                featureless_sq_b64 = base64.b64encode(featureless_sq_path.read_bytes()).decode("ascii")

                def replace_one_ff():
                    b_none = tmp_path / "b_none.mrocs"
                    ShapeSet.from_sdf(source_b, force_field=None, gaussian="pubchem").save(b_none)
                    os.replace(b_none, shard_b)

                def replace_both_ff():
                    a_none = tmp_path / "a_none.mrocs"
                    b_none = tmp_path / "b_none.mrocs"
                    ShapeSet.from_sdf(source_a, force_field=None, gaussian="pubchem").save(a_none)
                    ShapeSet.from_sdf(source_b, force_field=None, gaussian="pubchem").save(b_none)
                    os.replace(a_none, shard_a)
                    os.replace(b_none, shard_b)

                def replace_both_ff_with_health():
                    replace_both_ff()
                    health_conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        health_conn.request("GET", "/health")
                        health_resp = health_conn.getresponse()
                        health_resp.read()
                        assert health_resp.status == 200
                    finally:
                        health_conn.close()

                reset_shards("pubchem")
                assert call_after_refresh(replace_one_ff, {"sdf": featureless_sdf.read_text()}) == 503
                reset_shards("pubchem")
                assert call_after_refresh(replace_both_ff, {"sdf": featureless_sdf.read_text()}) == 200
                assert server.force_field is None
                assert snapshot_calls >= 2
                assert screen_ffs == [ff, None]
                reset_shards("pubchem")
                assert call_after_refresh(replace_both_ff_with_health, {"sdf": featureless_sdf.read_text()}) == 200
                assert server.force_field is None
                assert snapshot_calls >= 2
                assert screen_ffs == [ff, None]
                reset_shards("pubchem")
                assert call_after_refresh(replace_both_ff_with_health, {"sq": featureless_sq_b64}) == 400
                assert server.force_field is None
                assert screen_ffs == [ff]

                old_a_src = tmp_path / "old_a.sdf"
                old_b_src = tmp_path / "old_b.sdf"
                new_a_src = tmp_path / "new_a.sdf"
                new_b_src = tmp_path / "new_b.sdf"
                _write_sdf(old_a_src, [("old_a", mols[1])])
                _write_sdf(old_b_src, [("old_b", mols[0])])
                _write_sdf(new_a_src, [("new_a", mols[0])])
                _write_sdf(new_b_src, [("new_b", mols[1])])

                def install_named_shards(a_src, b_src, tag):
                    a_tmp = tmp_path / f"{tag}_a.mrocs"
                    b_tmp = tmp_path / f"{tag}_b.mrocs"
                    ShapeSet.from_sdf(a_src, force_field=ff, gaussian="pubchem").save(a_tmp)
                    ShapeSet.from_sdf(b_src, force_field=ff, gaussian="pubchem").save(b_tmp)
                    os.replace(a_tmp, shard_a)
                    os.replace(b_tmp, shard_b)

                orig_load_desc = ShapeSet.__dict__["_load_file"]

                def call_with_midscreen_swap(payload, *, continuous=False):
                    screen_ffs.clear()
                    swaps = 0
                    loads = 0

                    def wrapped_load_file(cls, f, *, mmap):
                        nonlocal swaps, loads
                        shapes = orig_load_desc.__func__(cls, f, mmap=mmap)
                        if mmap:
                            loads += 1
                            if (not continuous and swaps == 0 and loads == 1) or (continuous and loads % 2 == 1):
                                swaps += 1
                                install_named_shards(new_a_src, new_b_src, f"mid_{swaps}")
                        return shapes

                    ShapeSet._load_file = classmethod(wrapped_load_file)
                    try:
                        return call("POST", "/screen", payload)
                    finally:
                        ShapeSet._load_file = orig_load_desc

                for mid_payload in (
                    {"sdf": query_sdf.read_text(), "top_k": 10},
                    {"sq": pub_sq_b64, "top_k": 10},
                ):
                    install_named_shards(old_a_src, old_b_src, "init")
                    status_ok, body_ok = call_with_midscreen_swap(mid_payload, continuous=False)
                    assert status_ok == 200
                    assert len(screen_ffs) == 2
                    assert {h["name"] for h in body_ok["hits"]} == {"new_a", "new_b"}

                    install_named_shards(old_a_src, old_b_src, "init_cont")
                    status_503, _ = call_with_midscreen_swap(mid_payload, continuous=True)
                    assert status_503 == 503
                    assert len(screen_ffs) == 2

                restored_b_backup = tmp_path / "restored_b_backup.mrocs"
                temp_b_src = tmp_path / "temp_b.sdf"
                _write_sdf(temp_b_src, [("temp_b", mols[2])])
                orig_archive_id = screen_mod._archive_id

                def run_replace_and_restore(*, continuous=False):
                    install_named_shards(new_a_src, old_b_src, "rar")
                    restored_b_backup.unlink(missing_ok=True)
                    os.link(shard_b, restored_b_backup)
                    temp_b_file = tmp_path / "temp_b_active.mrocs"
                    ShapeSet.from_sdf(temp_b_src, force_field=ff, gaussian="pubchem").save(temp_b_file)
                    temp_ino = temp_b_file.stat().st_ino
                    screen_ffs.clear()
                    loads = 0
                    swapped = 0

                    def rar_load_file(cls, f, *, mmap):
                        nonlocal loads, swapped
                        shapes = orig_load_desc.__func__(cls, f, mmap=mmap)
                        if mmap:
                            loads += 1
                            if (not continuous and swapped == 0 and loads == 1) or (continuous and loads in (1, 2)):
                                swapped += 1
                                swap_tmp = tmp_path / f"rar_swap_{swapped}.mrocs"
                                ShapeSet.from_sdf(temp_b_src, force_field=ff, gaussian="pubchem").save(swap_tmp)
                                os.replace(swap_tmp, shard_b)
                                temp_ino_box[0] = shard_b.stat().st_ino
                        return shapes

                    temp_ino_box = [temp_ino]

                    def rar_archive_id(fd: int) -> str:
                        res = orig_archive_id(fd)
                        if os.fstat(fd).st_ino == temp_ino_box[0]:
                            restore_tmp = tmp_path / "rar_restore_tmp.mrocs"
                            restore_tmp.unlink(missing_ok=True)
                            os.link(restored_b_backup, restore_tmp)
                            os.replace(restore_tmp, shard_b)
                        return res

                    ShapeSet._load_file = classmethod(rar_load_file)
                    screen_mod._archive_id = rar_archive_id
                    try:
                        return call("POST", "/screen", {"sdf": query_sdf.read_text(), "top_k": 1})
                    finally:
                        ShapeSet._load_file = orig_load_desc
                        screen_mod._archive_id = orig_archive_id

                rar_status_ok, rar_body_ok = run_replace_and_restore(continuous=False)
                assert rar_status_ok == 200
                assert len(screen_ffs) == 2
                assert rar_body_ok["hits"][0]["name"] == "new_a"

                rar_status_503, _ = run_replace_and_restore(continuous=True)
                assert rar_status_503 == 503
                assert len(screen_ffs) == 2
            finally:
                server_mod._run_screen = orig_server_screen
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)


def test_legacy_npz_malformed_self_overlap_rejected(tmp_path, mols):
    good_a = tmp_path / "a.npz"
    good_b = tmp_path / "b.npz"
    bad_b = tmp_path / "bad_scalar.npz"
    bad_bytes = tmp_path / "bad_bytes.npz"
    bad_str = tmp_path / "bad_str.npz"
    bad_method = tmp_path / "bad_method.npz"
    bad_atoms_method = tmp_path / "bad_atoms_method.npz"
    bad_lzma = tmp_path / "bad_lzma.npz"
    bad_two_sov = tmp_path / "bad_two_sov.npz"
    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", mols[0])])
    ShapeSet.from_rdkit([mols[0]], conf_ids=[0]).save(good_a)
    ShapeSet.from_rdkit([mols[1]], conf_ids=[0]).save(good_b)
    with np.load(good_b) as z:
        orig_arrays = dict(z)
    arrays = dict(orig_arrays)
    arrays["self_overlap"] = np.float32(1.0)
    np.savez(bad_b, **arrays)
    arrays["self_overlap"] = np.array(["bad"])
    np.savez(bad_str, **arrays)
    two_sov_arrays = dict(orig_arrays)
    two_sov_arrays["self_overlap"] = np.array([1.0, 2.0], dtype=np.float32)
    np.savez(bad_two_sov, **two_sov_arrays)
    with zipfile.ZipFile(bad_bytes, "w") as out_zip:
        with zipfile.ZipFile(good_b, "r") as src_zip:
            for item in src_zip.infolist():
                if item.filename == "self_overlap.npy":
                    out_zip.writestr("self_overlap", b"not-an-npy-payload")
                else:
                    out_zip.writestr(item, src_zip.read(item.filename))

    def corrupt_member_method(src_path: Path, dst_path: Path, member: bytes) -> None:
        raw_zip = bytearray(src_path.read_bytes())
        name_pos = raw_zip.find(member)
        local_hdr = raw_zip.rfind(b"PK\x03\x04", 0, name_pos)
        raw_zip[local_hdr + 8 : local_hdr + 10] = struct.pack("<H", 99)
        cd_pos = raw_zip.find(b"PK\x01\x02", local_hdr)
        while cd_pos != -1:
            if raw_zip[cd_pos + 46 : cd_pos + 46 + len(member)] == member:
                raw_zip[cd_pos + 10 : cd_pos + 12] = struct.pack("<H", 99)
                break
            cd_pos = raw_zip.find(b"PK\x01\x02", cd_pos + 4)
        dst_path.write_bytes(bytes(raw_zip))

    corrupt_member_method(good_b, bad_method, b"self_overlap.npy")
    corrupt_member_method(good_b, bad_atoms_method, b"atoms.npy")

    with zipfile.ZipFile(bad_lzma, "w") as out_zip:
        with zipfile.ZipFile(good_b, "r") as src_zip:
            for item in src_zip.infolist():
                compress = zipfile.ZIP_LZMA if item.filename == "atoms.npy" else item.compress_type
                out_zip.writestr(item.filename, src_zip.read(item.filename), compress_type=compress)
    raw_lzma = bytearray(bad_lzma.read_bytes())
    lzma_pos = raw_lzma.find(b"atoms.npy") + len(b"atoms.npy") + 9
    raw_lzma[lzma_pos] ^= 0xFF
    bad_lzma.write_bytes(bytes(raw_lzma))
    with zipfile.ZipFile(bad_lzma, "r") as check_zip:
        with pytest.raises(lzma.LZMAError):
            check_zip.read("atoms.npy")

    for bad_path in (bad_b, bad_bytes, bad_str, bad_method, bad_atoms_method, bad_lzma, bad_two_sov):
        with pytest.raises(ValueError, match="self_overlap|NumPy array|corrupt ShapeSet"):
            inspect_archive_metadata(bad_path)
        if bad_path in (bad_method, bad_atoms_method, bad_lzma):
            with pytest.raises(ValueError, match="corrupt ShapeSet"):
                ShapeSet.load(bad_path, mmap=False)
        with pytest.raises(SystemExit) as exc_info:
            main(["screen", str(query_sdf), str(bad_path), "--no-mmap"])
        assert exc_info.value.code == 2

    with _ScreenServer(("127.0.0.1", 0), [good_a, good_b], mmap=False) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request("GET", "/health")
            resp1 = conn.getresponse()
            resp1.read()
            assert resp1.status == 200
            for bad_path in (bad_b, bad_bytes, bad_str, bad_method, bad_atoms_method, bad_lzma, bad_two_sov):
                os.replace(bad_path, good_b)
                conn.request("GET", "/health")
                resp2 = conn.getresponse()
                resp2.read()
                assert resp2.status == 503
                conn.request(
                    "POST", "/screen", json.dumps({"sdf": query_sdf.read_text()}),
                    {"Content-Type": "application/json"},
                )
                resp3 = conn.getresponse()
                resp3.read()
                assert resp3.status == 503
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)


def test_zero_self_overlap_mrocs_rejected(tmp_path, mols):
    good_a = tmp_path / "good_a.mrocs"
    good_b = tmp_path / "good_b.mrocs"
    zero_sov = tmp_path / "zero_sov.mrocs"
    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", mols[0])])
    ShapeSet.from_rdkit([mols[0]], conf_ids=[0]).save(good_a)
    ShapeSet.from_rdkit([mols[1]], conf_ids=[0]).save(good_b)

    with good_b.open("rb") as f:
        entries = read_binary_directory(f)
    sov_off, sov_len = entries[3]
    raw = bytearray(good_b.read_bytes())
    raw[sov_off : sov_off + sov_len] = b"\x00" * sov_len
    zero_sov.write_bytes(bytes(raw))

    for mmap in (True, False):
        with pytest.raises(ValueError, match="self_overlap"):
            inspect_archive_metadata(zero_sov, mmap=mmap)
        with pytest.raises(ValueError, match="self_overlap"):
            ShapeSet.load(zero_sov, mmap=mmap)

    with pytest.raises(SystemExit) as exc_info:
        main(["screen", str(query_sdf), str(zero_sov)])
    assert exc_info.value.code == 2

    with _ScreenServer(("127.0.0.1", 0), [good_a, good_b], mmap=True) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request("GET", "/health")
            resp1 = conn.getresponse()
            resp1.read()
            assert resp1.status == 200

            os.replace(zero_sov, good_b)
            conn.request("GET", "/health")
            resp2 = conn.getresponse()
            resp2.read()
            assert resp2.status == 503

            conn.request(
                "POST", "/screen", json.dumps({"sdf": query_sdf.read_text()}),
                {"Content-Type": "application/json"},
            )
            resp3 = conn.getresponse()
            resp3.read()
            assert resp3.status == 503
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)


def test_oversized_metal_buffer_mrocs_rejected_and_noncontig_prepare_fails(tmp_path, mols, monkeypatch):
    from metalrocs import _core

    good_a = tmp_path / "good_a.mrocs"
    good_b = tmp_path / "good_b.mrocs"
    good_b_next = tmp_path / "good_b_next.mrocs"
    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", mols[0])])
    ShapeSet.from_rdkit([mols[0]], conf_ids=[0]).save(good_a)
    ShapeSet.from_rdkit([mols[1]], conf_ids=[0]).save(good_b)
    ShapeSet.from_rdkit([mols[2]], conf_ids=[0]).save(good_b_next)

    with _ScreenServer(("127.0.0.1", 0), [good_a, good_b], mmap=True) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request("GET", "/health")
            resp1 = conn.getresponse()
            resp1.read()
            assert resp1.status == 200

            monkeypatch.setattr(_core, "_max_buffer_length", lambda: 16)
            for mmap in (True, False):
                with pytest.raises(ValueError, match="maxBufferLength"):
                    inspect_archive_metadata(good_a, mmap=mmap)
                with pytest.raises(ValueError, match="maxBufferLength"):
                    ShapeSet.load(good_a, mmap=mmap)
            with pytest.raises(SystemExit) as exc_info:
                main(["screen", str(query_sdf), str(good_a)])
            assert exc_info.value.code == 2

            os.replace(good_b_next, good_b)
            conn.request("GET", "/health")
            resp2 = conn.getresponse()
            resp2.read()
            assert resp2.status == 503

            conn.request(
                "POST", "/screen", json.dumps({"sdf": query_sdf.read_text()}),
                {"Content-Type": "application/json"},
            )
            resp3 = conn.getresponse()
            resp3.read()
            assert resp3.status == 503
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)

    noncontig_sdf = tmp_path / "noncontig.sdf"
    with Chem.SDWriter(str(noncontig_sdf)) as writer:
        for mol, mol_id in ((mols[0], "A"), (mols[1], "B"), (mols[0], "A")):
            copy = Chem.Mol(mol, confId=0)
            copy.SetProp("mol_id", mol_id)
            writer.write(copy, confId=0)
    shards_out = tmp_path / "noncontig_shards"
    with pytest.raises(SystemExit) as exc_info:
        main(["prepare", str(noncontig_sdf), str(shards_out), "--shard-size", "2", "--group-by", "mol_id"])
    assert exc_info.value.code == 2
    assert not shards_out.exists()


def test_source_spans_index_and_export_fallbacks(tmp_path, mols):
    sdf_source = tmp_path / "library.sdf"
    gz_source = tmp_path / "library.sdf.gz"
    cx_source = tmp_path / "library.cxsmiles"
    query_sdf = tmp_path / "query.sdf"

    displaced = Chem.Mol(mols[0], confId=1)
    displaced.GetConformer(1).SetId(0)
    conf = displaced.GetConformer(0)
    for idx, xyz in enumerate(conf.GetPositions() + [6.0, -2.0, 3.0]):
        conf.SetAtomPosition(idx, xyz)
    with Chem.SDWriter(str(sdf_source)) as writer:
        for mol, cid, name in ((mols[1], 0, "other"), (mols[0], 0, "target"), (displaced, 0, "target")):
            rec = Chem.Mol(mol, confId=cid)
            rec.SetProp("_Name", name)
            writer.write(rec, confId=cid)
    import gzip
    gz_source.write_bytes(gzip.compress(sdf_source.read_bytes()))
    cx_source.write_text(
        "# header\nCCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\nCC |(0,0,0;1.5,0,0.5)| ethane\n",
        encoding="utf-8",
    )
    _write_sdf(query_sdf, [("query", displaced)])

    archive = tmp_path / "grouped.mrocs"
    shards_dir = tmp_path / "shards"
    cx_archive = tmp_path / "cx.mrocs"
    legacy_archive = tmp_path / "legacy.mrocs"

    assert main(["prepare", str(sdf_source), str(archive), "--group-by", "_Name"]) == 0
    assert main(["prepare", str(sdf_source), str(shards_dir), "--shard-size", "1", "--group-by", "_Name"]) == 0
    assert main(["prepare", str(cx_source), str(cx_archive)]) == 0
    ShapeSet.load(archive).save(legacy_archive)

    spans = read_source_spans(archive, [0, 2], sdf_source)
    assert spans is not None and len(spans) == 2
    assert read_source_spans(legacy_archive, [0], sdf_source) is None
    shard_paths = sorted(shards_dir.glob("*.mrocs"))
    assert read_source_spans(shard_paths[1], [0, 1], sdf_source) is not None
    assert read_source_spans(cx_archive, [0, 1], cx_source) is not None

    out_fast = tmp_path / "out_fast.sdf"
    out_legacy = tmp_path / "out_legacy.sdf"
    out_gz = tmp_path / "out_gz.sdf"
    out_cx = tmp_path / "out_cx.sdf"
    out_cx_legacy = tmp_path / "out_cx_legacy.sdf"
    cx_legacy = tmp_path / "cx_legacy.mrocs"
    ShapeSet.load(cx_archive).save(cx_legacy)
    assert main(["screen", str(query_sdf), *map(str, shard_paths), "--top-k", "1", "--per-conformer", "--sdf", str(out_fast), "--source", str(sdf_source)]) == 0
    assert main(["screen", str(query_sdf), str(legacy_archive), "--top-k", "1", "--per-conformer", "--sdf", str(out_legacy), "--source", str(sdf_source)]) == 0
    assert main(["screen", str(query_sdf), str(archive), "--top-k", "1", "--per-conformer", "--sdf", str(out_gz), "--source", str(gz_source)]) == 0
    assert main(["screen", str(cx_archive), str(cx_archive), "--by", "shape", "--top-k", "1", "--sdf", str(out_cx), "--source", str(cx_source)]) == 0
    assert main(["screen", str(cx_legacy), str(cx_legacy), "--by", "shape", "--top-k", "1", "--sdf", str(out_cx_legacy), "--source", str(cx_source)]) == 0

    for sdf_out in (out_fast, out_legacy, out_gz):
        [mol_out] = list(Chem.SDMolSupplier(str(sdf_out), removeHs=False))
        assert mol_out.GetProp("_Name") == "target"
        assert mol_out.GetIntProp("conf_id") == 1
        np.testing.assert_allclose(mol_out.GetConformer().GetPositions(), displaced.GetConformer(0).GetPositions(), atol=2e-4)

    for cx_out in (out_cx, out_cx_legacy):
        [cx_mol] = list(Chem.SDMolSupplier(str(cx_out), removeHs=False))
        assert cx_mol.GetProp("_Name") == "propane"

    with _ScreenServer(
        ("127.0.0.1", 0), ShapeSet.load(archive), sdf_source,
        shard_paths=[archive],
    ) as server:
        thread = Thread(target=server.serve_forever)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            req = json.dumps({"sdf": query_sdf.read_text(), "top_k": 1, "per_molecule": False, "aligned_sdf": True})
            conn.request("POST", "/screen", req, {"Content-Type": "application/json"})
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.load(resp)
            [hit_mol] = list(Chem.ForwardSDMolSupplier(BytesIO(data["aligned_sdf"].encode()), removeHs=False))
            assert hit_mol.GetIntProp("conf_id") == 1

            with sdf_source.open("a", encoding="utf-8") as append_fh:
                append_fh.write("\n")
                rec = Chem.Mol(mols[2], confId=0)
                rec.SetProp("_Name", "extra")
                append_fh.write(Chem.MolToMolBlock(rec) + "$$$$\n")
            assert read_source_spans(archive, [2], sdf_source) is None
            conn.request("POST", "/screen", req, {"Content-Type": "application/json"})
            resp2 = conn.getresponse()
            assert resp2.status == 200
            data2 = json.load(resp2)
            [hit_mol2] = list(Chem.ForwardSDMolSupplier(BytesIO(data2["aligned_sdf"].encode()), removeHs=False))
            assert hit_mol2.GetIntProp("conf_id") == 1
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)


def test_prepare_grouped_with_skip_invalid_and_interleaved_groups_exports_exact_records(tmp_path, mols):
    from rdkit.Chem import AllChem

    displaced = Chem.Mol(mols[2], confId=0)
    conf = displaced.GetConformer(0)
    for atom_idx in range(displaced.GetNumAtoms()):
        pos = conf.GetAtomPosition(atom_idx)
        conf.SetAtomPosition(atom_idx, (pos.x + 50.0, pos.y, pos.z))

    bad_2d = Chem.MolFromSmiles("CCO")
    assert bad_2d is not None
    AllChem.Compute2DCoords(bad_2d)

    sdf_source = tmp_path / "interleaved.sdf"
    with Chem.SDWriter(str(sdf_source)) as writer:
        for mol, cid, name in (
            (mols[1], 0, "target"),
            (mols[0], 0, "other"),
            (bad_2d, 0, "invalid"),
            (displaced, 0, "target"),
        ):
            rec = Chem.Mol(mol, confId=cid)
            rec.SetProp("_Name", name)
            writer.write(rec, confId=cid)

    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", displaced)])
    archive = tmp_path / "grouped.mrocs"
    out_sdf = tmp_path / "out.sdf"

    assert main(["prepare", str(sdf_source), str(archive), "--group-by", "_Name", "--skip-invalid"]) == 0
    spans = read_source_spans(archive, [2], sdf_source)
    assert spans is not None and 2 in spans
    assert sdf_source.read_bytes()[spans[2][0] : spans[2][1]].lstrip().startswith(b"target")

    assert main(["screen", str(query_sdf), str(archive), "--top-k", "1", "--per-conformer", "--sdf", str(out_sdf), "--source", str(sdf_source)]) == 0
    [hit] = list(Chem.SDMolSupplier(str(out_sdf), removeHs=False))
    assert hit.GetProp("_Name") == "target"
    assert hit.GetIntProp("conf_id") == 1
    np.testing.assert_allclose(hit.GetConformer().GetPositions(), displaced.GetConformer(0).GetPositions(), atol=2e-4)


def test_stale_cxsmiles_span_falls_back_when_fingerprint_collides(tmp_path):
    cx_source = tmp_path / "colliding.cxsmiles"
    archive = tmp_path / "colliding.mrocs"
    out_sdf = tmp_path / "out.sdf"

    head_pad = ("# " + "a" * 126 + "\n") * 36
    rec1 = "CCC |(0,0,0;1.5,0,0;3.0,0.1,0.5)| propane  \n"
    rec2 = "CCO |(0,0,0;1.2,1.1,0;0.1,2.2,0.5)| ethanol\n"
    comment_line = "# " + "c" * (len(rec1) - 3) + "\n"
    assert len(rec1.encode()) == len(rec2.encode()) == len(comment_line.encode())
    tail_pad = ("# " + "b" * 126 + "\n") * 96
    cx_source.write_text(head_pad + rec1 + rec2 + comment_line + tail_pad, encoding="utf-8")

    assert main(["prepare", str(cx_source), str(archive)]) == 0
    fp_before = source_fingerprint(cx_source)

    cx_source.write_text(head_pad + comment_line + rec1 + rec2 + tail_pad, encoding="utf-8")
    assert source_fingerprint(cx_source) == fp_before

    query_eth = tmp_path / "ethanol.mrocs"
    ShapeSet.load(archive)[1].save(query_eth)
    assert main(["screen", str(query_eth), str(archive), "--by", "shape", "--top-k", "1", "--sdf", str(out_sdf), "--source", str(cx_source)]) == 0
    [hit] = list(Chem.SDMolSupplier(str(out_sdf), removeHs=False))
    assert hit.GetProp("_Name") == "ethanol"
    assert Chem.MolToSmiles(Chem.RemoveHs(hit)) == "CCO"
    assert any(atom.GetAtomicNum() == 8 for atom in hit.GetAtoms())


def test_cxsmiles_nbsp_comment_and_atomic_midread_replacement(tmp_path, mols, monkeypatch):
    import metalrocs._cli as cli_mod

    nbsp_cx = tmp_path / "nbsp.cxsmiles"
    nbsp_cx.write_text(
        "\u00a0# nbsp comment\nCCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\nCC |(0,0,0;1.5,0,0.5)| ethane\n",
        encoding="utf-8",
    )
    arc = tmp_path / "nbsp.mrocs"
    legacy = tmp_path / "nbsp_legacy.mrocs"
    out_nbsp = tmp_path / "nbsp.sdf"
    assert main(["prepare", str(nbsp_cx), str(arc)]) == 0
    spans = read_source_spans(arc, [0, 1], nbsp_cx)
    assert spans is not None and len(spans) == 2
    ShapeSet.load(arc).save(legacy)
    assert main(["screen", str(arc), str(legacy), "--by", "shape", "--top-k", "1", "--sdf", str(out_nbsp), "--source", str(nbsp_cx)]) == 0
    [hit] = list(Chem.SDMolSupplier(str(out_nbsp), removeHs=False))
    assert hit.GetProp("_Name") == "propane"
    assert Chem.MolToSmiles(Chem.RemoveHs(hit)) == "CCC"

    src = tmp_path / "atomic.sdf"
    new_src = tmp_path / "atomic_new.sdf"
    sdf_arc = tmp_path / "atomic.mrocs"
    sdf_legacy = tmp_path / "atomic_legacy.mrocs"
    _write_sdf(src, [("first", mols[0]), ("second", mols[1])])
    _write_sdf(new_src, [("prepended", mols[2]), ("first", mols[0]), ("second", mols[1])])
    assert main(["prepare", str(src), str(sdf_arc)]) == 0
    ShapeSet.load(sdf_arc).save(sdf_legacy)

    orig_scan = cli_mod._scan_source_spans_file
    swapped = False

    def swap_on_scan(f, *, is_cxsmiles, wanted=None):
        nonlocal swapped
        if not swapped:
            swapped = True
            os.replace(new_src, src)
        return orig_scan(f, is_cxsmiles=is_cxsmiles, wanted=wanted)

    monkeypatch.setattr(cli_mod, "_scan_source_spans_file", swap_on_scan)
    reader = _SourceReader(cache_offsets=False)
    got1 = reader.read(src, [(sdf_legacy, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
    assert swapped
    assert got1[1].GetProp("_Name") == "second"
    got2 = reader.read(src, [(sdf_legacy, None, 0, 0)], expected_atoms={0: mols[2].GetNumHeavyAtoms()})
    assert got2[0].GetProp("_Name") == "prepended"

    trunc_src = tmp_path / "inplace_trunc.sdf"
    trunc_arc = tmp_path / "inplace_trunc.mrocs"
    trunc_legacy = tmp_path / "inplace_trunc_legacy.mrocs"
    _write_sdf(trunc_src, [("first", mols[0]), ("second", mols[1])])
    assert main(["prepare", str(trunc_src), str(trunc_arc)]) == 0
    ShapeSet.load(trunc_arc).save(trunc_legacy)
    truncated = False

    def truncate_on_scan(f, *, is_cxsmiles, wanted=None):
        nonlocal truncated
        spans_result = orig_scan(f, is_cxsmiles=is_cxsmiles, wanted=wanted)
        if not truncated:
            truncated = True
            with trunc_src.open("r+b") as tf:
                tf.truncate(0)
        return spans_result

    monkeypatch.setattr(cli_mod, "_scan_source_spans_file", truncate_on_scan)
    trunc_reader = _SourceReader(cache_offsets=True)
    with pytest.raises(ValueError, match="truncated molecule record|missing molecule records"):
        trunc_reader.read(trunc_src, [(trunc_legacy, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
    assert truncated


def test_cr_only_sdf_and_cxsmiles_prepare_and_export(tmp_path, mols):
    shifted = Chem.Mol(mols[2], confId=0)
    conf = shifted.GetConformer(0)
    for atom_idx in range(shifted.GetNumAtoms()):
        pos = conf.GetAtomPosition(atom_idx)
        conf.SetAtomPosition(atom_idx, (pos.x + 40.0, pos.y, pos.z))

    lf_sdf = tmp_path / "lf.sdf"
    _write_sdf(lf_sdf, [("other", mols[1]), ("best", shifted)])
    cr_sdf = tmp_path / "cr.sdf"
    cr_sdf.write_bytes(lf_sdf.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r").encode("utf-8"))
    assert b"\n" not in cr_sdf.read_bytes()

    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", shifted)])
    assert len(ShapeSet.from_sdf(cr_sdf)) == 2

    sdf_arc = tmp_path / "cr_sdf.mrocs"
    sdf_legacy = tmp_path / "cr_sdf_legacy.mrocs"
    assert main(["prepare", str(cr_sdf), str(sdf_arc)]) == 0
    sdf_spans = read_source_spans(sdf_arc, [0, 1], cr_sdf)
    assert sdf_spans is not None and len(sdf_spans) == 2
    ShapeSet.load(sdf_arc).save(sdf_legacy)

    for idx, arc in enumerate((sdf_arc, sdf_legacy)):
        out = tmp_path / f"cr_sdf_out_{idx}.sdf"
        assert main(["screen", str(query_sdf), str(arc), "--top-k", "1", "--sdf", str(out), "--source", str(cr_sdf)]) == 0
        [hit] = list(Chem.SDMolSupplier(str(out), removeHs=False))
        assert hit.GetProp("_Name") == "best"
        np.testing.assert_allclose(hit.GetConformer().GetPositions(), shifted.GetConformer(0).GetPositions(), atol=2e-4)

    cr_cx = tmp_path / "cr.cxsmiles"
    cr_cx.write_bytes(b"# cr header\rCCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\rCC |(0,0,0;1.5,0,0.5)| ethane\r")
    assert b"\n" not in cr_cx.read_bytes()

    cx_arc = tmp_path / "cr_cx.mrocs"
    cx_legacy = tmp_path / "cr_cx_legacy.mrocs"
    assert main(["prepare", str(cr_cx), str(cx_arc)]) == 0
    cx_spans = read_source_spans(cx_arc, [0, 1], cr_cx)
    assert cx_spans is not None and len(cx_spans) == 2
    ShapeSet.load(cx_arc).save(cx_legacy)

    for idx, arc in enumerate((cx_arc, cx_legacy)):
        out = tmp_path / f"cr_cx_out_{idx}.sdf"
        assert main(["screen", str(cx_arc), str(arc), "--by", "shape", "--top-k", "1", "--sdf", str(out), "--source", str(cr_cx)]) == 0
        [hit] = list(Chem.SDMolSupplier(str(out), removeHs=False))
        assert hit.GetProp("_Name") == "propane"


def test_source_reader_evicts_cached_offsets_on_source_replacement(tmp_path, mols):
    src = tmp_path / "src.sdf"
    tmp_src = tmp_path / "src.tmp.sdf"
    archive = tmp_path / "lib.mrocs"
    legacy = tmp_path / "legacy.mrocs"
    _write_sdf(src, [("first", mols[0]), ("second", mols[1])])
    assert main(["prepare", str(src), str(archive)]) == 0
    ShapeSet.load(archive).save(legacy)

    reader = _SourceReader(cache_offsets=True)
    first_read = reader.read(src, [(legacy, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
    assert first_read[1].GetProp("_Name") == "second"
    assert len(reader._offset_cache) == 1

    _write_sdf(tmp_src, [("first", mols[0]), ("replaced", mols[2])])
    os.replace(tmp_src, src)
    second_read = reader.read(src, [(legacy, None, 1, 1)], expected_atoms={1: mols[2].GetNumHeavyAtoms()})
    assert second_read[1].GetProp("_Name") == "replaced"
    assert len(reader._offset_cache) == 1


def test_sdf_formfeed_and_nbsp_delimiters_and_deleted_resident_archive(tmp_path, mols):
    shifted = Chem.Mol(mols[2], confId=0)
    conf = shifted.GetConformer(0)
    for atom_idx in range(shifted.GetNumAtoms()):
        pos = conf.GetAtomPosition(atom_idx)
        conf.SetAtomPosition(atom_idx, (pos.x + 35.0, pos.y, pos.z))

    base_sdf = tmp_path / "base.sdf"
    _write_sdf(base_sdf, [("first", mols[1]), ("target", shifted)])
    base_bytes = base_sdf.read_bytes()
    delim = b"\n$$$$\n" if b"\r\n" not in base_bytes else b"\r\n$$$$\r\n"
    nl = b"\r\n" if b"\r\n" in base_bytes else b"\n"

    query_sdf = tmp_path / "query.sdf"
    _write_sdf(query_sdf, [("query", shifted)])
    expected_smiles = Chem.MolToSmiles(Chem.RemoveHs(shifted))

    for tag, prefix in (("ff", b"\x0c"), ("nbsp", "\u00a0".encode("utf-8"))):
        sdf_file = tmp_path / f"{tag}.sdf"
        sdf_file.write_bytes(base_bytes.replace(delim, nl + prefix + b"$$$$" + nl))
        arc = tmp_path / f"{tag}.mrocs"
        legacy = tmp_path / f"{tag}_legacy.mrocs"
        assert main(["prepare", str(sdf_file), str(arc)]) == 0
        spans = read_source_spans(arc, [0, 1], sdf_file)
        assert spans is not None and len(spans) == 2
        ShapeSet.load(arc).save(legacy)

        for idx, db_path in enumerate((arc, legacy)):
            out_sdf = tmp_path / f"{tag}_out_{idx}.sdf"
            assert main(["screen", str(query_sdf), str(db_path), "--top-k", "1", "--sdf", str(out_sdf), "--source", str(sdf_file)]) == 0
            [hit] = list(Chem.SDMolSupplier(str(out_sdf), removeHs=False))
            assert hit.GetProp("_Name") == "target"
            assert Chem.MolToSmiles(Chem.RemoveHs(hit)) == expected_smiles
            np.testing.assert_allclose(hit.GetConformer().GetPositions(), shifted.GetConformer(0).GetPositions(), atol=2e-4)

    res_src = tmp_path / "resident.sdf"
    res_arc = tmp_path / "resident.mrocs"
    _write_sdf(res_src, [("first", mols[1]), ("target", shifted)])
    assert main(["prepare", str(res_src), str(res_arc)]) == 0
    with res_arc.open("rb") as af:
        res_id = _archive_id(af.fileno())
        resident_db = ShapeSet._load_file(af, mmap=False)
    res_arc.unlink()

    with _ScreenServer(
        ("127.0.0.1", 0),
        resident_db,
        res_src,
        mmap=False,
        shard_paths=[res_arc],
        shard_archive_ids=[res_id],
    ) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        try:
            conn.request(
                "POST",
                "/screen",
                json.dumps({"sdf": query_sdf.read_text(), "top_k": 1, "aligned_sdf": True}),
                {"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            assert resp.status == 200
            data = json.load(resp)
            [hit] = list(Chem.ForwardSDMolSupplier(BytesIO(data["aligned_sdf"].encode()), removeHs=False))
            assert hit.GetProp("_Name") == "target"
            assert Chem.MolToSmiles(Chem.RemoveHs(hit)) == expected_smiles
        finally:
            conn.close()
            server.shutdown()
            thread.join(timeout=5)


def test_truncated_archive_span_fallback_and_linear_byte_lines(tmp_path, mols, monkeypatch):
    from metalrocs import _shapeset_io as shapeset_io

    src = tmp_path / "src.sdf"
    arc = tmp_path / "lib.mrocs"
    _write_sdf(src, [("first", mols[0]), ("second", mols[1])])
    assert main(["prepare", str(src), str(arc)]) == 0
    fp = source_fingerprint(src)

    full_bytes = arc.read_bytes()
    with arc.open("rb") as f:
        real_entries = shapeset_io.read_binary_directory(f, include_unknown_skippable=True)
    meta_off, meta_len = real_entries[shapeset_io._SOURCE_META_ID]
    spans_off, _ = real_entries[_SOURCE_SPANS_ID]
    span_size = shapeset_io._SPAN_ENTRY.size
    state = {"meta_read": False, "span_short_read": False}

    class _ShortSpanHandle:
        def __init__(self, data: bytes):
            self._inner = BytesIO(data)
            self._pos = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def seek(self, pos: int) -> int:
            self._pos = pos
            return self._inner.seek(pos)

        def read(self, n: int = -1) -> bytes:
            start = self._pos
            data = self._inner.read(n)
            self._pos = self._inner.tell()
            if start == meta_off and len(data) == meta_len:
                state["meta_read"] = True
            if start >= spans_off and n == span_size:
                state["span_short_read"] = True
                return data[:12]
            return data

    monkeypatch.setattr(
        shapeset_io,
        "read_binary_directory",
        lambda f, include_unknown_skippable=False: real_entries,
    )
    assert read_source_spans_file(_ShortSpanHandle(full_bytes[:meta_off + 4]), [1], fp) is None
    assert not state["meta_read"]

    assert read_source_spans_file(_ShortSpanHandle(full_bytes), [1], fp) is None
    assert state["meta_read"] and state["span_short_read"]

    state["meta_read"] = False
    state["span_short_read"] = False
    orig_open = Path.open

    def open_short_arc(self, *args, **kwargs):
        if self == arc:
            return _ShortSpanHandle(full_bytes)
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_short_arc)
    out_mols = _SourceReader().read(src, [(arc, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
    assert state["meta_read"] and state["span_short_read"]
    assert out_mols[1].GetProp("_Name") == "second"

    oversize_entries = dict(real_entries)
    oversize_entries[shapeset_io._SOURCE_META_ID] = (meta_off, 4 * 1024**3)

    class _NoLargeReadHandle:
        def __init__(self, data: bytes):
            self._inner = BytesIO(data)
            self._pos = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def seek(self, pos: int) -> int:
            self._pos = pos
            return self._inner.seek(pos)

        def read(self, n: int = -1) -> bytes:
            start = self._pos
            if n > 4096 or start == meta_off:
                raise AssertionError(f"unexpected read at {start} of length {n}")
            data = self._inner.read(n)
            self._pos = self._inner.tell()
            return data

    monkeypatch.setattr(
        shapeset_io,
        "read_binary_directory",
        lambda f, include_unknown_skippable=False: oversize_entries,
    )
    assert read_source_spans_file(_NoLargeReadHandle(full_bytes), [1], fp) is None
    monkeypatch.setattr(
        Path,
        "open",
        lambda self, *args, **kwargs: _NoLargeReadHandle(full_bytes) if self == arc else orig_open(self, *args, **kwargs),
    )
    out_mols_oversize = _SourceReader().read(src, [(arc, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
    assert out_mols_oversize[1].GetProp("_Name") == "second"
    monkeypatch.undo()

    sample = b"ab\r\ncd\ref\x0c$$$$\r\ngh\n"
    expected_sample = [
        (b"ab\r\n", 0, 4),
        (b"cd\r", 4, 7),
        (b"ef\x0c$$$$\r\n", 7, 16),
        (b"gh\n", 16, 19),
    ]
    for cs in (1, 2, 3, 5, 7, 64):
        assert list(_iter_byte_lines(BytesIO(sample), chunk_size=cs)) == expected_sample

    big_line = b"a" * (16 * 1024 * 1024) + b"\n"
    t_line0 = time.perf_counter()
    long_res = list(_iter_byte_lines(BytesIO(big_line), chunk_size=65536))
    t_line1 = time.perf_counter()
    assert len(long_res) == 1 and long_res[0][1] == 0 and long_res[0][2] == len(big_line)
    assert (t_line1 - t_line0) < 1.0

    line = b"  1.0000  2.0000  3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
    big = (line * 16 + b"$$$$\n") * 4000
    t0 = time.perf_counter()
    count = sum(1 for _ in _iter_byte_lines(BytesIO(big), chunk_size=1_048_576))
    elapsed = time.perf_counter() - t0
    assert count == 4000 * 17
    assert elapsed < 1.0


def test_fifo_source_export_and_bounded_prepare_spans(tmp_path, mols):
    import gzip
    from metalrocs._cli import _iter_cxsmiles_with_spans
    from metalrocs._rdkit_io import iter_rdkit_spans_packed, iter_sdf_packed

    plain_sdf = tmp_path / "plain.sdf"
    _write_sdf(plain_sdf, [("first", mols[0]), ("second", mols[1])])
    plain_bytes = plain_sdf.read_bytes()
    gz_buf = BytesIO()
    with gzip.GzipFile(fileobj=gz_buf, mode="wb") as gz_out:
        gz_out.write(plain_bytes)
    gz_bytes = gz_buf.getvalue()

    arc = tmp_path / "plain.mrocs"
    assert main(["prepare", str(plain_sdf), str(arc)]) == 0

    plain_cx = tmp_path / "plain.cxsmiles"
    plain_cx.write_text(
        "CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\nCC |(0,0,0;1.5,0,0.5)| ethane\n",
        encoding="utf-8",
    )
    plain_cx_bytes = plain_cx.read_bytes()
    cx_gz_buf = BytesIO()
    with gzip.GzipFile(fileobj=cx_gz_buf, mode="wb") as cx_gz_out:
        cx_gz_out.write(plain_cx_bytes)
    cx_gz_bytes = cx_gz_buf.getvalue()

    cx_arc = tmp_path / "plain_cx.mrocs"
    assert main(["prepare", str(plain_cx), str(cx_arc)]) == 0

    for suffix, payload, split_header in (
        (".sdf", plain_bytes, False),
        (".sdf.gz", gz_bytes, True),
    ):
        fifo = tmp_path / f"stream{suffix}"
        os.mkfifo(fifo)

        def _feed(target=fifo, data=payload, split=split_header):
            with target.open("wb", buffering=0) as pipe:
                if split:
                    pipe.write(data[:1])
                    time.sleep(0.02)
                    pipe.write(data[1:2])
                    time.sleep(0.02)
                    pipe.write(data[2:])
                else:
                    pipe.write(data)

        writer = Thread(target=_feed, daemon=True)
        writer.start()
        try:
            read_back = _SourceReader().read(fifo, [(arc, None, 1, 1)], expected_atoms={1: mols[1].GetNumHeavyAtoms()})
            assert read_back[1].GetProp("_Name") == "second"
        finally:
            writer.join(timeout=5)

    cx_fifo = tmp_path / "split_stream.cxsmiles.gz"
    os.mkfifo(cx_fifo)

    def _feed_cx_split():
        with cx_fifo.open("wb", buffering=0) as pipe:
            pipe.write(cx_gz_bytes[:1])
            time.sleep(0.02)
            pipe.write(cx_gz_bytes[1:2])
            time.sleep(0.02)
            pipe.write(cx_gz_bytes[2:])

    cx_split_writer = Thread(target=_feed_cx_split, daemon=True)
    cx_split_writer.start()
    try:
        got_cx_gz = _SourceReader().read(cx_fifo, [(cx_arc, None, 1, 1)], expected_atoms={1: 2})
        assert got_cx_gz[1].GetProp("_Name") == "ethane"
    finally:
        cx_split_writer.join(timeout=5)

    blocks = plain_bytes.split(b"$$$$\n")
    for tag, open_fifo, first_payload, arc_path, expected_name, expected_heavy, split in (
        ("sdf", tmp_path / "open_writer.sdf", blocks[0] + b"$$$$\n", arc, "first", mols[0].GetNumHeavyAtoms(), False),
        ("cx", tmp_path / "open_writer.cxsmiles", b"CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n", cx_arc, "propane", 3, False),
        (
            "sdf_gz",
            tmp_path / "open_writer.sdf.gz",
            gzip.compress(blocks[0] + b"$$$$\n"),
            arc,
            "first",
            mols[0].GetNumHeavyAtoms(),
            True,
        ),
        (
            "cx_gz",
            tmp_path / "open_writer.cxsmiles.gz",
            gzip.compress(b"CCC |(0,0,0;1.5,0,0;2,1,0.5)| propane\n"),
            cx_arc,
            "propane",
            3,
            True,
        ),
    ):
        os.mkfifo(open_fifo)
        done = Event()
        state: dict[str, bool] = {}

        def _feed_until_done(target=open_fifo, data=first_payload, do_split=split, ev=done, out=state):
            with target.open("wb", buffering=0) as pipe:
                if do_split:
                    pipe.write(data[:1])
                    time.sleep(0.02)
                    pipe.write(data[1:])
                else:
                    pipe.write(data)
                out["waited"] = ev.wait(timeout=5.0)

        open_writer = Thread(target=_feed_until_done, daemon=True)
        open_writer.start()
        try:
            read_early = _SourceReader().read(open_fifo, [(arc_path, None, 0, 0)], expected_atoms={0: expected_heavy})
            assert open_writer.is_alive(), f"{tag} FIFO waited for EOF"
            assert read_early[0].GetProp("_Name") == expected_name
        finally:
            done.set()
            open_writer.join(timeout=5)
        assert state.get("waited") is True

    prep_fifo = tmp_path / "prep.sdf"
    os.mkfifo(prep_fifo)
    fifo_spans: dict[int, tuple[int, int, int]] = {}
    fifo_info: dict[str, object] = {}

    def _feed_prep():
        with prep_fifo.open("wb") as pipe:
            pipe.write(plain_bytes)

    prep_writer = Thread(target=_feed_prep, daemon=True)
    prep_writer.start()
    try:
        batches = list(
            iter_sdf_packed(
                prep_fifo, 1, True, True, False, False, 1, None, None,
                record_spans=fifo_spans, source_info=fifo_info,
            )
        )
        assert len(batches) == 2
        assert fifo_spans == {}
        assert "fingerprint" not in fifo_info
    finally:
        prep_writer.join(timeout=5)

    skip_sdf = tmp_path / "skip_invalid.sdf"
    invalid_block = b"\n\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
    skip_sdf.write_bytes(blocks[0] + b"$$$$\n" + invalid_block + b"$$$$\n" + blocks[1] + b"$$$$\n")
    for w in (1, 2):
        skip_spans: dict[int, tuple[int, int, int]] = {}
        packed_batches = list(
            iter_sdf_packed(
                skip_sdf, 10, True, True, False, True, w, None, None,
                record_spans=skip_spans,
            )
        )
        assert len(packed_batches) == 1
        assert sorted(skip_spans) == [0, 2]

    cx_skip = tmp_path / "skip_planar.cxsmiles"
    planar_line = "CCC |(0,0,0;1.5,0,0;3,0,0)| planar\n"
    valid_line = "CCC |(0,0,0;1.5,0,0;2,1,0.5)| valid3d\n"
    cx_skip.write_text(planar_line * 500 + valid_line, encoding="utf-8")
    for w in (1, 2):
        cx_spans: dict[int, tuple[int, int, int]] = {}
        cx_batches = list(
            iter_rdkit_spans_packed(
                _iter_cxsmiles_with_spans(cx_skip, True),
                10, True, True, w, None, cx_spans,
            )
        )
        assert len(cx_batches) == 1
        assert sorted(cx_spans) == [500]
    cx_shards = tmp_path / "cx_skip_shards"
    cx_out_sdf = tmp_path / "cx_skip_out.sdf"
    assert main(["prepare", str(cx_skip), str(cx_shards), "--shard-size", "10", "--skip-invalid"]) == 0
    [cx_shard_arc] = sorted(cx_shards.glob("*.mrocs"))
    assert main(["screen", str(cx_shard_arc), str(cx_shard_arc), "--by", "shape", "--top-k", "1", "--sdf", str(cx_out_sdf), "--source", str(cx_skip)]) == 0
    [cx_hit] = list(Chem.SDMolSupplier(str(cx_out_sdf), removeHs=False))
    assert cx_hit.GetProp("_Name") == "valid3d"


def test_source_reader_single_flight_oversize_span_and_digest_gating(tmp_path, mols, monkeypatch):
    import gzip
    import threading
    import metalrocs._cli as cli_mod
    import metalrocs._rdkit_io as rdkit_io_mod
    from metalrocs._rdkit_io import record_digest

    src_legacy = tmp_path / "legacy.sdf"
    _write_sdf(src_legacy, [("first", mols[0]), ("second", mols[1])])
    arc_legacy = tmp_path / "legacy.mrocs"
    ShapeSet.from_sdf(src_legacy).save(arc_legacy)

    reader = _SourceReader(cache_offsets=True)
    orig_scan = cli_mod._scan_source_spans_file
    scan_lock = threading.Lock()
    scan_calls = 0

    def _wrapped_scan(f, *, is_cxsmiles: bool, wanted=None):
        nonlocal scan_calls
        with scan_lock:
            scan_calls += 1
        time.sleep(0.05)
        return orig_scan(f, is_cxsmiles=is_cxsmiles, wanted=wanted)

    monkeypatch.setattr(cli_mod, "_scan_source_spans_file", _wrapped_scan)
    barrier = threading.Barrier(6)
    results = [""] * 6
    errors = []

    def _worker(slot: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            out = reader.read(
                src_legacy,
                [(arc_legacy, None, 1, 1)],
                expected_atoms={1: mols[1].GetNumHeavyAtoms()},
            )
            results[slot] = out[1].GetProp("_Name")
        except BaseException as exc:
            errors.append(exc)

    threads = [Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert results == ["second"] * 6
    assert scan_calls == 1
    cached_id, cached_arr = reader._offset_cache[src_legacy.resolve()]
    assert isinstance(cached_id, str)
    assert cached_arr.dtype == np.uint64
    assert cached_arr.flags.writeable is False
    monkeypatch.undo()

    first_blk, second_blk, _ = src_legacy.read_bytes().split(b"$$$$\n")
    big_pad = first_blk + b">  <PAD>\n" + (b"x" * 180_000) + b"\n\n"
    zero_digest_src = tmp_path / "zero_digest.sdf"
    zero_digest_src.write_bytes(big_pad + b"$$$$\n" + second_blk + b"$$$$\n")
    zero_digest_arc = tmp_path / "zero_digest.mrocs"
    assert main(["prepare", str(zero_digest_src), str(zero_digest_arc)]) == 0

    forged_src = tmp_path / "forged.sdf"
    forged_bytes = (
        second_blk.replace(b"second", b"wrong_")
        + b"$$$$"
        + (b" " * 300)
        + b"\n"
        + big_pad
        + b"$$$$\n"
        + second_blk
        + b"$$$$\n"
    )
    forged_src.write_bytes(forged_bytes)
    forged_arc = tmp_path / "forged.mrocs"
    assert main(["prepare", str(forged_src), str(forged_arc)]) == 0

    read_sizes: list[int] = []
    orig_open = Path.open

    def _tracking_open(self, mode="r", *args, **kwargs):
        fh = orig_open(self, mode, *args, **kwargs)
        if self in (zero_digest_src, forged_src) and "b" in mode and "r" in mode:
            orig_read = fh.read

            def _wrapped_read(size=-1):
                if size is not None and size > 0:
                    read_sizes.append(size)
                return orig_read(size)

            fh.read = _wrapped_read
        return fh

    monkeypatch.setattr(Path, "open", _tracking_open)
    monkeypatch.setattr(
        cli_mod,
        "read_source_spans_file",
        lambda af, idxs, expected_fingerprint: {idx: (0, len(big_pad), 0) for idx in idxs},
    )
    out_zero = _SourceReader().read(zero_digest_src, [(zero_digest_arc, None, 1, 1)])
    assert out_zero[1].GetProp("_Name") == "second"
    assert read_sizes and max(read_sizes) <= 65_536

    read_sizes.clear()
    forged_digest = record_digest(forged_bytes)
    monkeypatch.setattr(
        cli_mod,
        "read_source_spans_file",
        lambda af, idxs, expected_fingerprint: {idx: (0, len(forged_bytes), forged_digest) for idx in idxs},
    )
    out_forged = _SourceReader().read(forged_src, [(forged_arc, None, 2, 2)])
    assert out_forged[2].GetProp("_Name") == "second"
    assert read_sizes and max(read_sizes) <= 65_536
    monkeypatch.undo()

    digest_calls = 0
    orig_rdkit_digest = rdkit_io_mod.record_digest
    orig_cli_digest = cli_mod.record_digest

    def _spy_rdkit_digest(raw: bytes) -> int:
        nonlocal digest_calls
        digest_calls += 1
        return orig_rdkit_digest(raw)

    def _spy_cli_digest(raw: bytes) -> int:
        nonlocal digest_calls
        digest_calls += 1
        return orig_cli_digest(raw)

    monkeypatch.setattr(rdkit_io_mod, "record_digest", _spy_rdkit_digest)
    monkeypatch.setattr(cli_mod, "record_digest", _spy_cli_digest)

    gz_src = tmp_path / "src.sdf.gz"
    gz_src.write_bytes(gzip.compress(src_legacy.read_bytes()))
    ShapeSet.from_sdf(src_legacy)
    assert digest_calls == 0
    assert main(["prepare", str(src_legacy), str(tmp_path / "out.npz")]) == 0
    assert digest_calls == 0
    assert main(["prepare", str(gz_src), str(tmp_path / "gz.mrocs")]) == 0
    assert digest_calls == 0

    fifo = tmp_path / "digest_fifo.sdf"
    os.mkfifo(fifo)

    def _feed_fifo():
        with fifo.open("wb") as pipe:
            pipe.write(src_legacy.read_bytes())

    writer = Thread(target=_feed_fifo, daemon=True)
    writer.start()
    try:
        out_fifo = _SourceReader().read(fifo, [(arc_legacy, None, 1, 1)])
        assert out_fifo[1].GetProp("_Name") == "second"
    finally:
        writer.join(timeout=5)
    assert digest_calls == 0

    assert main(["prepare", str(src_legacy), str(tmp_path / "reg.mrocs")]) == 0
    assert digest_calls > 0


def test_cli_and_http_color_gradient_flag(mols, tmp_path):
    from metalrocs._server import _screen_request

    q_path = tmp_path / "q.sdf"
    lib_path = tmp_path / "lib.sdf"
    db_path = tmp_path / "lib.mrocs"
    out_csv = tmp_path / "out.csv"
    with Chem.SDWriter(str(q_path)) as w:
        w.write(mols[0], confId=0)
    with Chem.SDWriter(str(lib_path)) as w:
        for m in mols[:4]:
            w.write(m, confId=0)
    assert main(["prepare", str(lib_path), str(db_path)]) == 0
    assert main([
        "screen", str(q_path), str(db_path),
        "--opt-param", "0.5", "--color-gradient", "--csv", str(out_csv),
    ]) == 0
    with out_csv.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4

    sdf_text = q_path.read_text()
    _, _, _, opts = _screen_request({"sdf": sdf_text, "opt_param": 0.5, "color_gradient": True})
    assert opts["color_gradient"] is True
    with pytest.raises(ValueError, match="color_gradient"):
        _screen_request({"sdf": sdf_text, "color_gradient": "yes"})

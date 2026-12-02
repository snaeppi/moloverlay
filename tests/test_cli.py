import csv
import json
from dataclasses import replace
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
from rdkit import Chem

from metalrocs import ColorForceField, ShapeSet, screen
from metalrocs._cli import _aligned_hits, main
from metalrocs._sdf import _write_aligned_conformers
from metalrocs._server import _ScreenServer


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

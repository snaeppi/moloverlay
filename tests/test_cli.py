import csv
import json
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Thread

import numpy as np
import pytest
from rdkit import Chem

from metalrocs import ColorForceField, ShapeSet
from metalrocs._cli import main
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

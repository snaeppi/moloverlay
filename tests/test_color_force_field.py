import json

import numpy as np
import pytest
from rdkit.Chem import rdShapeAlign
from rdkit.Geometry import Point3D

from conftest import embed
from metalrocs import ColorForceField, ShapeSet, overlay, score


@pytest.mark.parametrize("extension", [".mrocs", ".npz"])
def test_weighted_cross_type_color_survives_archive_and_selection(tmp_path, extension):
    model = ColorForceField({"donor": (), "basic": ()}, radii=[1.1, 1.5], interactions=[[1, 0.4], [0.4, 1]])
    xyz = [[0, 0, 0]]
    query = ShapeSet.from_arrays(
        xyz, [1.7], force_field=model, feature_coords=xyz, feature_types=[1], feature_weights=[2]
    )
    fit = ShapeSet.from_arrays(
        xyz, [1.7], force_field=model, feature_coords=xyz, feature_types=[2], feature_radii=[1.8]
    )
    path = tmp_path / f"custom{extension}"
    ShapeSet.concat([query, fit]).save(path)
    loaded = ShapeSet.load(path, mmap=extension == ".mrocs")[[1, 0]]

    kappa = np.pi / (4 * np.pi / (3 * 2.7)) ** (2 / 3)
    alpha, beta = kappa / np.square([1.1, 1.8])
    overlap = 2.7**2 * (np.pi / (alpha + beta)) ** 1.5 * 2 * 0.4
    expected_tanimoto = overlap / (
        2.7**2 * (np.pi / (2 * alpha)) ** 1.5 * 4 + 2.7**2 * (np.pi / (2 * beta)) ** 1.5 - overlap
    )
    for result in (score(query, loaded), overlay(query, loaded, opt_param=0.0)):
        np.testing.assert_allclose(result.color_overlap[0], overlap, rtol=2e-6)
        np.testing.assert_allclose(result.color_tanimoto, [expected_tanimoto, 1], rtol=2e-6)
    assert loaded.force_field == model
    standard = ShapeSet.from_arrays(xyz, [1.7], feature_coords=xyz, feature_types=[1])
    with pytest.raises(ValueError):
        score(standard, loaded)


def test_mills_dean_and_custom_smarts_extract_features():
    alkane = embed("CCCC", 1)
    model = ColorForceField.mills_dean()
    custom = ShapeSet.from_rdkit([alkane], force_field=model, workers=2)
    np.testing.assert_array_equal(custom.features[:, 3], [model.type_id("hydrophobe")] * 4)
    assert len(ShapeSet.from_rdkit([alkane]).features) == 0

    model = ColorForceField({"carbon bond": "[#6]-[#6]"})
    custom = ShapeSet.from_rdkit([alkane], force_field=model)
    actual = custom.features[:, :3] @ custom.frame[0, :3, :3].T + custom.frame[0, :3, 3]
    xyz = alkane.GetConformer().GetPositions()
    np.testing.assert_allclose(actual, (xyz[:3] + xyz[1:4]) / 2, atol=3e-7)


@pytest.mark.parametrize("custom", [False, True])
def test_rdkit_shape_options_score_input_geometry(custom):
    ref = embed("CC(=O)O", 1)
    fit = embed("CC(=O)N", 1, seed=501)
    ref_options = rdShapeAlign.ShapeInputOptions()
    ref_options.atomSubset = [0, 1, 2, 3]
    ref_options.notColorAtoms = [3]
    ref_options.atomRadii = [(0, 2.0)]
    fit_options = rdShapeAlign.ShapeInputOptions()
    fit_options.atomSubset = [1, 2, 3]
    fit_options.atomRadii = [(1, 1.4)]
    if custom:
        ref_options.customFeatures = [(2, Point3D(0.5, -0.5, 1), 1.5)]
        fit_options.customFeatures = [(2, Point3D(0.5, 0.5, 1), 1.2)]
    shapes = ShapeSet.from_rdkit(
        [ref, fit], shape_options=[ref_options, fit_options], workers=2,
        gaussian="exact" if custom else "pubchem",
    )
    result = score(shapes[0], shapes[1])
    assert len(shapes[0].atoms) == 4
    assert len(shapes[1].atoms) == 3
    if not custom:
        expected = rdShapeAlign.ScoreMol(ref, fit, ref_options, fit_options, 0, 0)
        np.testing.assert_allclose([result.shape_tanimoto[0], result.color_tanimoto[0]], expected, atol=2e-5)
        return

    kappa = np.pi / (4 * np.pi / (3 * 2.7)) ** (2 / 3)
    alpha, beta = kappa / np.square([1.5, 1.2])
    cross = (np.pi / (alpha + beta)) ** 1.5 * np.exp(-alpha * beta / (alpha + beta))
    self_sum = (np.pi / (2 * alpha)) ** 1.5 + (np.pi / (2 * beta)) ** 1.5
    np.testing.assert_allclose(result.color_tanimoto, cross / (self_sum - cross), atol=2e-5)


def test_indefinite_color_interactions_are_rejected():
    with pytest.raises(ValueError, match="positive semidefinite"):
        ColorForceField({"donor": (), "basic": ()}, interactions=[[1, 3], [3, 1]])


def test_color_force_field_json_round_trip_and_validation(tmp_path):
    class _IndexedSmarts:
        def __getitem__(self, idx):
            return ("O", "N")[idx]

    np_field = ColorForceField({"donor": np.array(["[#7,#8]"]), "acceptor": (p for p in ("O", "N"))})
    assert np_field.smarts == (("[#7,#8]",), ("O", "N"))
    seq_field = ColorForceField({"indexed": _IndexedSmarts(), "mapped": {"S": 1, "P": 2}})
    assert seq_field.smarts == (("O", "N"), ("S", "P"))

    mills = ColorForceField.mills_dean()
    payload = mills.to_json(indent=2)
    assert ColorForceField.from_json(payload) == mills
    sorted_payload = json.dumps(mills.to_dict(), sort_keys=True)
    assert ColorForceField.from_json(sorted_payload) == mills

    path = tmp_path / "mills-dean.json"
    mills.save(path)
    assert ColorForceField.load(path) == mills
    assert ColorForceField.from_json(path.read_bytes()) == mills

    minimal = ColorForceField.from_dict({"definitions": {"donor": "[#7,#8]", "empty": []}})
    assert minimal.names == ("donor", "empty")
    assert minimal.smarts == (("[#7,#8]",), ())
    assert minimal.radii == pytest.approx([1.08265, 1.08265])

    for bad_dict in (
        [],
        {"definitions": {"donor": "N"}, "extra": 1},
        {"radii": [1.0]},
        {"definitions": {"donor": {"nested": "N"}}},
        {"definitions": {"donor": b"N"}},
        {"definitions": {"donor": np.array(["N"])}},
        {"definitions": {"donor": (p for p in ["N"])}},
        {"definitions": {"donor": "N"}, "radii": [True]},
        {"definitions": {"donor": "N"}, "interactions": [[True]]},
        {"names": None, "definitions": {"donor": "N"}},
        {"names": "donor", "definitions": {"donor": "N"}},
        {"names": ["donor", "donor"], "definitions": {"donor": "N"}},
        {"names": ["other"], "definitions": {"donor": "N"}},
        {"names": ["donor"], "definitions": {"donor": "N", "acceptor": "O"}},
    ):
        with pytest.raises(ValueError):
            ColorForceField.from_dict(bad_dict)

    for bad_json in (
        "{not json",
        '{"definitions": {"a": "N", "a": "O"}}',
        '{"definitions": {"a": "N"}, "radii": [NaN]}',
        123,
    ):
        with pytest.raises(ValueError):
            ColorForceField.from_json(bad_json)

"""Checks on the published DUD-E enrichment reports. No GPU needed.

The bounds below sit about twice the worst value these reports show, which is an
ROC-AUC difference of 0.00085 and a molecule Spearman of 0.99891, both on the
color channel. A search that regressed would move ROC-AUC by more than 0.01.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
RESULTS = BENCHMARKS / "results"
DIVERSE_TARGETS = ("akt1", "ampc", "cp3a4", "cxcr4", "gcr", "hivpr", "hivrt", "kif11")
MEASURES = ("shape", "color", "combo")
MAX_ABS_DELTA_AUC = 0.002
MIN_MOLECULE_SPEARMAN = 0.998


def reports() -> list[Path]:
    return sorted(RESULTS.glob("*-dude-enrichment*.json"))


@pytest.mark.parametrize("path", reports(), ids=lambda p: p.stem)
def test_report_is_consistent_and_matches_rdkit(path: Path) -> None:
    report = json.loads(path.read_text())
    for row in report["targets"]:
        where = f"{path.name} {row['target']}"
        for measure in MEASURES:
            agreement = row["conformer_agreement"][measure]
            assert agreement["pairs"] == row["conformers"], where
            assert agreement["bad_scores"] == 0, where

            histogram = agreement.get("abs_delta_histogram")
            if histogram is not None:
                edges = agreement["abs_delta_edges"]
                assert len(histogram) == len(edges) - 1, where
                assert sum(histogram) == agreement["pairs"], where

            enrichment = row["enrichment"][measure]
            delta = enrichment["moloverlay"]["roc_auc"] - enrichment["rdkit"]["roc_auc"]
            assert delta == pytest.approx(enrichment["delta"]["roc_auc"]), where
            assert abs(delta) <= MAX_ABS_DELTA_AUC, f"{where} {measure} AUC delta {delta}"
            assert enrichment["molecule_spearman"] >= MIN_MOLECULE_SPEARMAN, where


def test_a_report_covers_every_diverse_target() -> None:
    covered = [
        path.name
        for path in reports()
        if {row["target"] for row in json.loads(path.read_text())["targets"]} == set(DIVERSE_TARGETS)
    ]
    assert covered, f"no report covers all of {DIVERSE_TARGETS}"


@pytest.mark.parametrize("script", ("validation.py", "external_exact.py"))
def test_stage2_scripts_pass_self_test(script: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(BENCHMARKS / script), "--self-test"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_stage2_published_validation_and_external_reports_are_consistent() -> None:
    dude_files = sorted(RESULTS.glob("*-dude-ablations*.json"))
    lit_files = sorted(RESULTS.glob("*-lit-pcba-validation*.json"))
    ext_files = sorted(RESULTS.glob("*-external-exact-comparison*.json"))
    assert dude_files and lit_files and ext_files

    dude = json.loads(dude_files[-1].read_text())
    assert {row["target"] for row in dude["targets"]} == set(DIVERSE_TARGETS)
    for row in dude["targets"]:
        assert row["molecules"] == row["actives"] + row["inactives"]
        for metrics in row["methods"].values():
            assert 0.0 <= metrics["roc_auc"] <= 1.0
            assert 0.0 <= metrics["bedroc_20"] <= 1.0
            assert metrics["ef_1pct"] >= 0.0

    lit = json.loads(lit_files[-1].read_text())
    assert len(lit["targets"]) >= 6
    for row in lit["targets"]:
        assert row["molecules"] == row["actives"] + row["inactives"]
        assert "consensus" in row["methods"] and "multiquery_rrf" in row["methods"]
        for metrics in row["methods"].values():
            assert 0.0 <= metrics["roc_auc"] <= 1.0
            assert 0.0 <= metrics["bedroc_20"] <= 1.0
            assert metrics["ef_1pct"] >= 0.0

    ext = json.loads(ext_files[-1].read_text())
    fp = ext["exact_gaussian_cdpl"]["fixed_pose_shape_tanimoto"]
    assert fp["pairs"] >= 100 and fp["max_abs_diff"] < 1e-5 and fp["spearman"] > 0.99999
    for scheme in ("gasteiger", "mmff"):
        esp = ext["esp_espsim"][scheme]
        assert esp["pairs"] >= 100 and esp["max_abs_diff"] < 1e-5 and esp["spearman"] > 0.99999


def test_validation_helpers_checkpoint_keys_and_cache_noop(tmp_path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("bench_validation", BENCHMARKS / "validation.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    p1 = mod._checkpoint_path("dude-ablations", "akt1", 10, revision="abc1234")
    p2 = mod._checkpoint_path("dude-ablations", "akt1", 10, revision="def5678")
    p3 = mod._checkpoint_path("dude-ablations", "akt1", 10, clash_weight=0.5, revision="abc1234")
    p4 = mod._checkpoint_path("dude-ablations", "akt1", 10, esp_weight=1.0, revision="abc1234")
    assert len({p1, p2, p3, p4}) == 4

    tdir = tmp_path / "akt1"
    tdir.mkdir()
    for fname in mod.DUDE_REQUIRED_FILES:
        (tdir / fname).write_text("cached\n")
    mod._ensure_dude_targets(["akt1"], cache_root=tmp_path)

    same_sign, exact = mod._formal_charge_match_fracs(["CC", "[NH4+]", "[O-]C=O", "[NH3+]CC[NH3+]"], 1)
    assert same_sign == pytest.approx(0.5)
    assert exact == pytest.approx(0.25)

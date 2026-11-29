"""Checks on the published DUD-E enrichment reports. No GPU needed.

The bounds below sit about twice the worst value these reports show, which is an
ROC-AUC difference of 0.00085 and a molecule Spearman of 0.99891, both on the
color channel. A search that regressed would move ROC-AUC by more than 0.01.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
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
            delta = enrichment["metal_rocs"]["roc_auc"] - enrichment["rdkit"]["roc_auc"]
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

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def run_index(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(directory / "index.py"), *args],
        capture_output=True, text=True,
    )


def _write_stage2_fixtures(results: Path) -> None:
    (results / "2026-12-13-resident-http.json").write_text(json.dumps({
        "date": "2026-12-13",
        "versions": {"metal-rocs": "abc1234"},
        "machine": {"chip": "Apple M4 Pro"},
        "request": {"top_k": 25, "transforms": False},
        "libraries": [
            {
                "conformers": 100_000,
                "archive_bytes": 24 * 1024 * 1024,
                "rss_ready_kib": 40 * 1024,
                "rss_after_requests_kib": 64 * 1024,
                "first_request_ms": 140.0,
                "warm_requests_ms": [85.0, 82.0, 84.0],
            },
            {
                "conformers": 1_000_000,
                "archive_bytes": 240 * 1024 * 1024,
                "rss_ready_kib": 42 * 1024,
                "rss_after_requests_kib": 280 * 1024,
                "first_request_ms": 910.0,
                "warm_requests_ms": [790.0, 780.0, 785.0],
            },
        ],
    }))
    (results / "2026-12-13-track-b.json").write_text(json.dumps({
        "kind": "track-b",
        "date": "2026-12-13",
        "versions": {"metal-rocs": "abc1234"},
        "machine": {"chip": "Apple M4 Pro"},
        "rounds": 3,
        "runs": {
            "base": {
                "scores-only": [{"seconds": 0.50, "work": 500_000, "errors": 0}],
            },
            "candidate": {
                "load": [{"seconds": 0.01, "work": 60_000_000, "errors": 0}],
                "scores-only": [
                    {"seconds": 0.40, "work": 500_000, "errors": 0},
                    {"seconds": 0.41, "work": 500_000, "errors": 0},
                ],
                "weighted-color": [
                    {"seconds": 0.44, "work": 500_000, "errors": 0},
                    {"seconds": 0.46, "work": 500_000, "errors": 0},
                ],
                "color-grad": [{"seconds": 0.62, "work": 500_000, "errors": 0}],
                "exclusions": [{"seconds": 0.30, "work": 180_000, "errors": 0}],
                "starts-atoms": [{"seconds": 0.12, "work": 2_000, "errors": 0}],
                "starts-features": [{"seconds": 0.08, "work": 2_000, "errors": 0}],
                "exact": [{"seconds": 0.44, "work": 500_000, "errors": 0}],
                "esp": [{"seconds": 0.05, "work": 5_000, "errors": 0}],
                "screen-64k": [{"seconds": 2.4, "work": 1_050_000, "errors": 0}],
                "screen-256k": [{"seconds": 2.1, "work": 1_050_000, "errors": 0}],
                "screen-1m": [{"seconds": 2.0, "work": 1_050_000, "errors": 0}],
            },
        },
    }))
    (results / "2026-12-13-lit-pcba-validation.json").write_text(json.dumps({
        "date": "2026-12-13",
        "dataset": "LIT-PCBA",
        "study": "lit-pcba",
        "confs_per_mol": 10,
        "versions": {"metal-rocs": "abc1234"},
        "machine": {"gpu": "Apple M4 Pro"},
        "methods": ["pubchem_opt1", "mills_dean_opt05", "exclusions", "consensus", "esp_rescore"],
        "targets": [
            {
                "target": "ESR1_ago",
                "methods": {
                    "pubchem_opt1": {"roc_auc": 0.62, "bedroc_20": 0.18, "ef_1pct": 4.0},
                    "mills_dean_opt05": {"roc_auc": 0.66, "bedroc_20": 0.21, "ef_1pct": 5.2},
                    "exclusions": {"roc_auc": 0.64, "bedroc_20": 0.19, "ef_1pct": 4.5},
                    "consensus": {"roc_auc": 0.70, "bedroc_20": 0.25, "ef_1pct": 6.4},
                    "esp_rescore": {"roc_auc": 0.65, "bedroc_20": 0.20, "ef_1pct": 4.8},
                },
            },
            {
                "target": "TP53",
                "methods": {
                    "pubchem_opt1": {"roc_auc": 0.58, "bedroc_20": 0.12, "ef_1pct": 2.1},
                    "mills_dean_opt05": {"roc_auc": 0.60, "bedroc_20": 0.14, "ef_1pct": 2.8},
                    "exclusions": {"roc_auc": 0.59, "bedroc_20": 0.13, "ef_1pct": 2.4},
                    "esp_rescore": {"roc_auc": 0.61, "bedroc_20": 0.15, "ef_1pct": 3.0},
                },
            },
        ],
    }))
    (results / "2026-12-13-dude-ablations.json").write_text(json.dumps({
        "date": "2026-12-13",
        "dataset": "DUD-E",
        "study": "dude-ablations",
        "confs_per_mol": 10,
        "versions": {"metal-rocs": "abc1234"},
        "machine": {"gpu": "Apple M4 Pro"},
        "methods": ["pubchem_opt1", "pubchem_color_grad", "mills_dean_opt05", "exclusions", "esp_rescore"],
        "targets": [
            {
                "target": "akt1",
                "methods": {
                    "pubchem_opt1": {"roc_auc": 0.78, "bedroc_20": 0.42, "ef_1pct": 16.0},
                    "pubchem_color_grad": {"roc_auc": 0.80, "bedroc_20": 0.45, "ef_1pct": 17.5},
                    "mills_dean_opt05": {"roc_auc": 0.81, "bedroc_20": 0.46, "ef_1pct": 18.0},
                    "exclusions": {"roc_auc": 0.79, "bedroc_20": 0.43, "ef_1pct": 16.5},
                    "esp_rescore": {"roc_auc": 0.80, "bedroc_20": 0.44, "ef_1pct": 17.0},
                },
            },
        ],
    }))
    (results / "2026-12-13-external-exact.json").write_text(json.dumps({
        "date": "2026-12-13",
        "versions": {"metal-rocs": "abc1234"},
        "machine": {"chip": "Apple M4 Pro"},
        "exact_gaussian_cdpl": {
            "fixed_pose_shape_tanimoto": {"max_abs_diff": 3.2e-7, "mean_abs_diff": 4.1e-8},
        },
        "esp_espsim": {
            "gasteiger": {"max_abs_diff": 8.4e-7, "mean_abs_diff": 1.2e-7},
        },
    }))


def test_readme_index_is_current() -> None:
    result = run_index(BENCHMARKS, "--check")
    assert result.returncode == 0, result.stderr


def test_json_only_reports_keep_provenance_and_rerun_order(tmp_path) -> None:
    for name in ("index.py", "reports.py"):
        shutil.copy(BENCHMARKS / name, tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    for suffix in ("-10", "-2", ""):
        (results / f"2026-11-29-test{suffix}.json").write_text(
            '{"targets": [], "versions": {"metal-rocs": "1234567-dirty"}}'
        )
    readme = tmp_path / "README.md"
    original = "# Benchmarks\n\n<!-- begin results index -->\n<!-- end results index -->\n"
    readme.write_text(original)
    stale = run_index(tmp_path, "--check")
    assert stale.returncode == 1
    assert readme.read_text() == original

    generated = run_index(tmp_path)
    assert generated.returncode == 0, generated.stderr
    rows = [line for line in readme.read_text().splitlines() if line.startswith("| 2026-")]
    assert len(rows) == 3
    for line, suffix in zip(rows, ("", "-2", "-10")):
        name = f"2026-11-29-test{suffix}"
        assert f"[{name}](results/{name}.json)" in line
        assert "`1234567-dirty`" in line
    assert run_index(tmp_path, "--check").returncode == 0


def test_stage2_report_kinds_and_index_headlines(tmp_path) -> None:
    for name in ("index.py", "reports.py"):
        shutil.copy(BENCHMARKS / name, tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    _write_stage2_fixtures(results)
    readme = tmp_path / "README.md"
    readme.write_text("# Benchmarks\n\n<!-- begin results index -->\n<!-- end results index -->\n")

    assert run_index(tmp_path).returncode == 0
    assert run_index(tmp_path, "--check").returncode == 0

    text = readme.read_text()
    assert "| resident-http | Apple M4 Pro | `abc1234` | 2 sizes up to 1,000,000 confs, 785.0 ms warm |" in text
    assert "| track-b | Apple M4 Pro | `abc1234` | 11 modes, 1,234,756 pairs/s |" in text
    assert "| validation | Apple M4 Pro | `abc1234` | LIT-PCBA, 2 targets, 5 modes, mean AUC 0.600 |" in text
    assert "| validation | Apple M4 Pro | `abc1234` | DUD-E, 1 targets, 5 modes, mean AUC 0.780 |" in text
    assert "| external-comparison | Apple M4 Pro | `abc1234` | CDPL max diff 3.20e-07, ESP-Sim max diff 8.40e-07 |" in text


def test_plot_renders_stage2_figures_deterministically(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    results = tmp_path / "results"
    results.mkdir()
    _write_stage2_fixtures(results)
    out1 = tmp_path / "fig1"
    out2 = tmp_path / "fig2"

    for out in (out1, out2):
        proc = subprocess.run(
            [sys.executable, str(BENCHMARKS / "plot.py"), "--results-dir", str(results), "--output-dir", str(out)],
            capture_output=True, text=True,
        )
        assert proc.returncode == 0, proc.stderr

    expected = [
        f"{stem}-{mode}.svg"
        for stem in ("resident-http", "track-b", "lit-pcba", "ablations")
        for mode in ("light", "dark")
    ]
    assert sorted(p.name for p in out1.glob("*.svg")) == sorted(expected)
    for name in expected:
        raw1 = (out1 / name).read_bytes()
        raw2 = (out2 / name).read_bytes()
        assert raw1.startswith(b"<?xml") or b"<svg" in raw1[:256]
        assert raw1 == raw2, f"{name} is not deterministic"


def test_track_d_cli_rejects_mismatched_and_duplicate_labels(tmp_path) -> None:
    proc = subprocess.run(
        [sys.executable, str(BENCHMARKS / "track_d.py"), "--labels", "a", "b"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "distinct label" in proc.stderr

    pkg_a = tmp_path / "a"
    pkg_b = tmp_path / "b"
    pkg_a.mkdir()
    pkg_b.mkdir()
    dup = subprocess.run(
        [sys.executable, str(BENCHMARKS / "track_d.py"), str(pkg_a), str(pkg_b), "--labels", "same", "same"],
        capture_output=True, text=True,
    )
    assert dup.returncode != 0
    assert "distinct label" in dup.stderr


def test_reports_and_index_handle_empty_and_edge_case_reports(tmp_path) -> None:
    spec = importlib.util.spec_from_file_location("bench_reports", BENCHMARKS / "reports.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.track_b_rates({"runs": {}}) == ("", {})
    report = {
        "runs": {
            "base": {"scores-only": [{"seconds": 1.0, "work": 100, "errors": 0}]},
            "head": {
                "load": [{"seconds": 0.01, "work": 50_000_000, "errors": 0}],
                "scores-only": [{"seconds": 0.5, "work": 100, "errors": 0}],
            },
        }
    }
    variant, summary = mod.track_b_rates(report)
    assert variant == "head"
    assert list(summary) == ["scores-only"]
    assert summary["scores-only"]["median_rate"] == pytest.approx(200.0)

    for name in ("index.py", "reports.py"):
        shutil.copy(BENCHMARKS / name, tmp_path)
    results = tmp_path / "results"
    results.mkdir()
    (results / "2026-12-13-empty-track-b.json").write_text(json.dumps({
        "kind": "track-b",
        "runs": {},
    }))
    (results / "2026-12-13-reordered-validation.json").write_text(json.dumps({
        "kind": "validation",
        "dataset": "Custom",
        "methods": ["mills_dean_opt05", "pubchem_opt1"],
        "targets": [
            {"target": "t1", "methods": {"mills_dean_opt05": {"roc_auc": 0.90, "ef_1pct": 10.0}}},
            {"target": "t2", "methods": {"pubchem_opt1": {"roc_auc": 0.70, "ef_1pct": 5.0}}},
        ],
    }))
    readme = tmp_path / "README.md"
    readme.write_text("# Benchmarks\n\n<!-- begin results index -->\n<!-- end results index -->\n")
    assert run_index(tmp_path).returncode == 0
    text = readme.read_text()
    assert "| track-b | - | - | see report |" in text
    assert "| validation | - | - | Custom, 2 targets, 2 modes, mean AUC 0.700 |" in text

from pathlib import Path
import shutil
import subprocess
import sys

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def run_index(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(directory / "index.py"), *args],
        capture_output=True, text=True,
    )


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

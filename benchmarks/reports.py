import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

TRACK_B_CASE_NAMES = frozenset({
    "weighted-color", "color-grad", "exclusions", "starts-atoms", "starts-features",
    "exact", "esp", "screen-64k", "screen-256k", "screen-1m",
})
TRACK_B_RATE_CASES = TRACK_B_CASE_NAMES | frozenset({"scores-only", "joint"})


@dataclass(frozen=True)
class Report:
    path: Path
    data: dict

    @property
    def kind(self) -> str:
        explicit = self.data.get("kind")
        if explicit in ("resident-http", "track-b", "validation", "external-comparison"):
            return explicit
        if "throughput" in self.data:
            return "throughput"
        libraries = self.data.get("libraries")
        if (
            isinstance(libraries, list)
            and libraries
            and "request" in self.data
            and all(isinstance(row, dict) and "warm_requests_ms" in row for row in libraries)
        ):
            return "resident-http"
        runs = self.data.get("runs")
        if (
            isinstance(runs, dict)
            and runs
            and any(
                isinstance(cases, dict) and TRACK_B_CASE_NAMES.intersection(cases)
                for cases in runs.values()
            )
        ):
            return "track-b"
        targets = self.data.get("targets")
        if isinstance(targets, list) and targets and all("enrichment" in row for row in targets):
            return "enrichment"
        if isinstance(targets, list) and targets and all("methods" in row for row in targets):
            return "validation"
        if "exact_gaussian_cdpl" in self.data or "esp_espsim" in self.data:
            return "external-comparison"
        return "other"


def report_order(path: Path) -> tuple[str, str, int]:
    date, family = path.stem[:10], path.stem[11:]
    suffix = re.fullmatch(r"(.+)-(\d+)", family)
    return (date, suffix[1], int(suffix[2])) if suffix else (date, family, 1)


def read_reports(directory: Path) -> list[Report]:
    return [
        Report(path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(directory.glob("*.json"), key=report_order)
    ]


def rdkit_align_only_rates(pool: dict) -> list[float]:
    return [
        run["pairs"] / (run["wall_s"] * (run["align_cpu_s"] / (run["align_cpu_s"] + run["prepare_cpu_s"])))
        for run in pool["runs"]
    ]


def track_b_rates(
    report: dict,
    variant: str | None = None,
    *,
    rate_cases_only: bool = True,
) -> tuple[str, dict[str, dict[str, float]]]:
    runs = report.get("runs")
    if not isinstance(runs, dict) or not runs:
        return "", {}
    chosen = variant if variant is not None else list(runs)[-1]
    cases = runs.get(chosen)
    if not isinstance(cases, dict):
        return chosen, {}
    summary = {}
    for case, samples in cases.items():
        if rate_cases_only and case not in TRACK_B_RATE_CASES:
            continue
        if not samples:
            continue
        valid = [
            row for row in samples
            if isinstance(row, dict) and row.get("seconds", 0) > 0 and "work" in row
        ]
        if not valid:
            continue
        rates = [row["work"] / row["seconds"] for row in valid]
        times_ms = [row["seconds"] * 1000.0 for row in valid]
        summary[case] = {
            "median_rate": statistics.median(rates),
            "min_rate": min(rates),
            "max_rate": max(rates),
            "median_ms": statistics.median(times_ms),
            "min_ms": min(times_ms),
            "max_ms": max(times_ms),
            "work": float(valid[0]["work"]),
        }
    return chosen, summary


def validation_baseline(report: dict) -> str | None:
    targets = report.get("targets") or []
    if not targets:
        return None
    methods = report.get("methods") or list(targets[0].get("methods", ()))
    if not methods:
        return None
    if "pubchem_opt1" in methods and any("pubchem_opt1" in row.get("methods", {}) for row in targets):
        return "pubchem_opt1"
    for method in methods:
        if any(method in row.get("methods", {}) for row in targets):
            return method
    return None

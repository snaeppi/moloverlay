import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Report:
    path: Path
    data: dict

    @property
    def kind(self) -> str:
        if "throughput" in self.data:
            return "throughput"
        targets = self.data.get("targets")
        if isinstance(targets, list) and targets and all("enrichment" in row for row in targets):
            return "enrichment"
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

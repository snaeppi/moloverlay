"""Build the results index table in ``benchmarks/README.md``.

Run ``python benchmarks/index.py`` to rewrite the table, or ``--check`` to fail
when it is stale. Standard library only, so the check needs no GPU and no
optional dependency.
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from pathlib import Path

from reports import read_reports, track_b_rates, validation_baseline

HERE = Path(__file__).parent
RESULTS = HERE / "results"
README = HERE / "README.md"
BEGIN = "<!-- begin results index -->"
END = "<!-- end results index -->"
SHA = re.compile(r"`([0-9a-f]{7,40}(?:-dirty)?)`")
CHIP = re.compile(r"Apple M\d+(?: (?:Pro|Max|Ultra))?")
HEADER = (
    "| Date | Report | Kind | Chip | moloverlay commit | Headline |",
    "| --- | --- | --- | --- | --- | --- |",
)


def headline(report: dict, kind: str) -> str:
    if kind == "throughput":
        rate = report["throughput"]["moloverlay"]["overlays_per_s"]["median"]
        return f"{rate:,.0f} overlays/s"
    if kind == "enrichment":
        worst = max(
            abs(row["enrichment"]["combo"]["delta"]["roc_auc"]) for row in report["targets"]
        )
        return f"{len(report['targets'])} targets, worst combo ROC-AUC delta {worst:.5f}"
    if kind == "resident-http":
        libs = sorted(report["libraries"], key=lambda row: row["conformers"])
        largest = libs[-1]
        warm = statistics.median(largest["warm_requests_ms"])
        return f"{len(libs)} sizes up to {largest['conformers']:,} confs, {warm:.1f} ms warm"
    if kind == "track-b":
        _, summary = track_b_rates(report)
        if not summary:
            return "see report"
        ref_key = "scores-only" if "scores-only" in summary else next(iter(summary))
        unit = "fits/s" if ref_key == "esp" else "pairs/s"
        return f"{len(summary)} modes, {summary[ref_key]['median_rate']:,.0f} {unit}"
    if kind == "validation":
        dataset = report.get("dataset", "dataset")
        targets = report.get("targets") or []
        baseline = validation_baseline(report)
        if not targets or baseline is None:
            return "see report"
        methods = report.get("methods") or list(targets[0].get("methods", ()))
        aucs = [
            row["methods"][baseline]["roc_auc"]
            for row in targets
            if baseline in row.get("methods", {})
        ]
        if not aucs:
            return "see report"
        mean_auc = statistics.mean(aucs)
        return f"{dataset}, {len(targets)} targets, {len(methods)} modes, mean AUC {mean_auc:.3f}"
    if kind == "external-comparison":
        parts = []
        cdpl = report.get("exact_gaussian_cdpl")
        if isinstance(cdpl, dict) and "fixed_pose_shape_tanimoto" in cdpl:
            parts.append(f"CDPL max diff {cdpl['fixed_pose_shape_tanimoto']['max_abs_diff']:.2e}")
        esp = report.get("esp_espsim")
        if isinstance(esp, dict) and "gasteiger" in esp:
            parts.append(f"ESP-Sim max diff {esp['gasteiger']['max_abs_diff']:.2e}")
        return ", ".join(parts) if parts else "see report"
    return "see report"


def chip_of(report: dict, prose: str) -> str:
    machine = report.get("machine", {})
    for value in (machine.get("chip"), machine.get("gpu")):
        if value:
            return value
    found = CHIP.search(prose)
    return found.group(0) if found else "-"


def commits_of(report: dict, prose: str) -> str:
    version = report.get("versions", {}).get("moloverlay")
    if version:
        return f"`{version}`"
    named = [v for k, v in report.items() if k.endswith("commit") and isinstance(v, str)]
    found = named or list(dict.fromkeys(SHA.findall(prose)))
    return " to ".join(f"`{sha}`" for sha in found[:2]) if found else "-"


def rows() -> list[str]:
    table_rows = []
    for entry in read_reports(RESULTS):
        report, kind = entry.data, entry.kind
        path = entry.path
        report_path = path.with_suffix(".md")
        if report_path.is_file():
            prose = report_path.read_text(encoding="utf-8")
        else:
            report_path, prose = path, ""
        date = report.get("date") or path.stem[:10]
        table_rows.append(
            f"| {date} | [{path.stem}](results/{report_path.name}) | {kind}"
            f" | {chip_of(report, prose)} | {commits_of(report, prose)} | {headline(report, kind)} |"
        )
    return table_rows


def render(text: str, table_rows: list[str]) -> str:
    start = text.index(BEGIN) + len(BEGIN)
    end = text.index(END, start)
    return "\n".join([text[:start], *HEADER, *table_rows, text[end:]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail when the table is stale")
    args = parser.parse_args()

    text = README.read_text(encoding="utf-8")
    table_rows = rows()
    updated = render(text, table_rows)
    if args.check:
        if updated != text:
            print(f"{README} is stale. Run: python benchmarks/index.py", file=sys.stderr)
            return 1
        print(f"{README.name} index is current")
        return 0
    if updated != text:
        README.write_text(updated, encoding="utf-8")
    print(f"{README.name} index is current ({len(table_rows)} reports)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

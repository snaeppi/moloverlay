"""Draw the benchmark figures from the JSON reports in ``benchmarks/results``.

Run ``uv run --only-group plot python benchmarks/plot.py`` for light and dark
SVGs. Pass ``--format png`` for raster output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "metal-rocs"

import matplotlib.pyplot as plt
import numpy as np

from reports import Report, rdkit_align_only_rates, read_reports

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
        "series": ("#257de0", "#f47230", "#00b894"),
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "series": ("#338ced", "#e76624", "#00a888"),
    },
}
OURS, THEIRS = 0, 1
MEASURE = "combo"
PARITY_METRICS = (("roc_auc", "ROC-AUC"), ("bedroc_20", "BEDROC(20)"), ("ef_1pct", "EF1%"))


def style(ax, theme: dict, *, grid_axis: str = "both") -> None:
    ax.set_facecolor(theme["surface"])
    ax.tick_params(colors=theme["muted"], labelcolor=theme["text"], length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side in ("left", "bottom"))
        spine.set_color(theme["grid"])
        spine.set_linewidth(0.8)
    if grid_axis != "none":
        ax.grid(True, axis=grid_axis, color=theme["grid"], linewidth=0.8, linestyle="-")
        ax.set_axisbelow(True)


def figure(theme: dict, size: tuple[float, float], ncols: int = 1):
    fig, axes = plt.subplots(1, ncols, figsize=size, facecolor=theme["surface"], squeeze=False)
    return fig, list(axes[0])


def title(ax, theme: dict, text: str, subtitle: str = "") -> None:
    ax.set_title(text, color=theme["text"], fontsize=11, loc="left", pad=26 if subtitle else 8)
    if subtitle:
        ax.annotate(
            subtitle,
            xy=(0, 1),
            xytext=(0, 8),
            xycoords="axes fraction",
            textcoords="offset points",
            color=theme["muted"],
            fontsize=8.5,
        )


def legend(ax, theme: dict, handles, labels, loc: str = "lower right") -> None:
    box = ax.legend(handles, labels, frameon=False, fontsize=8.5, loc=loc, handlelength=1.2)
    for text in box.get_texts():
        text.set_color(theme["text"])


def throughput(theme: dict, source: Report):
    report = source.data
    t = report["throughput"]
    pool_workers = t["rdkit_pool"]["workers"]
    align_rates = rdkit_align_only_rates(t["rdkit_pool"])
    rows = [
        ("RDKit, 1 process (subset)", t["rdkit_1_process"]["overlays_per_s"], THEIRS),
        (f"RDKit, {pool_workers} processes", t["rdkit_pool"]["overlays_per_s"], THEIRS),
        (
            f"RDKit, {pool_workers} processes, align only (est.)",
            {"median": np.median(align_rates), "min": min(align_rates), "max": max(align_rates)},
            THEIRS,
        ),
        ("metal-rocs", t["metal-rocs"]["overlays_per_s"], OURS),
        (
            f"metal-rocs, {t['metal-rocs_tiled']['conformers'] / 1e6:.0f}M tiled (1 query)",
            t["metal-rocs_tiled"]["overlays_per_s"], OURS,
        ),
    ]
    fig, (ax,) = figure(theme, (8.4, 3.6))
    y = np.arange(len(rows))[::-1]
    for pos, (label, rate, slot) in zip(y, rows):
        color = theme["series"][slot]
        ax.barh(pos, rate["median"], height=0.58, color=color, linewidth=0)
        median = rate["median"]
        ax.errorbar(
            median, pos, xerr=[[median - rate["min"]], [rate["max"] - median]],
            fmt="none", ecolor=theme["text"], elinewidth=1, capsize=3,
        )
        ax.annotate(
            f"{rate['median']:,.0f}",
            xy=(rate["max"], pos),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=theme["text"],
            fontsize=9,
        )
    ax.set_yticks(y, [row[0] for row in rows], fontsize=9)
    ax.set_xlabel("overlays per second", color=theme["muted"], fontsize=9)
    ax.set_xlim(0, max(row[1]["max"] for row in rows) * 1.22)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}k" if v else "0")
    style(ax, theme, grid_axis="x")
    chip = report["machine"]["chip"]
    title(
        ax,
        theme,
        f"Overlay throughput on {chip}",
        f"{report['data']['queries']} queries, {report['data']['database_conformers']:,} conformers,"
        f" median and range over {len(t['rdkit_pool']['runs'])} runs",
    )
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=theme["series"][OURS]),
        plt.Rectangle((0, 0), 1, 1, color=theme["series"][THEIRS]),
    ]
    legend(ax, theme, handles, ["metal-rocs", "RDKit"], loc="upper right")
    fig.tight_layout()
    return fig


def dude_parity(theme: dict, source: Report):
    rows = source.data["targets"]
    targets = [row["target"] for row in rows]
    fig, axes = figure(theme, (9.0, 3.8), ncols=len(PARITY_METRICS))
    y = np.arange(len(targets))[::-1]
    worst = 0.0
    for ax, (key, label) in zip(axes, PARITY_METRICS):
        ours = np.array([row["enrichment"][MEASURE]["metal_rocs"][key] for row in rows])
        theirs = np.array([row["enrichment"][MEASURE]["rdkit"][key] for row in rows])
        if key == "roc_auc":
            worst = float(np.abs(ours - theirs).max())
        ax.hlines(y, np.minimum(ours, theirs), np.maximum(ours, theirs), color=theme["grid"], linewidth=2)
        ax.plot(theirs, y, "o", markersize=9, color=theme["series"][THEIRS], markeredgewidth=0)
        ax.plot(ours, y, "o", markersize=5.5, color=theme["series"][OURS], markeredgewidth=0)
        ax.set_yticks(y, targets if ax is axes[0] else [""] * len(targets), fontsize=9)
        ax.set_xlabel(label, color=theme["muted"], fontsize=9)
        upper = max(ours.max(), theirs.max()) * 1.08 if key == "ef_1pct" else 1.05
        ax.set_xlim(0, upper or 1)
        style(ax, theme, grid_axis="x")
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=9, color=theme["series"][THEIRS]),
        plt.Line2D([], [], marker="o", linestyle="", markersize=5.5, color=theme["series"][OURS]),
    ]
    fig.suptitle(
        f"DUD-E enrichment parity on {len(targets)} diverse targets",
        x=0.02, ha="left", fontsize=11, color=theme["text"],
    )
    fig.text(
        0.02, 0.89, f"Best TanimotoCombo per molecule. Largest ROC-AUC difference {worst:.5f}.",
        color=theme["muted"], fontsize=8.5,
    )
    fig.legend(
        handles,
        ["RDKit", "metal-rocs"],
        loc="upper right", ncols=2, frameon=False, fontsize=8.5, labelcolor=theme["text"],
    )
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    return fig


def scaling(theme: dict, report: Report):
    rows = report.data["work"]["by_heavy_atoms"]
    fig, (left, right) = figure(theme, (9.0, 3.8), ncols=2)

    x = np.arange(len(rows))
    labels = [f"{row['heavy_atoms'][0]} to {row['heavy_atoms'][1]}" for row in rows]
    left.bar(x, [row["overlays_per_s"] for row in rows], width=0.6, color=theme["series"][OURS], linewidth=0)
    for pos, row in zip(x, rows):
        left.annotate(
            f"{row['lane_utilization']:.2f}",
            xy=(pos, row["overlays_per_s"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color=theme["muted"],
            fontsize=8.5,
        )
    left.set_xticks(x, labels, fontsize=9)
    left.set_xlabel("heavy atoms per conformer", color=theme["muted"], fontsize=9)
    left.set_ylabel("overlays per second", color=theme["muted"], fontsize=9)
    left.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}k" if v else "0")
    left.set_ylim(0, max(row["overlays_per_s"] for row in rows) * 1.15)
    style(left, theme, grid_axis="y")
    title(left, theme, "Throughput by conformer size", "lane utilization printed above each bar")

    if all("ns_per_evaluation" in row and "pair_steps_per_evaluation" in row for row in rows):
        steps = np.array([row["pair_steps_per_evaluation"] for row in rows])
        ns = np.array([row["ns_per_evaluation"] for row in rows])
        per_step, fixed = np.polyfit(steps, ns, 1)
        line = np.array([0.0, steps.max() * 1.1])
        right.plot(line, fixed + per_step * line, color=theme["muted"], linewidth=1.2)
        right.plot(steps, ns, "o", markersize=9, color=theme["series"][OURS], markeredgewidth=0)
        right.set_xlim(0, line[-1])
        right.set_ylim(0, ns.max() * 1.15)
        right.set_xlabel("pair steps per evaluation", color=theme["muted"], fontsize=9)
        right.set_ylabel("ns per evaluation", color=theme["muted"], fontsize=9)
        style(right, theme, grid_axis="both")
        title(
            right,
            theme,
            "Cost of one objective evaluation",
            f"least squares fit: {fixed:.2f} ns plus {per_step:.3f} ns per pair step",
        )
    else:
        right.set_axis_off()
        right.annotate(
            f"{report.path.stem} has no per-evaluation timings",
            xy=(0.5, 0.5),
            xycoords="axes fraction",
            ha="center",
            color=theme["muted"],
            fontsize=9,
        )
    fig.tight_layout()
    return fig


def residuals(theme: dict, source: Report):
    agreement = [row["conformer_agreement"][MEASURE] for row in source.data["targets"]]
    edges = agreement[0]["abs_delta_edges"]
    if any(row["abs_delta_edges"] != edges for row in agreement):
        raise ValueError(f"{source.path.name} uses different histogram bins across targets")
    counts = np.sum([row["abs_delta_histogram"] for row in agreement], axis=0)
    bins = [f"{lo:g}\nto {hi:g}" for lo, hi in zip(edges, edges[1:])]
    x = np.arange(len(bins))
    fig, (ax,) = figure(theme, (8.4, 3.6))
    ax.bar(x, counts, color=theme["series"][OURS])
    ax.set_yscale("log")
    ax.set_ylim(bottom=0.8)
    ax.set_xticks(x, bins, fontsize=8.5)
    ax.set_xlabel("Absolute TanimotoCombo difference", color=theme["muted"], fontsize=9)
    ax.set_ylabel("Conformer pairs (log scale)", color=theme["muted"], fontsize=9)
    style(ax, theme, grid_axis="y")
    title(ax, theme, "DUD-E per-conformer score differences", f"{counts.sum():,} pairs from {source.path.stem}")
    fig.tight_layout()
    return fig


def progression(theme: dict, reports: list[Report]):
    by_chip: dict[str, dict[str, dict]] = {}
    positions: dict[str, int] = {}
    for entry in reports:
        report = entry.data
        chip = report["machine"]["chip"]
        commit = report["versions"]["metal-rocs"]
        positions.setdefault(commit, len(positions))
        by_chip.setdefault(chip, {})[commit] = report["throughput"]["metal-rocs"]["overlays_per_s"]

    fig, (ax,) = figure(theme, (max(7.6, len(positions) * 0.95), 3.6))
    markers = ("o", "s", "^", "D", "P", "v")
    for slot, (chip, runs) in enumerate(sorted(by_chip.items())):
        commits = sorted(runs, key=positions.__getitem__)
        rates = [runs[commit] for commit in commits]
        medians = np.array([rate["median"] for rate in rates])
        ax.errorbar(
            [positions[commit] for commit in commits], medians,
            yerr=[medians - [rate["min"] for rate in rates], [rate["max"] for rate in rates] - medians],
            color=theme["series"][slot % len(theme["series"])],
            marker=markers[slot % len(markers)], linewidth=1.2, capsize=3, label=chip,
        )
    ax.set_xticks(list(positions.values()), [commit.replace("-dirty", "\n(dirty)") for commit in positions], fontsize=8.5)
    ax.set_ylabel("overlays per second", color=theme["muted"], fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}k" if v else "0")
    ax.set_ylim(bottom=0)
    ax.set_xlim(-0.4, len(positions) - 0.6)
    style(ax, theme, grid_axis="y")
    if len(by_chip) > 1:
        ax.legend(frameon=False, fontsize=8.5, loc="lower right", labelcolor=theme["text"])
    title(
        ax,
        theme,
        f"Throughput by commit on {next(iter(by_chip))}" if len(by_chip) == 1 else "Throughput by commit",
        "Commits in report order. Markers show medians and whiskers show the full range.",
    )
    fig.tight_layout()
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("svg", "png"), default="svg")
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()

    reports = read_reports(RESULTS)
    throughput_runs = [entry for entry in reports if entry.kind == "throughput"]
    enrichment_runs = sorted(
        (entry for entry in reports if entry.kind == "enrichment"),
        key=lambda entry: len(entry.data["targets"]),
    )
    with_histograms = [
        entry for entry in enrichment_runs
        if all(
            "abs_delta_histogram" in row.get("conformer_agreement", {}).get(MEASURE, {})
            for row in entry.data["targets"]
        )
    ]
    if not throughput_runs or not enrichment_runs:
        parser.error("expected at least one throughput report and one enrichment report")
    figures = [
        ("throughput", throughput, throughput_runs[-1]),
        ("dude-parity", dude_parity, enrichment_runs[-1]),
        ("scaling", scaling, throughput_runs[-1]),
        ("progression", progression, throughput_runs),
    ]
    if with_histograms:
        figures.append(("dude-residuals", residuals, with_histograms[-1]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, draw, data in figures:
        for mode, theme in THEMES.items():
            fig = draw(theme, data)
            out = args.output_dir / f"{name}-{mode}.{args.format}"
            if args.format == "svg":
                fig.savefig(out, metadata={"Date": None})
                lines = out.read_text(encoding="utf-8").splitlines()
                out.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")
            else:
                fig.savefig(out, dpi=180)
            plt.close(fig)
            print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

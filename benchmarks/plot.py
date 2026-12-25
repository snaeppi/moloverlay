"""Draw the benchmark figures from the JSON reports in ``benchmarks/results``.

Run ``uv run --only-group plot python benchmarks/plot.py`` for light and dark
SVGs. Pass ``--format png`` for raster output.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "moloverlay"

import matplotlib.pyplot as plt
import numpy as np

from reports import Report, rdkit_align_only_rates, read_reports, track_b_rates, validation_baseline

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
        "series": ("#257de0", "#f47230", "#00b894", "#8e44ad", "#d63031", "#0984e3"),
    },
    "dark": {
        "surface": "#191919",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#333333",
        "series": ("#338ced", "#e76624", "#00a888", "#b370cf", "#ff6b6b", "#54a0ff"),
    },
}
OURS, THEIRS = 0, 1
MEASURE = "combo"
PARITY_METRICS = (("roc_auc", "ROC-AUC"), ("bedroc_20", "BEDROC(20)"), ("ef_1pct", "EF1%"))
METHOD_LABELS = {
    "pubchem_opt1": "PubChem (opt=1.0)",
    "pubchem_opt05": "PubChem (opt=0.5)",
    "pubchem_color_grad": "PubChem + color grad",
    "mills_dean_opt1": "Mills-Dean (opt=1.0)",
    "mills_dean_opt05": "Mills-Dean (opt=0.5)",
    "mills_dean_color_grad": "Mills-Dean + color grad",
    "exclusions": "Receptor exclusions",
    "exclusions_opt05": "Exclusions (opt=0.5)",
    "consensus": "Consensus query",
    "consensus_opt05": "Consensus (opt=0.5)",
    "multiquery_rrf": "Multi-query RRF",
    "esp_rescore": "Combo + ESP rescore",
}
TRACK_B_LABELS = {
    "scores-only": "Default batch (scores only)",
    "joint": "Joint opt_param=0.5",
    "weighted-color": "Mills-Dean (opt_param=0.5)",
    "color-grad": "Color-gradient climb (0.5)",
    "exclusions": "Receptor exclusions (128)",
    "starts-atoms": "Fragment starts (atoms)",
    "starts-features": "Fragment starts (features)",
    "exact": "Exact Gaussian",
    "esp": "GPU ESP rescoring",
    "screen-64k": "screen() chunk=64k",
    "screen-256k": "screen() chunk=256k",
    "screen-1m": "screen() chunk=1M",
}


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
        ("moloverlay", t["moloverlay"]["overlays_per_s"], OURS),
        (
            f"moloverlay, {t['moloverlay_tiled']['conformers'] / 1e6:.0f}M tiled (1 query)",
            t["moloverlay_tiled"]["overlays_per_s"], OURS,
        ),
    ]
    fig, (ax,) = figure(theme, (8.4, 3.6))
    y = np.arange(len(rows))[::-1]
    for pos, (_, rate, slot) in zip(y, rows):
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
    legend(ax, theme, handles, ["moloverlay", "RDKit"], loc="upper right")
    fig.tight_layout()
    return fig


def dude_parity(theme: dict, source: Report):
    rows = source.data["targets"]
    targets = [row["target"] for row in rows]
    fig, axes = figure(theme, (9.0, 3.8), ncols=len(PARITY_METRICS))
    y = np.arange(len(targets))[::-1]
    worst = 0.0
    for ax, (key, label) in zip(axes, PARITY_METRICS):
        ours = np.array([row["enrichment"][MEASURE]["moloverlay"][key] for row in rows])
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
        ["RDKit", "moloverlay"],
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
        commit = report["versions"]["moloverlay"]
        positions.setdefault(commit, len(positions))
        by_chip.setdefault(chip, {})[commit] = report["throughput"]["moloverlay"]["overlays_per_s"]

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


def _fmt_count(value: float) -> str:
    if value >= 999_500:
        return f"{value / 1_000_000:.1f}M".replace(".0M", "M")
    if value >= 1_000:
        if value < 10_000:
            return f"{value / 1_000:.1f}k".replace(".0k", "k")
        return f"{value / 1_000:.0f}k"
    return str(int(round(value)))


def resident_http(theme: dict, source: Report):
    report = source.data
    libs = sorted(report["libraries"], key=lambda row: row["conformers"])
    x = np.arange(len(libs))
    labels = [_fmt_count(row["conformers"]) for row in libs]
    warm_med = np.array([float(np.median(row["warm_requests_ms"])) for row in libs])
    warm_min = np.array([float(min(row["warm_requests_ms"])) for row in libs])
    warm_max = np.array([float(max(row["warm_requests_ms"])) for row in libs])
    first_ms = np.array([float(row["first_request_ms"]) for row in libs])
    archive_mib = np.array([row["archive_bytes"] / (1024 * 1024) for row in libs])
    rss_ready_mib = np.array([row["rss_ready_kib"] / 1024.0 for row in libs])
    rss_after_mib = np.array([row["rss_after_requests_kib"] / 1024.0 for row in libs])

    fig, (left, right) = figure(theme, (9.2, 3.8), ncols=2)
    left.errorbar(
        x, warm_med, yerr=[warm_med - warm_min, warm_max - warm_med],
        color=theme["series"][0], marker="o", linewidth=1.4, capsize=3, label="Warm median [min, max]",
    )
    left.plot(x, first_ms, "s--", color=theme["series"][1], linewidth=1.1, markersize=6, label="First request")
    left.set_xticks(x, labels, fontsize=9)
    left.set_xlabel("conformers in resident library", color=theme["muted"], fontsize=9)
    left.set_ylabel("request latency (ms)", color=theme["muted"], fontsize=9)
    left.set_ylim(bottom=0)
    style(left, theme, grid_axis="y")
    left.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=theme["text"])
    top_k = report.get("request", {}).get("top_k", "?")
    title(left, theme, "Resident HTTP latency", f"top_k={top_k}, loopback POST /screen")

    width = 0.26
    right.bar(x - width, archive_mib, width=width, color=theme["muted"], label="Archive size")
    right.bar(x, rss_ready_mib, width=width, color=theme["series"][0], label="RSS at ready")
    right.bar(x + width, rss_after_mib, width=width, color=theme["series"][2], label="RSS after requests")
    right.set_xticks(x, labels, fontsize=9)
    right.set_xlabel("conformers in resident library", color=theme["muted"], fontsize=9)
    right.set_ylabel("size / RSS (MiB)", color=theme["muted"], fontsize=9)
    right.set_ylim(bottom=0)
    style(right, theme, grid_axis="y")
    right.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=theme["text"])
    chip = report.get("machine", {}).get("chip", "Apple Silicon")
    title(right, theme, f"Mapped memory on {chip}", "archive size vs process RSS")
    fig.tight_layout()
    return fig


def track_b_throughput(theme: dict, source: Report):
    report = source.data
    _, summary = track_b_rates(report)
    order = [c for c in TRACK_B_LABELS if c in summary] + [c for c in summary if c not in TRACK_B_LABELS]
    rows = [(TRACK_B_LABELS.get(case, case), summary[case]) for case in order]
    fig, (ax,) = figure(theme, (8.8, max(3.6, 0.42 * len(rows) + 1.2)))
    y = np.arange(len(rows))[::-1]
    for pos, (label, stats) in zip(y, rows):
        slot = 2 if "screen()" in label else 1 if "ESP" in label else 0
        ax.barh(pos, stats["median_rate"], height=0.58, color=theme["series"][slot], linewidth=0)
        med = stats["median_rate"]
        ax.errorbar(
            med, pos, xerr=[[med - stats["min_rate"]], [stats["max_rate"] - med]],
            fmt="none", ecolor=theme["text"], elinewidth=1, capsize=3,
        )
        ax.annotate(
            f"{med:,.0f}/s ({stats['median_ms']:.1f} ms)",
            xy=(stats["max_rate"], pos),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=theme["text"],
            fontsize=8.5,
        )
    ax.set_yticks(y, [row[0] for row in rows], fontsize=9)
    ax.set_xlabel("items per second (overlays/s or fits/s)", color=theme["muted"], fontsize=9)
    ax.set_xlim(0, max(row[1]["max_rate"] for row in rows) * 1.34)
    ax.xaxis.set_major_formatter(lambda v, _: _fmt_count(v) if v else "0")
    style(ax, theme, grid_axis="x")
    chip = report.get("machine", {}).get("chip", "Apple Silicon")
    title(
        ax, theme, f"Search modes and screen() throughput on {chip}",
        f"median and range over {report.get('rounds', '?')} rounds on prepared NCI inputs",
    )
    fig.tight_layout()
    return fig


def lit_pcba_enrichment(theme: dict, source: Report):
    report = source.data
    rows = report["targets"]
    targets = [row["target"] for row in rows]
    available = report.get("methods") or list(rows[0]["methods"])
    preferred = [
        "pubchem_opt1", "mills_dean_opt05", "exclusions", "consensus", "esp_rescore",
    ]
    selected = [m for m in preferred if m in available]
    if len(selected) < 2:
        selected = available[:5]

    fig, axes = figure(theme, (9.4, max(4.2, 0.36 * len(targets) + 1.6)), ncols=len(PARITY_METRICS))
    y = np.arange(len(targets))[::-1]
    offsets = np.linspace(-0.22, 0.22, len(selected)) if len(selected) > 1 else [0.0]
    markers = ("o", "s", "^", "D", "P")
    for ax, (key, label) in zip(axes, PARITY_METRICS):
        vmax = 0.0
        for idx, (method, off) in enumerate(zip(selected, offsets)):
            present = [(y[t_i], float(row["methods"][method][key])) for t_i, row in enumerate(rows) if method in row["methods"]]
            if not present:
                continue
            ys = np.array([p[0] for p in present], dtype=float)
            vals = np.array([p[1] for p in present], dtype=float)
            vmax = max(vmax, float(vals.max()))
            ax.plot(
                vals, ys + off, markers[idx % len(markers)], markersize=5.5,
                color=theme["series"][idx % len(theme["series"])],
                markeredgewidth=0, label=METHOD_LABELS.get(method, method),
            )
        ax.set_yticks(y, targets if ax is axes[0] else [""] * len(targets), fontsize=8.5)
        ax.set_xlabel(label, color=theme["muted"], fontsize=9)
        ax.set_xlim(0, vmax * 1.12 if key == "ef_1pct" else min(1.05, max(1.0, vmax * 1.08)))
        style(ax, theme, grid_axis="x")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle(
        f"LIT-PCBA enrichment across {len(targets)} targets",
        x=0.02, y=0.97, ha="left", fontsize=11, color=theme["text"],
    )
    fig.text(
        0.02, 0.90,
        f"Best conformer per molecule ({report.get('confs_per_mol', 10)} ETKDGv3 conformers/mol, zero subsampling).",
        color=theme["muted"], fontsize=8.5,
    )
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.015, 0.88), ncols=min(5, len(selected)),
        frameon=False, fontsize=8, labelcolor=theme["text"], handletextpad=0.4, columnspacing=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.81))
    return fig


def validation_ablations(theme: dict, sources: list[Report]):
    datasets = []
    baselines = []
    for entry in sources:
        data = entry.data
        rows = data.get("targets") or []
        baseline = validation_baseline(data)
        if not rows or baseline is None:
            continue
        methods = data.get("methods") or list(rows[0].get("methods", ()))
        others = [m for m in methods if m != baseline]
        if not others:
            continue
        baselines.append(baseline)
        datasets.append((data.get("dataset", entry.path.stem), baseline, others, rows))

    all_methods = []
    for _, _, others, _ in datasets:
        for m in others:
            if m not in all_methods:
                all_methods.append(m)

    fig, (left, right) = figure(theme, (9.4, max(3.8, 0.45 * len(all_methods) + 1.5)), ncols=2)
    y = np.arange(len(all_methods))[::-1]
    width = 0.62 / max(1, len(datasets))

    for d_idx, (ds_name, baseline, others, rows) in enumerate(datasets):
        shift = (d_idx - (len(datasets) - 1) / 2.0) * width
        color = theme["series"][d_idx % len(theme["series"])]
        labeled = False
        for m_idx, method in enumerate(all_methods):
            if method not in others:
                continue
            d_auc = np.array([
                row["methods"][method]["roc_auc"] - row["methods"][baseline]["roc_auc"]
                for row in rows if method in row["methods"] and baseline in row["methods"]
            ])
            d_ef1 = np.array([
                row["methods"][method]["ef_1pct"] - row["methods"][baseline]["ef_1pct"]
                for row in rows if method in row["methods"] and baseline in row["methods"]
            ])
            if d_auc.size == 0:
                continue
            pos = y[m_idx] + shift
            mean_auc = float(d_auc.mean())
            mean_ef1 = float(d_ef1.mean())
            bar_label = ds_name if not labeled else None
            labeled = True
            left.barh(pos, mean_auc, height=width * 0.9, color=color, linewidth=0, label=bar_label)
            right.barh(pos, mean_ef1, height=width * 0.9, color=color, linewidth=0, label=bar_label)
            left.annotate(
                f"{mean_auc:+.3f}", xy=(mean_auc, pos),
                xytext=(4 if mean_auc >= 0 else -4, 0), textcoords="offset points",
                ha="left" if mean_auc >= 0 else "right", va="center",
                color=theme["text"], fontsize=8,
            )
            right.annotate(
                f"{mean_ef1:+.2f}", xy=(mean_ef1, pos),
                xytext=(4 if mean_ef1 >= 0 else -4, 0), textcoords="offset points",
                ha="left" if mean_ef1 >= 0 else "right", va="center",
                color=theme["text"], fontsize=8,
            )

    method_labels = [METHOD_LABELS.get(m, m) for m in all_methods]
    unique_baselines = list(dict.fromkeys(baselines))
    base_label = METHOD_LABELS.get(unique_baselines[0], unique_baselines[0]) if len(unique_baselines) == 1 else "baseline"
    for ax, xlabel, heading in (
        (left, f"mean delta ROC-AUC vs {base_label}", "ROC-AUC change across ablations"),
        (right, f"mean delta EF1% vs {base_label}", "EF1% change across ablations"),
    ):
        ax.axvline(0.0, color=theme["text"], linewidth=0.8, alpha=0.6)
        ax.set_yticks(y, method_labels if ax is left else [""] * len(all_methods), fontsize=8.5)
        ax.set_xlabel(xlabel, color=theme["muted"], fontsize=9)
        lo, hi = ax.get_xlim()
        pad = max(0.01, (hi - lo) * 0.22)
        ax.set_xlim(lo - pad, hi + pad)
        style(ax, theme, grid_axis="x")
        title(ax, theme, heading, f"positive values improve over {base_label}")
    if len(datasets) > 1:
        handles, labels = right.get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.99),
            ncols=len(datasets), frameon=False, fontsize=8.5, labelcolor=theme["text"],
        )
        fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.8)
    else:
        fig.tight_layout(w_pad=1.8)
    return fig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("svg", "png"), default="svg")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output-dir", type=Path, default=FIGURES)
    args = parser.parse_args()

    reports = read_reports(args.results_dir)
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
    resident_http_runs = [entry for entry in reports if entry.kind == "resident-http"]
    track_b_runs = [entry for entry in reports if entry.kind == "track-b"]
    validation_runs = [entry for entry in reports if entry.kind == "validation"]
    lit_pcba_runs = [
        entry for entry in validation_runs
        if entry.data.get("study") == "lit-pcba" or entry.data.get("dataset") == "LIT-PCBA"
    ]

    figures: list[tuple[str, object, object]] = []
    if throughput_runs:
        figures.extend([
            ("throughput", throughput, throughput_runs[-1]),
            ("scaling", scaling, throughput_runs[-1]),
            ("progression", progression, throughput_runs),
        ])
    if enrichment_runs:
        figures.append(("dude-parity", dude_parity, enrichment_runs[-1]))
    if with_histograms:
        figures.append(("dude-residuals", residuals, with_histograms[-1]))
    if resident_http_runs:
        figures.append(("resident-http", resident_http, resident_http_runs[-1]))
    if track_b_runs and track_b_rates(track_b_runs[-1].data)[1]:
        figures.append(("track-b", track_b_throughput, track_b_runs[-1]))
    if lit_pcba_runs:
        figures.append(("lit-pcba", lit_pcba_enrichment, lit_pcba_runs[-1]))
    if validation_runs:
        by_study: dict[str, Report] = {}
        for entry in validation_runs:
            key = str(entry.data.get("study") or entry.data.get("dataset") or entry.path.stem)
            by_study[key] = entry
        selected_validations = list(by_study.values())
        if any(
            entry.data.get("targets")
            and len(entry.data.get("methods") or list(entry.data["targets"][0].get("methods", ()))) > 1
            for entry in selected_validations
        ):
            figures.append(("ablations", validation_ablations, selected_validations))

    if not figures:
        parser.error(f"no plottable reports found in {args.results_dir}")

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

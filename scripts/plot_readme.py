"""Render the two README figures from the archived GPU 2 experiments."""

import json
from io import StringIO
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "gpu2"
OUTPUT = ROOT / "reports" / "reviewer-audit"
BLUE, ORANGE = "#176680", "#aa4b19"
INK, GRID = "#243946", "#dce3e6"


def read(run, name):
    return json.loads((RUN / run / name).read_text(encoding="utf-8"))


def accuracy_plot():
    arms = [
        ("公开原标 · 仅短信训练", "public-9b"),
        ("公开原标 · 加入留言", "public-9b-adapted"),
        ("严格共识 · 初训", "governed-9b-adapted"),
        ("严格共识 · 错例回训", "governed-9b-adapted-retrained"),
    ]
    fig, ax = plt.subplots(figsize=(9.8, 3.9))
    rows = [3.1, 2.2, 1.0, 0.1]
    for split, cohort, color, marker, offset in [
        ("test", "留出短信", BLUE, "o", 0.17),
        ("video_holdout", "留出留言", ORANGE, "D", -0.17),
    ]:
        reports = [read(f"{name}-{split}", "report.json") for _, name in arms]
        if len({(r["dataset_id"], r["decision"]["records"]) for r in reports}) != 1:
            raise ValueError(f"Expected a common evaluation cohort for {split}")
        values = [100 * r["decision"]["joint_accuracy"] for r in reports]
        positions = [y + offset for y in rows]
        ax.scatter(values, positions, marker=marker, color=color, s=45,
                   label=f"{cohort}（{reports[0]['decision']['records']:,} 条）", zorder=3)
        for value, y in zip(values, positions):
            ax.annotate(f"{value:.2f}%", (value, y), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=10, color=color)
    ax.set_yticks(rows, [label for label, _ in arms])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_ylim(-0.45, 3.65)
    ax.set_xlim(65, 104.7)
    ax.set_xticks([65, 70, 75, 80, 85, 90, 95, 100])
    ax.set_xlabel("两题全对率（%）")
    ax.grid(axis="x")
    ax.axhline(1.6, color=GRID, linewidth=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2)
    fig.subplots_adjust(left=0.21, right=0.98, bottom=0.18, top=0.85)
    return fig


def budget_plot():
    selection = read("round-selection", "selection.json")
    name = selection["selected"]
    reports = [read(name + suffix + "-funnel", "funnel.json") for suffix in ("", "-int4")]
    reference, candidate = reports
    if (reference["artifact_id"] != selection["candidates"][name]["artifact_id"]
            or reference["dataset_id"] != selection["dataset_id"]):
        raise ValueError("Budget measurements must come from the validation-selected checkpoint")
    for field in ("artifact_id", "dataset_id", "split", "device", "window", "batch_size"):
        if reference[field] != candidate[field]:
            raise ValueError(f"Unmatched routing reports: {field}")
    fig, (quality, timing) = plt.subplots(1, 2, figsize=(10, 3.8))
    budgets = sorted(row["budget"] for row in reference["budgets"])
    positions = list(range(len(budgets)))
    for report, color, marker, style in zip(reports, (BLUE, ORANGE), ("o", "D"), ("-", "--")):
        rows = sorted(report["budgets"], key=lambda row: row["budget"])
        if [row["budget"] for row in rows] != budgets:
            raise ValueError("Budget grids differ")
        accuracy = [100 * row["decision"]["joint_accuracy"] for row in rows]
        times = [[run["seconds"] for run in row["runs"]] for row in rows]
        centers = [median(reps) for reps in times]
        limits = [[center - min(reps) for center, reps in zip(centers, times)],
                  [max(reps) - center for center, reps in zip(centers, times)]]
        # A hollow diamond leaves both series visible when results coincide.
        kw = dict(color=color, marker=marker, linestyle=style, linewidth=1.7,
                  markersize=5 if marker == "o" else 7, markeredgewidth=1.5,
                  markerfacecolor=color if marker == "o" else "none", label=report["precision"].upper())
        quality.plot(positions, accuracy, **kw)
        timing.errorbar(positions, centers, yerr=limits, capsize=3, elinewidth=1, **kw)
    for axis in (quality, timing):
        axis.set_xticks(positions, [format(b, ".0%") for b in budgets])
        axis.set_xlim(-0.32, len(budgets) - 0.6)
        axis.tick_params(axis="x", labelsize=10)
        axis.grid(axis="y")
        axis.set_xlabel("9B 调用预算")
    quality.set_ylabel("两题全对率")
    quality.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    quality.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
    timing.set(ylabel="整批耗时（秒，对数刻度）", yscale="log", ylim=(0.016, 280))
    timing.set_yticks([0.02, 0.1, 1, 10, 100], ["0.02", "0.1", "1", "10", "100"])
    timing.yaxis.set_minor_locator(NullLocator())
    fig.legend(*quality.get_legend_handles_labels(), loc="upper center", ncols=2)
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.2, top=0.83, wspace=0.32)
    return fig


if __name__ == "__main__":
    installed = set(font_manager.get_font_names())
    font = next((family for family in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback")
                 if family in installed), None)
    if font is None:
        raise SystemExit("Install Noto Sans CJK or Droid Sans Fallback to render the Chinese labels.")
    with plt.rc_context({
        "font.family": [font, "DejaVu Sans"], "font.size": 11, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#89979f",
        "axes.axisbelow": True, "axes.labelpad": 7, "grid.color": GRID, "grid.linewidth": 0.7,
        "legend.frameon": False, "svg.fonttype": "path", "svg.hashsalt": "qwen-readme",
    }):
        for filename, draw in (("joint-accuracy.svg", accuracy_plot), ("routing-budget.svg", budget_plot)):
            fig = draw()
            svg = StringIO()
            fig.savefig(svg, format="svg", metadata={"Date": None}, facecolor="white")
            lines = (line.rstrip() for line in svg.getvalue().splitlines())
            (OUTPUT / filename).write_text("\n".join(lines) + "\n", encoding="utf-8")
            plt.close(fig)

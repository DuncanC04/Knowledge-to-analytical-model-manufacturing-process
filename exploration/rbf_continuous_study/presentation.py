"""Create a small, research-focused set of figures from the saved audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config_loader import load_config, resolve_path

METHODS = ("random", "maximin", "gp_uncertainty", "disagreement")
METHOD_LABELS = {
    "random": "Random",
    "maximin": "Maximin",
    "gp_uncertainty": "GPR uncertainty",
    "disagreement": "Model disagreement",
}
COLORS = {
    "random": "#65717E",
    "maximin": "#E69F00",
    "gp_uncertainty": "#56B4E9",
    "disagreement": "#CC79A7",
}
FOCUS_CASE = ("MRR", "PulseEnergy (microJ)", "lower_edge")
TABLE_CASES = (
    ("MRR", "PulseEnergy (microJ)", "lower_edge", "MRR · energy low (edge)"),
    ("MRR", "PulseEnergy (microJ)", "middle_gap", "MRR · energy gap"),
    ("W", "ScanningSpeed (mm/s)", "upper_edge", "Width · scan high (edge)"),
    ("W", "PulseEnergy (microJ)", "lower_edge", "Width · energy low (control)"),
)
TARGET_RELATIVE_RMSE = 0.8
TABLE_INITIAL_SIZE = 10


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.titlesize": 15,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "figure.titlesize": 22,
            "legend.fontsize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
            "grid.linewidth": 0.8,
        }
    )


def _new_figure(title: str, subtitle: str, *, size: tuple[float, float] = (13, 7.5)):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.suptitle(title, x=0.5, y=0.975, fontweight="bold")
    fig.text(0.5, 0.92, subtitle, ha="center", va="top", fontsize=13, color="#4B5563")
    return fig


def _save(fig: plt.Figure, output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _normalized_curves(curves: pd.DataFrame, initial_size: int) -> pd.DataFrame:
    subset = curves[curves["initial_size"] == initial_size].copy()
    baseline = subset.loc[
        subset["method"] == "baseline", ["split_id", "rmse"]
    ].rename(columns={"rmse": "baseline_rmse"})
    subset = subset[subset["method"].isin(METHODS)].merge(
        baseline, on="split_id", validate="many_to_one"
    )
    subset["relative_rmse"] = subset["rmse"] / subset["baseline_rmse"].clip(lower=1e-12)
    return subset


def _plot_starting_data(curves: pd.DataFrame, output_dir: Path) -> None:
    symbol, axis, region = FOCUS_CASE
    baseline = curves[
        (curves["method"] == "baseline")
        & (curves["output_symbol"] == symbol)
        & (curves["axis_column"] == axis)
        & (curves["region"] == region)
    ]
    summary = baseline.groupby("initial_size")["rmse"]
    sizes = summary.median().index.to_numpy(dtype=int)
    median = summary.median().to_numpy()
    lower = summary.quantile(0.25).to_numpy()
    upper = summary.quantile(0.75).to_numpy()

    fig = _new_figure(
        "Starting data volume sets the error we need to reduce",
        "One example: MRR prediction in the low pulse-energy edge region; 30 matched trials per starting size.",
        size=(12, 7),
    )
    ax = fig.add_axes((0.12, 0.16, 0.83, 0.68))
    ax.errorbar(
        sizes,
        median,
        yerr=np.asarray([median - lower, upper - median]),
        color="#0072B2",
        marker="o",
        markersize=9,
        linewidth=2.7,
        capsize=5,
    )
    ax.set_xticks(sizes)
    ax.set_xlabel("Initial observations")
    ax.set_ylabel("Baseline test RMSE (MRR response units)")
    ax.set_title("Before adding any new observations", loc="left", weight="bold")
    ax.grid(axis="y")
    fig.text(
        0.5,
        0.07,
        "Points are medians; whiskers show the interquartile range. Lower starting error means less improvement is needed.",
        ha="center",
        fontsize=11,
        color="#5B6573",
    )
    _save(fig, output_dir, "01_starting_data_volume.png")


def _plot_learning_curve(curves: pd.DataFrame, output_dir: Path) -> None:
    symbol, axis, region = FOCUS_CASE
    initial_size = 5
    relative = _normalized_curves(curves, initial_size)
    relative = relative[
        (relative["output_symbol"] == symbol)
        & (relative["axis_column"] == axis)
        & (relative["region"] == region)
    ]

    fig = _new_figure(
        "In this low-data example, disagreement helps early—but not at every step",
        "MRR in the low pulse-energy edge region, starting with 5 observations; each strategy refits after every new label.",
    )
    ax = fig.add_axes((0.10, 0.22, 0.84, 0.62))
    for method in METHODS:
        rows = relative[relative["method"] == method].groupby("acquisitions")["relative_rmse"]
        median = rows.median()
        lower = rows.quantile(0.25)
        upper = rows.quantile(0.75)
        ax.plot(
            median.index,
            median.to_numpy(),
            marker="o",
            markersize=6,
            linewidth=2.6,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        ax.fill_between(
            median.index.to_numpy(dtype=float),
            lower.reindex(median.index).to_numpy(),
            upper.reindex(median.index).to_numpy(),
            color=COLORS[method],
            alpha=0.12,
        )
    ax.axhline(1, color="#343A40", linestyle="--", linewidth=1.3, label="Starting error")
    ax.set_xticks(sorted(relative["acquisitions"].unique()))
    ax.set_xlabel("New observations")
    ax.set_ylabel("Test RMSE / that trial's starting RMSE")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, facecolor="white")
    fig.text(
        0.5,
        0.08,
        "Lines show median error; shading shows the interquartile range across 30 trials. Lower is better.",
        ha="center",
        fontsize=11,
        color="#5B6573",
    )
    _save(fig, output_dir, "02_error_vs_new_observations.png")


def _time_to_target(curves: pd.DataFrame) -> pd.DataFrame:
    relative = _normalized_curves(curves, TABLE_INITIAL_SIZE)
    relative = relative[relative["acquisitions"] > 0].copy()
    relative["hit"] = relative["relative_rmse"] <= TARGET_RELATIVE_RMSE
    first_hit = (
        relative[relative["hit"]]
        .groupby(
            ["output_symbol", "axis_column", "region", "split_id", "method"],
            as_index=False,
        )["acquisitions"]
        .min()
        .rename(columns={"acquisitions": "new_observations"})
    )
    all_trials = relative[
        ["output_symbol", "axis_column", "region", "split_id", "method"]
    ].drop_duplicates()
    return all_trials.merge(
        first_hit,
        on=["output_symbol", "axis_column", "region", "split_id", "method"],
        how="left",
        validate="one_to_one",
    )


def _plot_observation_count_table(curves: pd.DataFrame, output_dir: Path) -> None:
    timings = _time_to_target(curves)
    table_rows = []
    table_colors = []
    for symbol, axis, region, label in TABLE_CASES:
        case = timings[
            (timings["output_symbol"] == symbol)
            & (timings["axis_column"] == axis)
            & (timings["region"] == region)
        ]
        cells = [label]
        cell_colors = ["#E8EEF5"]
        for method in METHODS:
            values = case.loc[case["method"] == method, "new_observations"]
            success_rate = values.notna().mean()
            if success_rate >= 0.5:
                median_steps = float(values.median())
                cells.append(f"{median_steps:g} ({success_rate:.0%})")
                cell_colors.append("#DDEFEA" if median_steps <= 2 else "#FFF0D6")
            else:
                cells.append(f">{curves['acquisitions'].max():.0f} ({success_rate:.0%})")
                cell_colors.append("#F5E3F0")
        table_rows.append(cells)
        table_colors.append(cell_colors)

    fig = _new_figure(
        "How many new observations does it take to improve?",
        "Starting from 10 observations, count labels needed to lower test RMSE by at least 20%; selected cases span two outputs and several regions.",
        size=(15, 7),
    )
    ax = fig.add_axes((0.035, 0.20, 0.93, 0.64))
    ax.axis("off")
    table = ax.table(
        cellText=table_rows,
        colLabels=[
            "Output / input setting",
            "Random",
            "Maximin",
            "GPR uncertainty",
            "Model disagreement",
        ],
        cellLoc="center",
        colLoc="center",
        colWidths=(0.36, 0.13, 0.13, 0.18, 0.20),
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 1.8)
    for column in range(5):
        cell = table[0, column]
        cell.set_facecolor("#243447")
        cell.set_text_props(color="white", weight="bold")
    for row_index, colors in enumerate(table_colors, start=1):
        for column_index, color in enumerate(colors):
            cell = table[row_index, column_index]
            cell.set_facecolor(color)
            cell.set_edgecolor("#FFFFFF")
            if column_index == 0:
                cell.set_text_props(ha="left", weight="bold")
    fig.text(
        0.5,
        0.09,
        "Cell: median new observations among trials reaching the target (fraction reaching it within 8 labels). “>8” means fewer than half reached it.",
        ha="center",
        fontsize=11,
        color="#5B6573",
    )
    fig.text(
        0.5,
        0.045,
        "RBF-oracle simulation, not an independent real-data holdout; the RBF was fitted using all measured rows.",
        ha="center",
        fontsize=10,
        color="#6B7280",
    )
    _save(fig, output_dir, "03_new_observations_to_target.png")


def _write_guide(output_dir: Path) -> None:
    guide = """# Focused presentation figures

This set contains three visuals, each with a single main point:

1. **Starting data volume sets the error we need to reduce** — one MRR/energy
   edge case, with six initial-design sizes: 5, 8, 10, 12, 15, and 20.
2. **In this low-data example, disagreement helps early—but not at every
   step** — one sequential learning curve over the full eight-new-observation
   budget, comparing random, maximin, GPR uncertainty, and model disagreement.
3. **How many new observations does it take to improve?** — a compact
   cross-case table counting observations needed for a 20% test-RMSE reduction
   from 10 starting observations. Parentheses show the fraction of trials that
   reached the target within the eight-observation budget.

The audit refits the same five saved equations after every new observation.
Every plotted response and evaluation point comes from the RBF surrogate,
which was fitted to all measured rows; this is not an independent real-data
holdout. Five-observation fits can be underdetermined. The cross-case table
also shows that disagreement is not uniformly the fastest strategy.
"""
    (output_dir / "PRESENTATION_GUIDE.md").write_text(guide, encoding="utf-8")


def create_presentation_figures(curves: pd.DataFrame, output_dir: Path) -> None:
    """Create three focused figures from completed sequential audit curves."""
    _style()
    _plot_starting_data(curves, output_dir)
    _plot_learning_curve(curves, output_dir)
    _plot_observation_count_table(curves, output_dir)
    _write_guide(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    result_dir = (
        Path(args.results_dir).resolve()
        if args.results_dir
        else resolve_path(cfg, cfg["output"]["dir"]) / "rbf_continuous_study"
    )
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else result_dir / "presentation"
    )
    curves_path = result_dir / "disagreement_audit" / "learning_curves.csv"
    if not curves_path.is_file():
        raise FileNotFoundError(f"Focused audit learning curves not found: {curves_path}")
    create_presentation_figures(pd.read_csv(curves_path), output_dir)
    print(f"Created 3 focused presentation PNGs in {output_dir}")


if __name__ == "__main__":
    main()

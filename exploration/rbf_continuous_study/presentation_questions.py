"""Generate presentation plots that answer common questions about the audit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm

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
CASE_KEYS = ["output_symbol", "axis_column", "region"]
RUN_KEYS = [*CASE_KEYS, "initial_size", "split_id"]
REQUIRED_COLUMNS = {
    *RUN_KEYS,
    "method",
    "acquisitions",
    "rmse",
}
CASE_LABELS = {
    ("MRR", "PulseEnergy (microJ)", "lower_edge"): "MRR - pulse energy - lower edge",
    ("MRR", "PulseEnergy (microJ)", "middle_gap"): "MRR - pulse energy - interpolation",
    ("MRR", "PulseEnergy (microJ)", "upper_edge"): "MRR - pulse energy - upper edge",
    ("W", "PulseEnergy (microJ)", "lower_edge"): "Width - pulse energy - lower edge",
    ("W", "PulseEnergy (microJ)", "middle_gap"): "Width - pulse energy - interpolation",
    ("W", "PulseEnergy (microJ)", "upper_edge"): "Width - pulse energy - upper edge",
    ("W", "ScanningSpeed (mm/s)", "lower_edge"): "Width - scan speed - lower edge",
    ("W", "ScanningSpeed (mm/s)", "middle_gap"): "Width - scan speed - interpolation",
    ("W", "ScanningSpeed (mm/s)", "upper_edge"): "Width - scan speed - upper edge",
}
REGION_LABELS = {
    "lower_edge": "Lower-edge extrapolation",
    "middle_gap": "Middle-gap interpolation",
    "upper_edge": "Upper-edge extrapolation",
}


def _validate_curves(curves: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(curves.columns)
    if missing:
        raise ValueError(f"Learning curves are missing required columns: {sorted(missing)}")
    if curves.empty:
        raise ValueError("Learning curves must not be empty.")
    if not set(METHODS).issubset(set(curves["method"])):
        raise ValueError(f"Learning curves must include all strategies: {METHODS}")


def _merge_initial_baseline(curves: pd.DataFrame) -> pd.DataFrame:
    _validate_curves(curves)
    baselines = curves.loc[
        (curves["method"] == "baseline") & (curves["acquisitions"] == 0),
        [*RUN_KEYS, "rmse"],
    ].rename(columns={"rmse": "baseline_rmse"})
    if baselines.duplicated(RUN_KEYS).any():
        raise ValueError("Expected one baseline RMSE per case, initial design, and trial.")
    if baselines.empty or not np.isfinite(baselines["baseline_rmse"]).all():
        raise ValueError("Every trial must have a finite initial baseline RMSE.")

    sequential = curves.loc[
        curves["method"].isin(METHODS),
        [*RUN_KEYS, "method", "acquisitions", "rmse"],
    ]
    join_keys = [*RUN_KEYS, "method", "acquisitions"]
    if sequential.duplicated(join_keys).any():
        raise ValueError("Expected one RMSE per strategy, observation count, and trial.")
    result = sequential.merge(
        baselines,
        on=RUN_KEYS,
        how="left",
        validate="many_to_one",
    )
    if result["baseline_rmse"].isna().any() or (result["baseline_rmse"] <= 0).any():
        raise ValueError("Every strategy trial must have a positive initial baseline RMSE.")
    return result


def summarize_early_advantage(
    curves: pd.DataFrame, steps: tuple[int, ...] = (1, 2)
) -> pd.DataFrame:
    """Return paired RMSE advantage over random, normalized by starting RMSE."""
    if not steps or any(step < 1 for step in steps):
        raise ValueError("Observation steps must be nonempty positive integers.")
    paired = _merge_initial_baseline(curves)
    paired = paired.loc[
        paired["acquisitions"].isin(steps) & (paired["method"] != "random")
    ].copy()
    join_keys = [*RUN_KEYS, "acquisitions"]
    random_rmse = _merge_initial_baseline(curves).loc[
        lambda data: (data["method"] == "random")
        & data["acquisitions"].isin(steps),
        [*join_keys, "rmse"],
    ].rename(columns={"rmse": "random_rmse"})
    paired = paired.merge(random_rmse, on=join_keys, how="left", validate="many_to_one")
    if paired["random_rmse"].isna().any():
        raise ValueError("Each active strategy must have a paired random trial.")
    paired["advantage_pct"] = (
        (paired["random_rmse"] - paired["rmse"]) / paired["baseline_rmse"] * 100
    )
    summary = (
        paired.groupby([*CASE_KEYS, "acquisitions", "method"], as_index=False)
        .agg(
            median_advantage_pct=("advantage_pct", "median"),
            comparisons=("advantage_pct", "count"),
        )
    )
    return summary


def summarize_target_reach(
    curves: pd.DataFrame, target_fraction: float = 0.80
) -> pd.DataFrame:
    """Summarize time to target and reach rate without treating misses as hits."""
    if not 0 < target_fraction < 1:
        raise ValueError("target_fraction must be between zero and one.")
    paired = _merge_initial_baseline(curves)
    acquired = paired.loc[paired["acquisitions"] > 0].copy()
    acquired["reached_target"] = (
        acquired["rmse"] <= target_fraction * acquired["baseline_rmse"]
    )
    trial_keys = [*RUN_KEYS, "method"]
    trials = acquired[trial_keys].drop_duplicates()
    first_hit = (
        acquired.loc[acquired["reached_target"]]
        .groupby(trial_keys, as_index=False)["acquisitions"]
        .min()
        .rename(columns={"acquisitions": "observations_to_target"})
    )
    trials = trials.merge(first_hit, on=trial_keys, how="left", validate="one_to_one")
    summary = (
        trials.groupby(["initial_size", "method"], as_index=False)
        .agg(
            median_observations=("observations_to_target", "median"),
            reach_rate=("observations_to_target", lambda values: values.notna().mean()),
            trials=("observations_to_target", "size"),
            successful_trials=("observations_to_target", "count"),
        )
    )
    return summary


def _sparse_disagreement_comparison(
    candidate_ranks: pd.DataFrame, curves: pd.DataFrame
) -> pd.DataFrame:
    required = {
        *RUN_KEYS,
        "method",
        "acquisitions",
        "candidate_index",
        "absolute_error",
        "disagreement",
        "nearest_observed_distance",
        "selected",
    }
    missing = required - set(candidate_ranks.columns)
    if missing:
        raise ValueError(f"Candidate ranks are missing required columns: {sorted(missing)}")
    candidates = candidate_ranks.loc[
        (candidate_ranks["method"] == "disagreement")
        & (candidate_ranks["acquisitions"] == 0)
    ].copy()
    pool_keys = [*RUN_KEYS]
    sizes = candidates.groupby(pool_keys).size()
    if sizes.empty or sizes.nunique() != 1:
        raise ValueError("Each initial candidate pool must have the same nonzero size.")
    selected_count = candidates.groupby(pool_keys)["selected"].sum()
    if not selected_count.eq(1).all():
        raise ValueError("Each initial candidate pool must identify exactly one disagreement query.")
    candidates["distance_percentile"] = candidates.groupby(pool_keys)[
        "nearest_observed_distance"
    ].rank(method="average", pct=True)
    candidates["error_percentile"] = candidates.groupby(pool_keys)[
        "absolute_error"
    ].rank(method="average", pct=True)
    selected = candidates.loc[
        candidates["selected"],
        [
            *pool_keys,
            "candidate_index",
            "disagreement",
            "distance_percentile",
            "error_percentile",
        ],
    ]

    curve_columns = {*RUN_KEYS, "method", "acquisitions", "rmse"}
    missing_curve_columns = curve_columns - set(curves.columns)
    if missing_curve_columns:
        raise ValueError(
            f"Learning curves are missing required columns: {sorted(missing_curve_columns)}"
        )
    if not {"baseline", *METHODS}.issubset(set(curves["method"])):
        raise ValueError("Learning curves must include baseline and all four strategies.")
    baseline = curves.loc[
        (curves["method"] == "baseline") & (curves["acquisitions"] == 0),
        [*pool_keys, "rmse"],
    ].rename(columns={"rmse": "baseline_rmse"})
    if baseline.duplicated(pool_keys).any() or baseline.empty:
        raise ValueError("Expected one baseline RMSE per candidate-rank trial.")
    if (baseline["baseline_rmse"] <= 0).any():
        raise ValueError("Initial baseline RMSE must be positive.")
    first_step_rows = curves.loc[
        curves["method"].isin(METHODS)
        & (curves["acquisitions"] == 1),
        [*pool_keys, "method", "rmse"],
    ]
    if first_step_rows.duplicated([*pool_keys, "method"]).any():
        raise ValueError("Expected one first-step RMSE per strategy and trial.")
    first_step = first_step_rows
    first_step = first_step.pivot(
        index=pool_keys, columns="method", values="rmse"
    ).reset_index()
    first_step = first_step.merge(
        baseline, on=pool_keys, how="left", validate="one_to_one"
    )
    if first_step[[*METHODS, "baseline_rmse"]].isna().any().any():
        raise ValueError("First-step paired curves for all strategies must be complete.")
    comparisons = []
    for method in METHODS:
        if method == "disagreement":
            continue
        comparison_rows = first_step[[*pool_keys, "baseline_rmse"]].copy()
        comparison_rows["comparator_method"] = method
        comparison_rows["advantage_pct"] = (
            (first_step[method] - first_step["disagreement"])
            / first_step["baseline_rmse"]
            * 100
        )
        comparisons.append(comparison_rows)
    comparison_rows = pd.concat(comparisons, ignore_index=True)
    result = selected.merge(
        comparison_rows,
        on=pool_keys,
        how="inner",
        validate="one_to_many",
    )
    if len(result) != len(selected) * (len(METHODS) - 1):
        raise ValueError("Every candidate-rank trial must have paired first-step learning curves.")
    result["distance_group"] = np.where(
        result["distance_percentile"] >= 0.75,
        "Sparsest quartile",
        "Closer 75%",
    )
    return result


def _read_initial_candidate_ranks(path: Path) -> pd.DataFrame:
    columns = [
        *RUN_KEYS,
        "method",
        "acquisitions",
        "candidate_index",
        "absolute_error",
        "disagreement",
        "nearest_observed_distance",
        "selected",
    ]
    chunks = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=100_000):
        initial = chunk.loc[
            (chunk["method"] == "disagreement") & (chunk["acquisitions"] == 0)
        ]
        if not initial.empty:
            chunks.append(initial)
    if not chunks:
        raise ValueError(f"No initial disagreement candidate ranks found in {path}")
    return pd.concat(chunks, ignore_index=True)


def generate_sparse_disagreement_figure(
    curves: pd.DataFrame, candidate_rank_path: Path, output_path: Path
) -> Path:
    """Plot where disagreement queries land and their paired first-query value."""
    candidate_ranks = _read_initial_candidate_ranks(candidate_rank_path)
    comparison = _sparse_disagreement_comparison(candidate_ranks, curves)
    initial_sizes = sorted(comparison["initial_size"].unique())
    summaries = (
        comparison.loc[comparison["initial_size"] == 5]
        .groupby(["distance_group", "comparator_method"], as_index=False)
        .agg(
            median_advantage=("advantage_pct", "median"),
            lower=("advantage_pct", lambda values: values.quantile(0.25)),
            upper=("advantage_pct", lambda values: values.quantile(0.75)),
            trials=("advantage_pct", "size"),
            win_rate=("advantage_pct", lambda values: (values > 0).mean()),
        )
    )
    counts = comparison.loc[comparison["initial_size"] == 5].drop_duplicates(
        RUN_KEYS
    )["distance_group"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7))
    distance_positions = np.arange(1, len(initial_sizes) + 1, dtype=float) - 0.17
    error_positions = np.arange(1, len(initial_sizes) + 1, dtype=float) + 0.17
    distance_data = [
        comparison.loc[
            comparison["initial_size"] == size, "distance_percentile"
        ].to_numpy(dtype=float)
        * 100
        for size in initial_sizes
    ]
    axes[0].boxplot(
        distance_data,
        positions=distance_positions,
        widths=0.3,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#D8DEE8", "edgecolor": "#7A8493"},
        medianprops={"color": "#CC79A7", "linewidth": 2},
        whiskerprops={"color": "#7A8493"},
        capprops={"color": "#7A8493"},
    )
    error_data = [
        comparison.loc[
            comparison["initial_size"] == size, "error_percentile"
        ].to_numpy(dtype=float)
        * 100
        for size in initial_sizes
    ]
    axes[0].boxplot(
        error_data,
        positions=error_positions,
        widths=0.3,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#F1D9E7", "edgecolor": "#B45D8D"},
        medianprops={"color": "#CC79A7", "linewidth": 2},
        whiskerprops={"color": "#B45D8D"},
        capprops={"color": "#B45D8D"},
    )
    axes[0].set_xticks(range(1, len(initial_sizes) + 1), [str(size) for size in initial_sizes])
    axes[0].axhline(75, color="#6B7280", linestyle="--", linewidth=1.2)
    axes[0].set_ylim(0, 102)
    axes[0].set_ylabel("Percentile within the 600-candidate pool")
    axes[0].set_xlabel("Starting observations")
    axes[0].set_title("Are chosen points sparse and high-error?")
    axes[0].legend(
        handles=[
            Patch(facecolor="#D8DEE8", edgecolor="#7A8493", label="Distance from observed data"),
            Patch(facecolor="#F1D9E7", edgecolor="#B45D8D", label="Absolute error vs RBF"),
        ],
        frameon=False,
        fontsize=8,
        loc="lower left",
    )
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].set_axisbelow(True)

    methods = ("random", "maximin", "gp_uncertainty")
    offsets = {"Sparsest quartile": -0.12, "Closer 75%": 0.12}
    colors = {"Sparsest quartile": "#CC79A7", "Closer 75%": "#65717E"}
    for distance_group, offset in offsets.items():
        group = summaries.loc[summaries["distance_group"] == distance_group].set_index(
            "comparator_method"
        ).reindex(methods)
        medians = group["median_advantage"].to_numpy(dtype=float)
        lower = medians - group["lower"].to_numpy(dtype=float)
        upper = group["upper"].to_numpy(dtype=float) - medians
        axes[1].errorbar(
            np.arange(len(methods), dtype=float) + offset,
            medians,
            yerr=np.vstack([lower, upper]),
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=4,
            color=colors[distance_group],
            label=f"{distance_group} (n={int(counts.get(distance_group, 0))})",
        )
        for index, (_, row) in enumerate(group.iterrows()):
            axes[1].annotate(
                f"{row['win_rate']:.0%}",
                (index + offset, row["median_advantage"]),
                xytext=(0, 9 if row["median_advantage"] >= 0 else -14),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color=colors[distance_group],
            )
    axes[1].axhline(0, color="#374151", linewidth=1.1)
    axes[1].set_xticks(
        range(len(methods)),
        [METHOD_LABELS[method] for method in methods],
    )
    axes[1].set_xlabel("Comparison strategy (percent labels show win rate)")
    axes[1].set_ylabel("First-query RMSE advantage vs strategy\n(% of starting RMSE)")
    axes[1].set_title("At five starting observations")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc="best")

    fig.text(
        0.5,
        0.98,
        "When equations disagree in sparse regions, does querying there help?",
        ha="center",
        va="top",
        fontsize=17,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Paired RMSE difference after one query; positive favors disagreement; error bars show the interquartile range",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    fig.text(
        0.5,
        0.015,
        "Exploratory slice: six candidate-rank settings, 30 trials each. Sparse means the selected point is in the top quartile of candidate distance to observed data; this is an RBF-oracle audit.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.24, wspace=0.29)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_early_advantage(curves: pd.DataFrame, output_dir: Path) -> Path:
    summary = summarize_early_advantage(curves)
    cases = list(dict.fromkeys(
        tuple(row) for row in summary[CASE_KEYS].itertuples(index=False, name=None)
    ))
    case_order = [case for case in CASE_LABELS if case in cases]
    method_order = ("maximin", "gp_uncertainty", "disagreement")
    values = []
    for step in (1, 2):
        table = (
            summary.loc[summary["acquisitions"] == step]
            .assign(case=lambda data: list(zip(data["output_symbol"], data["axis_column"], data["region"])))
            .pivot(index="case", columns="method", values="median_advantage_pct")
            .reindex(index=case_order, columns=method_order)
        )
        values.append(table)
    array = np.concatenate([table.to_numpy(dtype=float).ravel() for table in values])
    if not np.isfinite(array).all():
        raise ValueError("The paired early-strategy comparison is incomplete.")
    limit = max(float(np.max(np.abs(array))), 1.0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    image = None
    for ax, table, step in zip(axes, values, (1, 2)):
        image = ax.imshow(
            table.to_numpy(dtype=float),
            cmap="RdBu",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
            aspect="auto",
        )
        ax.set_title(f"After {step} new observation{'s' if step != 1 else ''}", pad=12)
        ax.set_xticks(range(len(method_order)), ["Maximin", "GPR", "Disagreement"], rotation=0)
        ax.set_yticks(range(len(case_order)), [CASE_LABELS[case] for case in case_order])
        ax.tick_params(axis="both", labelsize=10)
        for row in range(len(case_order)):
            for column in range(len(method_order)):
                value = table.iloc[row, column]
                ax.text(
                    column,
                    row,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9,
                )
    assert image is not None
    fig.text(
        0.5,
        0.98,
        "Do the active strategies beat random early?",
        ha="center",
        va="top",
        fontsize=18,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Median paired RMSE advantage vs random (% of initial RMSE); each cell pools 180 paired trials",
        ha="center",
        va="top",
        fontsize=11,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.24, right=0.86, top=0.86, bottom=0.08, wspace=0.12)
    colorbar_axes = fig.add_axes((0.89, 0.18, 0.018, 0.64))
    colorbar = fig.colorbar(image, cax=colorbar_axes)
    colorbar.set_label("RMSE advantage vs random (%)")
    path = output_dir / "early_strategy_advantage.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_target_reach(curves: pd.DataFrame, output_dir: Path) -> Path:
    summary = summarize_target_reach(curves)
    initial_sizes = sorted(summary["initial_size"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for method in METHODS:
        rows = summary.loc[summary["method"] == method].set_index("initial_size").reindex(initial_sizes)
        axes[0].plot(
            initial_sizes,
            rows["median_observations"],
            marker="o",
            linewidth=2.4,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
        axes[1].plot(
            initial_sizes,
            rows["reach_rate"] * 100,
            marker="o",
            linewidth=2.4,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    axes[0].set_ylabel("New observations to target")
    axes[0].set_ylim(0, int(curves["acquisitions"].max()) + 0.5)
    axes[0].set_yticks(range(int(curves["acquisitions"].max()) + 1))
    axes[1].set_ylabel("Trials reaching target (%)")
    axes[1].set_ylim(0, 100)
    axes[1].set_yticks(range(0, 101, 20))
    for ax in axes:
        ax.set_xlabel("Starting observations")
        ax.set_xticks(initial_sizes)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_title("Median among successful trials")
    axes[1].set_title("Reached within 8 new observations")
    fig.text(
        0.5,
        0.98,
        "How quickly and how often is a 20% RMSE reduction reached?",
        ha="center",
        va="top",
        fontsize=17,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Across nine settings and 30 paired trials per setting; the right panel includes runs that never reach the target",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.895), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.13, wspace=0.28)
    path = output_dir / "observations_to_target.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_target_rate(
    curves: pd.DataFrame, output_dir: Path, target_fraction: float = 0.50
) -> Path:
    summary = summarize_target_reach(curves, target_fraction=target_fraction)
    initial_sizes = sorted(summary["initial_size"].unique())
    reduction_pct = (1 - target_fraction) * 100
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for method in METHODS:
        rows = (
            summary.loc[summary["method"] == method]
            .set_index("initial_size")
            .reindex(initial_sizes)
        )
        ax.plot(
            initial_sizes,
            rows["reach_rate"] * 100,
            marker="o",
            linewidth=2.5,
            markersize=6,
            color=COLORS[method],
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Starting observations")
    ax.set_ylabel("Trials reaching target (%)")
    ax.set_xticks(initial_sizes)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="best")
    fig.text(
        0.5,
        0.98,
        f"Which strategies reach at least a {reduction_pct:.0f}% RMSE reduction?",
        ha="center",
        va="top",
        fontsize=17,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.93,
        "Share of trials reaching the target within eight new observations, across nine settings",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    fig.text(
        0.5,
        0.02,
        f"A trial counts once its test RMSE falls to {target_fraction:.0%} or less of its starting RMSE; results use the RBF surrogate.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.1, right=0.98, top=0.83, bottom=0.16)
    path = output_dir / "trials_reaching_50pct_reduction.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_region_learning_curves(curves: pd.DataFrame, output_dir: Path) -> Path:
    paired = _merge_initial_baseline(curves)
    paired["reduction_pct"] = (
        (paired["baseline_rmse"] - paired["rmse"]) / paired["baseline_rmse"] * 100
    )
    summary = (
        paired.groupby(["region", "method", "acquisitions"], as_index=False)
        .agg(
            median=("reduction_pct", "median"),
            lower=("reduction_pct", lambda values: values.quantile(0.25)),
            upper=("reduction_pct", lambda values: values.quantile(0.75)),
        )
    )
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
    for ax, region in zip(axes, ("lower_edge", "middle_gap", "upper_edge")):
        region_rows = summary.loc[summary["region"] == region]
        for method in METHODS:
            rows = region_rows.loc[region_rows["method"] == method].sort_values("acquisitions")
            x = rows["acquisitions"].to_numpy(dtype=float)
            median = rows["median"].to_numpy(dtype=float)
            ax.plot(
                x,
                median,
                marker="o",
                linewidth=2.2,
                markersize=4,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
            ax.fill_between(
                x,
                rows["lower"].to_numpy(dtype=float),
                rows["upper"].to_numpy(dtype=float),
                color=COLORS[method],
                alpha=0.11,
            )
        ax.set_title(REGION_LABELS[region], fontsize=12)
        ax.set_xlabel("New observations")
        ax.set_xticks(range(int(curves["acquisitions"].max()) + 1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("RMSE reduction from starting fit (%)")
    fig.text(
        0.5,
        0.98,
        "Does learning behave differently in interpolation and edge regions?",
        ha="center",
        va="top",
        fontsize=17,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.935,
        "Median and interquartile range across three settings per region, six starting sizes, and 30 trials per setting",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=4, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.14, wspace=0.12)
    path = output_dir / "learning_curves_by_region.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def summarize_final_rmse_reduction(
    curves: pd.DataFrame, region: str | None = None
) -> pd.DataFrame:
    """Return mean RMSE reduction after the final query by starting size and method."""
    paired = _merge_initial_baseline(curves)
    if region is not None:
        paired = paired.loc[paired["region"] == region].copy()
        if paired.empty:
            raise ValueError(f"No learning-curve rows found for region {region!r}.")
    final_acquisition = int(paired["acquisitions"].max())
    final = paired.loc[paired["acquisitions"] == final_acquisition].copy()
    final["rmse_reduction_pct"] = (
        (final["baseline_rmse"] - final["rmse"]) / final["baseline_rmse"] * 100
    )
    summary = (
        final.groupby(["initial_size", "method"], as_index=False)
        .agg(
            mean_rmse_reduction_pct=("rmse_reduction_pct", "mean"),
            trials=("rmse_reduction_pct", "size"),
        )
    )
    expected = pd.MultiIndex.from_product(
        [
            sorted(final["initial_size"].unique()),
            METHODS,
        ],
        names=["initial_size", "method"],
    )
    actual = summary.set_index(["initial_size", "method"]).index
    if not expected.isin(actual).all():
        raise ValueError("Final RMSE reduction is missing a strategy or starting size.")
    return summary


def _save_rmse_reduction_heatmap(
    curves: pd.DataFrame,
    output_path: Path,
    *,
    region: str | None = None,
    color_limits: tuple[float, float] | None = None,
) -> Path:
    summary = summarize_final_rmse_reduction(curves, region=region)
    matrix = summary.pivot(
        index="initial_size",
        columns="method",
        values="mean_rmse_reduction_pct",
    ).reindex(columns=METHODS)
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("RMSE reduction heatmap contains missing or non-finite cells.")
    if color_limits is None:
        bound = max(float(np.max(np.abs(values))), 1.0)
        color_limits = (-bound, bound)
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(
        values,
        cmap="RdBu",
        norm=TwoSlopeNorm(vmin=color_limits[0], vcenter=0, vmax=color_limits[1]),
        aspect="auto",
    )
    initial_sizes = matrix.index.tolist()
    labels = [METHOD_LABELS[method] for method in METHODS]
    ax.set_xticks(range(len(METHODS)), labels)
    ax.set_yticks(range(len(initial_sizes)), [str(size) for size in initial_sizes])
    ax.set_xlabel("Acquisition strategy")
    ax.set_ylabel("Starting observations")
    if region is None:
        title = "Average RMSE reduction after eight new observations"
        case_description = "Nine settings"
    else:
        title = f"Average RMSE reduction - {REGION_LABELS[region].lower()}"
        case_description = "Three settings"
    ax.set_title(title, fontsize=15, color="#4B5563", pad=15)
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            ax.text(
                column,
                row,
                f"{values[row, column]:.1f}%",
                ha="center",
                va="center",
                fontsize=11,
                color="#111827",
            )
    colorbar = fig.colorbar(image, ax=ax, pad=0.03)
    colorbar.set_label("Mean RMSE reduction from starting fit (%)")
    trials_per_cell = int(summary["trials"].iloc[0])
    fig.text(
        0.5,
        0.02,
        f"Mean across {case_description} and 30 trials per setting (n={trials_per_cell} per cell); positive values indicate lower test RMSE. RBF-oracle results.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#6B7280",
    )
    fig.subplots_adjust(left=0.15, right=0.88, top=0.88, bottom=0.15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_rmse_reduction_heatmaps(
    curves: pd.DataFrame, output_dir: Path
) -> list[Path]:
    overall = summarize_final_rmse_reduction(curves)
    region_summaries = {
        region: summarize_final_rmse_reduction(curves, region=region)
        for region in ("lower_edge", "middle_gap", "upper_edge")
    }
    all_values = np.concatenate(
        [
            overall["mean_rmse_reduction_pct"].to_numpy(dtype=float),
            *[
                summary["mean_rmse_reduction_pct"].to_numpy(dtype=float)
                for summary in region_summaries.values()
            ],
        ]
    )
    bound = max(float(np.max(np.abs(all_values))), 1.0)
    limits = (-bound, bound)
    paths = [
        _save_rmse_reduction_heatmap(
            curves,
            output_dir / "mean_rmse_reduction_heatmap.png",
            color_limits=limits,
        )
    ]
    paths.extend(
        _save_rmse_reduction_heatmap(
            curves,
            output_dir / f"mean_rmse_reduction_{region}_heatmap.png",
            region=region,
            color_limits=limits,
        )
        for region in ("lower_edge", "middle_gap", "upper_edge")
    )
    return paths


def generate_question_figures(curves: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save plots answering early-value, budget, region, and sparsity questions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        _save_early_advantage(curves, output_dir),
        _save_target_reach(curves, output_dir),
        _save_target_rate(curves, output_dir),
        _save_region_learning_curves(curves, output_dir),
        *_save_rmse_reduction_heatmaps(curves, output_dir),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--curves",
        type=Path,
        default=Path("output/rbf_continuous_study/presentation_examples/learning_curves_nine_cases.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/rbf_continuous_study/presentation_questions"),
    )
    parser.add_argument(
        "--candidate-ranks",
        type=Path,
        default=Path("output/rbf_continuous_study/disagreement_audit/candidate_error_ranks.csv.gz"),
    )
    args = parser.parse_args()
    curves = pd.read_csv(args.curves)
    paths = generate_question_figures(curves, args.output_dir)
    paths.append(
        generate_sparse_disagreement_figure(
            curves,
            args.candidate_ranks,
            args.output_dir / "disagreement_in_sparse_regions.png",
        )
    )
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()

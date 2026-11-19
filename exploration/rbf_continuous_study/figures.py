"""Presentation-ready figures for the continuous RBF study."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from exploration.active_learning_uncertainty import fit_rbf_truth

from .experiment import HOLDOUT_REGIONS, METHODS, REGION_FRACTIONS, ArchiveTask

COLORS = {
    "random": "#666666",
    "maximin": "#E69F00",
    "gp_uncertainty": "#56B4E9",
    "disagreement": "#CC79A7",
}
REGION_COLORS = {
    "lower_edge": "#D55E00",
    "middle_gap": "#0072B2",
    "upper_edge": "#009E73",
}
REGION_LABELS = {
    "lower_edge": "Lower-edge extrapolation",
    "middle_gap": "Middle-gap interpolation",
    "upper_edge": "Upper-edge extrapolation",
}
METHOD_LABELS = {
    "random": "Random",
    "maximin": "Maximin",
    "gp_uncertainty": "GPR uncertainty",
    "disagreement": "Model disagreement",
}


def _save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_dir / f"{name}.png",
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_holdout_design(input_columns: list[str], output_dir: Path) -> None:
    fig, axes = plt.subplots(
        len(input_columns), 1, figsize=(11, max(4.0, len(input_columns) * 1.15)), sharex=True
    )
    axes = np.atleast_1d(axes)
    bands = [
        ("lower_edge", 0.0, 0.2),
        ("middle_gap", 0.4, 0.6),
        ("upper_edge", 0.8, 1.0),
    ]
    for ax, axis in zip(axes, input_columns):
        ax.axvspan(0, 1, color="#E8EDF2", zorder=0)
        for region, start, end in bands:
            ax.axvspan(start, end, color=REGION_COLORS[region], alpha=0.76, zorder=1)
        ax.set_ylabel(axis, rotation=0, ha="right", labelpad=10)
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.2)
    axes[-1].set_xticks(np.linspace(0, 1, 6), [f"{value:.0%}" for value in np.linspace(0, 1, 6)])
    axes[-1].set_xlabel("Normalized input-axis range")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REGION_COLORS[region], label=label)
        for region, label in (
            ("lower_edge", "Lower edge (0-20%)"),
            ("middle_gap", "Middle gap (40-60%)"),
            ("upper_edge", "Upper edge (80-100%)"),
        )
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.98))
    fig.suptitle("Continuous holdout bands; source, new observations, and test designs", y=1.08)
    fig.text(
        0.5,
        0.01,
        "Each scenario samples source points outside its band; new and locked evaluation observations are independent draws inside it.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    _save_figure(fig, output_dir, "holdout_design")


def plot_rbf_slices(
    frame: pd.DataFrame,
    input_columns: list[str],
    task: ArchiveTask,
    output_dir: Path,
) -> None:
    truth = fit_rbf_truth(frame, input_columns, task.output_column)
    baseline = frame[input_columns].median().to_numpy(dtype=float)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axis_index, (ax, column) in enumerate(zip(axes.ravel(), input_columns)):
        values = np.linspace(frame[column].min(), frame[column].max(), 400)
        grid = np.tile(baseline, (len(values), 1))
        grid[:, axis_index] = values
        response = truth(grid)
        ax.scatter(
            frame[column],
            frame[task.output_column],
            s=17,
            color="#8C8C8C",
            alpha=0.35,
            edgecolors="none",
            label="Original observations",
        )
        ax.plot(values, response, color="#0072B2", linewidth=2.3, label="Continuous RBF")
        for region in HOLDOUT_REGIONS:
            start, end = REGION_FRACTIONS[region]
            low, high = frame[column].min(), frame[column].max()
            ax.axvspan(
                low + start * (high - low),
                low + end * (high - low),
                color=REGION_COLORS[region],
                alpha=0.09,
                linewidth=0,
            )
        ax.set_xlabel(column)
        ax.set_ylabel(task.output_column)
        ax.set_title(f"Vary {column}; hold other inputs at medians")
        ax.grid(alpha=0.22)
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"{task.output_symbol}: continuous RBF slices and measured rows", y=1.03)
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    _save_figure(fig, output_dir, f"rbf_slices_{task.output_symbol}")


def plot_learning_curves(
    results: pd.DataFrame,
    task: ArchiveTask,
    output_dir: Path,
) -> None:
    task_id = f"{task.output_symbol}__{task.axis_column}"
    subset = results[results["task_id"] == task_id]
    fig, axes = plt.subplots(1, len(HOLDOUT_REGIONS), figsize=(16, 4.8), sharey=True)
    for ax, region in zip(axes, HOLDOUT_REGIONS):
        region_rows = subset[subset["region"] == region]
        for method in METHODS:
            group = region_rows[region_rows["method"] == method].groupby(
                "acquisitions"
            )["rmse"]
            summary = group.agg(["mean", "std"]).reset_index()
            if summary.empty:
                continue
            spread = summary["std"].fillna(0.0)
            ax.plot(
                summary["acquisitions"],
                summary["mean"],
                marker="o",
                linewidth=1.8,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
            ax.fill_between(
                summary["acquisitions"],
                summary["mean"] - spread,
                summary["mean"] + spread,
                color=COLORS[method],
                alpha=0.13,
            )
        ax.set_title(REGION_LABELS[region])
        ax.set_xlabel("New observations")
        ax.grid(alpha=0.23)
    axes[0].set_ylabel("RMSE on independent continuous RBF test points")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Learning curves - {task.output_symbol} / {task.axis_column}", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_figure(fig, output_dir, f"learning_curves_{_file_slug(task_id)}")


def _file_slug(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def plot_final_rmse_summary(results: pd.DataFrame, output_dir: Path) -> None:
    final = results[results["acquisitions"] == results["acquisitions"].max()]
    output_symbols = sorted(final["output_symbol"].unique())
    for output_symbol in output_symbols:
        subset = final[final["output_symbol"] == output_symbol]
        categories = [
            f"{axis} - {region.replace('_', ' ')}"
            for axis, region in subset[["axis_column", "region"]].drop_duplicates().itertuples(index=False)
        ]
        positions = np.arange(len(categories), dtype=float)
        category_index = {
            pair: index
            for index, pair in enumerate(
                subset[["axis_column", "region"]].drop_duplicates().itertuples(index=False, name=None)
            )
        }
        fig, ax = plt.subplots(figsize=(11, max(5.0, len(categories) * 0.62)))
        height = 0.16
        for method_index, method in enumerate(METHODS):
            method_rows = subset[subset["method"] == method]
            means, stds = [], []
            for axis, region in category_index:
                values = method_rows[
                    (method_rows["axis_column"] == axis) & (method_rows["region"] == region)
                ]["rmse"]
                means.append(float(values.mean()) if len(values) else np.nan)
                stds.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
            offset = (method_index - (len(METHODS) - 1) / 2) * height
            ax.barh(
                positions + offset,
                means,
                height=height,
                xerr=stds,
                capsize=2,
                color=COLORS[method],
                label=METHOD_LABELS[method],
                alpha=0.9,
            )
        ax.set_yticks(positions, categories)
        ax.invert_yaxis()
        ax.set_xlabel("Final RMSE (mean +/- standard deviation across trials)")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01))
        fig.suptitle(f"Final held-out RBF error by task and strategy - {output_symbol}", y=1.12)
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        _save_figure(fig, output_dir, f"final_rmse_summary_{output_symbol}")


def plot_final_parity(predictions: pd.DataFrame, task: ArchiveTask, output_dir: Path) -> None:
    task_id = f"{task.output_symbol}__{task.axis_column}"
    subset = predictions[predictions["task_id"] == task_id]
    if subset.empty:
        return
    limits = [
        float(min(subset["actual"].min(), subset["predicted"].min())),
        float(max(subset["actual"].max(), subset["predicted"].max())),
    ]
    fig, axes = plt.subplots(1, len(HOLDOUT_REGIONS), figsize=(15, 4.8), sharex=True, sharey=True)
    for ax, region in zip(axes, HOLDOUT_REGIONS):
        region_rows = subset[subset["region"] == region]
        for method in METHODS:
            group = region_rows[region_rows["method"] == method]
            ax.scatter(
                group["actual"],
                group["predicted"],
                s=10,
                alpha=0.28,
                color=COLORS[method],
                label=METHOD_LABELS[method],
                edgecolors="none",
                rasterized=True,
            )
        ax.plot(limits, limits, color="black", linestyle="--", linewidth=1.0)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
        ax.set_title(REGION_LABELS[region])
        ax.set_xlabel("RBF truth")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Final equation-committee prediction")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Final prediction parity - {task.output_symbol} / {task.axis_column}", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_figure(fig, output_dir, f"parity_{_file_slug(task_id)}")


def plot_acquisition_paths(
    frame: pd.DataFrame,
    input_columns: list[str],
    task: ArchiveTask,
    result: dict,
    output_dir: Path,
) -> None:
    task_id = f"{task.output_symbol}__{task.axis_column}"
    acquisitions = pd.DataFrame(result["acquisitions"])
    split_rows = [
        row
        for row in result["splits"]
        if row["task_id"] == task_id and row["trial"] == 0
    ]
    if not split_rows:
        return
    observed_x = frame[input_columns].to_numpy(dtype=float)
    scaler = StandardScaler().fit(observed_x)
    pca = PCA(n_components=2, random_state=0).fit(scaler.transform(observed_x))
    original_2d = pca.transform(scaler.transform(observed_x))
    fig, axes = plt.subplots(1, len(HOLDOUT_REGIONS), figsize=(16, 5))
    for ax, region in zip(axes, HOLDOUT_REGIONS):
        split = next((row for row in split_rows if row["region"] == region), None)
        if split is None:
            continue
        initial = np.asarray(split["initial_inputs"], dtype=float)
        initial_2d = pca.transform(scaler.transform(initial))
        ax.scatter(
            original_2d[:, 0],
            original_2d[:, 1],
            s=8,
            alpha=0.18,
            color="#9AA0A6",
            label="Original design rows",
        )
        ax.scatter(
            initial_2d[:, 0],
            initial_2d[:, 1],
            s=24,
            color="black",
            marker="o",
            label="Shared synthetic initial design",
        )
        for method in METHODS:
            points = acquisitions[
                (acquisitions["task_id"] == task_id)
                & (acquisitions["region"] == region)
                & (acquisitions["trial"] == 0)
                & (acquisitions["method"] == method)
            ].sort_values("acquisition")
            if points.empty:
                continue
            selected = points[input_columns].to_numpy(dtype=float)
            selected_2d = pca.transform(scaler.transform(selected))
            ax.plot(
                selected_2d[:, 0],
                selected_2d[:, 1],
                marker=".",
                markersize=5,
                linewidth=1.1,
                alpha=0.8,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
        ax.set_title(REGION_LABELS[region])
        ax.set_xlabel(f"Input-space PC1 ({pca.explained_variance_ratio_[0]:.0%})")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(f"Input-space PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.suptitle(f"Continuous acquisition paths (PCA view) - {task.output_symbol} / {task.axis_column}", y=1.03)
    fig.tight_layout(rect=(0, 0.12, 1, 0.91))
    _save_figure(fig, output_dir, f"acquisition_paths_{_file_slug(task_id)}")


def plot_disagreement_error(predictions: pd.DataFrame, output_dir: Path) -> None:
    output_symbols = sorted(predictions["output_symbol"].unique())
    fig, axes = plt.subplots(1, len(output_symbols), figsize=(7 * len(output_symbols), 5))
    axes = np.atleast_1d(axes)
    for ax, output_symbol in zip(axes, output_symbols):
        subset = predictions[predictions["output_symbol"] == output_symbol]
        if len(subset) > 12000:
            subset = subset.sample(12000, random_state=0)
        for region in HOLDOUT_REGIONS:
            group = subset[subset["region"] == region]
            ax.scatter(
                group["model_disagreement"],
                np.abs(group["actual"] - group["predicted"]),
                s=8,
                alpha=0.25,
                color=REGION_COLORS[region],
                label=REGION_LABELS[region],
                edgecolors="none",
                rasterized=True,
            )
        ax.set_xlabel("Equation-committee standard deviation")
        ax.set_ylabel("Absolute error against RBF oracle")
        ax.set_title(output_symbol)
        ax.grid(alpha=0.2)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Does model disagreement track error on continuous held-out points?", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_figure(fig, output_dir, "disagreement_vs_error")


def plot_acquisition_diagnostics(acquisitions: pd.DataFrame, output_dir: Path) -> None:
    if acquisitions.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    diagnostics = (
        ("distance", "Selected distance"),
        ("disagreement", "Selected model disagreement"),
        ("gpr_std", "Selected GPR predictive standard deviation"),
    )
    for ax, (metric, ylabel) in zip(axes, diagnostics):
        if metric == "gpr_std":
            selected = acquisitions[acquisitions["method"] == "gp_uncertainty"].copy()
            selected[metric] = selected["score"]
        else:
            selected = acquisitions.copy()
        group_keys = ["task_id", "region"]
        values = selected[metric].astype(float)
        spread = selected.groupby(group_keys)[metric].transform("max") - selected.groupby(
            group_keys
        )[metric].transform("min")
        minimum = selected.groupby(group_keys)[metric].transform("min")
        selected["_normalized"] = np.divide(
            values - minimum,
            spread,
            out=np.zeros(len(selected), dtype=float),
            where=spread.to_numpy() > 0,
        )
        grouped = selected.groupby(
            ["method", "acquisition"], as_index=False
        )["_normalized"].mean()
        for method in METHODS:
            if metric == "gpr_std" and method != "gp_uncertainty":
                continue
            group = grouped[grouped["method"] == method]
            if group["_normalized"].notna().any():
                ax.plot(
                    group["acquisition"],
                    group["_normalized"],
                    marker="o",
                    linewidth=1.5,
                    color=COLORS[method],
                    label=METHOD_LABELS[method],
                )
        ax.set_xlabel("New observations")
        ax.set_ylabel(f"{ylabel}\n(normalized within task/region)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.2)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Acquisition diagnostics averaged across saved-model tasks and trials", y=1.03)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    _save_figure(fig, output_dir, "acquisition_diagnostics")


def create_figures(
    frame: pd.DataFrame,
    input_columns: list[str],
    tasks: list[ArchiveTask],
    result: dict,
    output_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "figure.titlesize": 13,
            "svg.fonttype": "none",
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(result["results"])
    predictions = pd.DataFrame(result["predictions"])
    acquisitions = pd.DataFrame(result["acquisitions"])

    plot_holdout_design(input_columns, output_dir)
    for task in tasks:
        plot_learning_curves(results, task, output_dir)
        plot_final_parity(predictions, task, output_dir)
        plot_acquisition_paths(frame, input_columns, task, result, output_dir)
    for output_symbol in sorted({task.output_symbol for task in tasks}):
        output_task = next(task for task in tasks if task.output_symbol == output_symbol)
        plot_rbf_slices(frame, input_columns, output_task, output_dir)
    plot_final_rmse_summary(results, output_dir)
    plot_disagreement_error(predictions, output_dir)
    plot_acquisition_diagnostics(acquisitions, output_dir)

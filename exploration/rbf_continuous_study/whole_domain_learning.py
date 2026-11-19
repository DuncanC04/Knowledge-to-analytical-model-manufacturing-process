"""Measure learning after regional MRR acquisition on full and target domains."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from exploration.active_learning_uncertainty import fit_rbf_truth
from src.active_learning.adaptation import _choose
from src.config_loader import load_config, resolve_path
from .disagreement_audit import _fit_audit_committee
from .experiment import (
    ArchiveTask,
    HOLDOUT_REGIONS,
    METHODS,
    _predict_aligned,
    discover_tasks,
    sample_continuous_design,
)

INITIAL_SIZE = 50
ACQUISITION_BUDGET = 20
DEFAULT_TRIALS = 10
DEFAULT_CANDIDATE_SIZE = 600
DEFAULT_EVALUATION_SIZE = 2000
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
REGION_LABELS = {
    "lower_edge": "Low-energy edge",
    "middle_gap": "Middle-energy gap",
    "upper_edge": "High-energy edge",
}


def _full_domain_design(
    bounds: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    return rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, len(bounds)))


def _score_domain(
    y_true: np.ndarray, model_predictions: np.ndarray
) -> tuple[float, float]:
    mean_prediction = model_predictions.mean(axis=0)
    return (
        float(r2_score(y_true, mean_prediction)),
        float(mean_squared_error(y_true, mean_prediction) ** 0.5),
    )


def run_whole_domain_experiment(
    frame: pd.DataFrame,
    input_columns: list[str],
    task: ArchiveTask,
    *,
    trials: int = DEFAULT_TRIALS,
    initial_size: int = INITIAL_SIZE,
    acquisition_budget: int = ACQUISITION_BUDGET,
    candidate_size: int = DEFAULT_CANDIDATE_SIZE,
    evaluation_size: int = DEFAULT_EVALUATION_SIZE,
    seed: int = 50,
) -> dict[str, Any]:
    """Run regional acquisition and evaluate on full and target-band domains."""
    if min(trials, initial_size, acquisition_budget, candidate_size, evaluation_size) < 1:
        raise ValueError("Trial, design, and budget sizes must all be positive.")
    if candidate_size <= acquisition_budget:
        raise ValueError("Candidate size must exceed the acquisition budget.")
    if task.output_symbol != "MRR" or task.axis_column != "PulseEnergy (microJ)":
        raise ValueError("This focused experiment requires the MRR / PulseEnergy task.")
    if len(task.records) < 5:
        raise ValueError("The experiment requires five saved equations.")

    x_data = frame[input_columns].to_numpy(dtype=float)
    if not np.all(np.isfinite(x_data)):
        raise ValueError("Configured input columns must contain only finite values.")
    bounds = np.column_stack([x_data.min(axis=0), x_data.max(axis=0)])
    axis_index = input_columns.index(task.axis_column)
    scaler = StandardScaler().fit(x_data)
    truth = fit_rbf_truth(frame, input_columns, task.output_column)
    committee = task.records[:5]
    curve_rows: list[dict] = []
    acquisition_rows: list[dict] = []

    for region_index, region in enumerate(HOLDOUT_REGIONS):
        for trial in range(trials):
            initial_rng = np.random.default_rng(
                np.random.SeedSequence([seed, region_index, trial, 101])
            )
            initial_x = sample_continuous_design(
                bounds, axis_index, region, initial_size, initial_rng, source=True
            )
            initial_y = truth(initial_x)
            candidate_x = sample_continuous_design(
                bounds,
                axis_index,
                region,
                candidate_size,
                np.random.default_rng(
                    np.random.SeedSequence([seed, region_index, trial, 202])
                ),
                source=False,
            )
            full_domain_x = _full_domain_design(
                bounds,
                evaluation_size,
                np.random.default_rng(np.random.SeedSequence([seed, trial, 303])),
            )
            full_domain_y = truth(full_domain_x)
            target_domain_x = sample_continuous_design(
                bounds,
                axis_index,
                region,
                evaluation_size,
                np.random.default_rng(
                    np.random.SeedSequence([seed, region_index, trial, 304])
                ),
                source=False,
            )
            target_domain_y = truth(target_domain_x)
            evaluation_x = np.vstack([full_domain_x, target_domain_x])
            split_id = f"{task.output_symbol}__{task.axis_column}:{region}:{trial}"

            for method_index, method in enumerate(METHODS):
                observed_x = initial_x.copy()
                observed_y = initial_y.copy()
                candidate_available = np.ones(candidate_size, dtype=bool)
                method_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [seed, region_index, trial, method_index + 1, 404]
                    )
                )

                for acquisitions in range(acquisition_budget + 1):
                    fitted, _, fit_failures, underdetermined = _fit_audit_committee(
                        committee, observed_x, observed_y
                    )
                    available_indices = np.flatnonzero(candidate_available)
                    available_x = candidate_x[candidate_available]
                    candidate_predictions, evaluation_predictions, prediction_failures = (
                        _predict_aligned(
                            committee, fitted, available_x, evaluation_x
                        )
                    )
                    full_r2, full_rmse = _score_domain(
                        full_domain_y,
                        evaluation_predictions[:, :evaluation_size],
                    )
                    target_r2, target_rmse = _score_domain(
                        target_domain_y,
                        evaluation_predictions[:, evaluation_size:],
                    )
                    curve_rows.append(
                        {
                            "split_id": split_id,
                            "task_id": f"{task.output_symbol}__{task.axis_column}",
                            "output_symbol": task.output_symbol,
                            "axis_column": task.axis_column,
                            "region": region,
                            "trial": trial,
                            "initial_size": initial_size,
                            "method": method,
                            "acquisitions": acquisitions,
                            "evaluation_size": evaluation_size,
                            "target_evaluation_size": evaluation_size,
                            "committee_model_count": len(evaluation_predictions),
                            "r2": full_r2,
                            "rmse": full_rmse,
                            "target_r2": target_r2,
                            "target_rmse": target_rmse,
                            "fit_failures": int(sum(bool(item) for item in fit_failures)),
                            "prediction_failures": len(prediction_failures),
                            "underdetermined_models": len(underdetermined),
                        }
                    )
                    if acquisitions == acquisition_budget:
                        break

                    with warnings.catch_warnings(record=True) as caught_warnings:
                        warnings.simplefilter("always")
                        selected_position, score_info = _choose(
                            method,
                            available_x,
                            observed_x,
                            candidate_predictions,
                            observed_y,
                            scaler,
                            method_rng,
                        )
                    selected_index = int(available_indices[selected_position])
                    selected_x = candidate_x[selected_index]
                    selected_y = float(truth(selected_x.reshape(1, -1))[0])
                    acquisition_rows.append(
                        {
                            "split_id": split_id,
                            "task_id": f"{task.output_symbol}__{task.axis_column}",
                            "region": region,
                            "trial": trial,
                            "initial_size": initial_size,
                            "method": method,
                            "acquisition": acquisitions + 1,
                            "candidate_index": selected_index,
                            "observations_before_query": len(observed_y),
                            "observations_after_query": len(observed_y) + 1,
                            "selected_response": selected_y,
                            "warnings": [
                                f"{warning.category.__name__}: {warning.message}"
                                for warning in caught_warnings
                            ],
                            **{
                                column: float(value)
                                for column, value in zip(input_columns, selected_x)
                            },
                            **score_info,
                        }
                    )
                    candidate_available[selected_index] = False
                    observed_x = np.vstack([observed_x, selected_x])
                    observed_y = np.append(observed_y, selected_y)

    return {
        "curves": curve_rows,
        "acquisitions": acquisition_rows,
        "settings": {
            "task_id": f"{task.output_symbol}__{task.axis_column}",
            "output_column": task.output_column,
            "input_columns": list(input_columns),
            "method_names": list(METHODS),
            "committee_model_count": 5,
            "trials": trials,
            "initial_size": initial_size,
            "acquisition_budget": acquisition_budget,
            "candidate_size": candidate_size,
            "evaluation_size": evaluation_size,
            "evaluation_domains": [
                "uniform over the full four-input bounding box",
                "uniform over the selected pulse-energy target band and full bounds of other inputs",
            ],
            "training_design": "initial points sampled outside target band; queries sampled inside target band",
            "seed": seed,
        },
    }


def save_whole_domain_results(result: dict[str, Any], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    curves = pd.DataFrame(result["curves"])
    acquisitions = pd.DataFrame(result["acquisitions"])
    curves_path = output_dir / "whole_domain_learning_curves.csv"
    acquisitions_path = output_dir / "whole_domain_acquisitions.csv"
    summary_path = output_dir / "whole_domain_learning_summary.csv"
    target_summary_path = output_dir / "new_domain_learning_summary.csv"
    settings_path = output_dir / "whole_domain_experiment.json"
    curves.to_csv(curves_path, index=False)
    acquisitions.to_csv(acquisitions_path, index=False)
    summary = (
        curves.groupby(["region", "method", "acquisitions"], as_index=False)
        .agg(
            r2_median=("r2", "median"),
            r2_lower=("r2", lambda values: values.quantile(0.25)),
            r2_upper=("r2", lambda values: values.quantile(0.75)),
            rmse_median=("rmse", "median"),
            rmse_lower=("rmse", lambda values: values.quantile(0.25)),
            rmse_upper=("rmse", lambda values: values.quantile(0.75)),
            trials=("split_id", "nunique"),
        )
    )
    summary.to_csv(summary_path, index=False)
    target_summary = (
        curves.groupby(["region", "method", "acquisitions"], as_index=False)
        .agg(
            r2_median=("target_r2", "median"),
            r2_lower=("target_r2", lambda values: values.quantile(0.25)),
            r2_upper=("target_r2", lambda values: values.quantile(0.75)),
            rmse_median=("target_rmse", "median"),
            rmse_lower=("target_rmse", lambda values: values.quantile(0.25)),
            rmse_upper=("target_rmse", lambda values: values.quantile(0.75)),
            trials=("split_id", "nunique"),
        )
    )
    target_summary.to_csv(target_summary_path, index=False)
    settings_path.write_text(
        json.dumps(result["settings"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    paths = [
        curves_path,
        acquisitions_path,
        summary_path,
        target_summary_path,
        settings_path,
    ]

    for region in HOLDOUT_REGIONS:
        _save_region_figure(
            region,
            summary.loc[summary["region"] == region],
            "whole_domain",
            "Full-domain",
            result["settings"]["trials"],
            output_dir,
            paths,
        )
    for region in HOLDOUT_REGIONS:
        _save_region_figure(
            region,
            target_summary.loc[target_summary["region"] == region],
            "new_domain",
            "New-domain",
            result["settings"]["trials"],
            output_dir,
            paths,
        )
    paths.extend(
        _save_region_r2_comparison(
            summary,
            "whole_domain",
            "Full-domain",
            output_dir,
            result["settings"]["trials"],
        )
    )
    paths.extend(
        _save_region_r2_comparison(
            target_summary,
            "new_domain",
            "New-domain",
            output_dir,
            result["settings"]["trials"],
        )
    )
    return paths


def _save_region_r2_comparison(
    summary: pd.DataFrame,
    suffix: str,
    title: str,
    output_dir: Path,
    trials: int,
) -> list[Path]:
    fig, axes = plt.subplots(1, len(HOLDOUT_REGIONS), figsize=(17, 5.5), sharey=True)
    for ax, region in zip(axes, HOLDOUT_REGIONS):
        region_summary = summary.loc[summary["region"] == region]
        for method in METHODS:
            rows = (
                region_summary.loc[region_summary["method"] == method]
                .sort_values("acquisitions")
            )
            x = rows["acquisitions"].to_numpy(dtype=float)
            median = rows["r2_median"].to_numpy(dtype=float)
            lower = rows["r2_lower"].to_numpy(dtype=float)
            upper = rows["r2_upper"].to_numpy(dtype=float)
            ax.plot(
                x,
                median,
                marker="o",
                markersize=3.5,
                linewidth=2,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
            ax.fill_between(x, lower, upper, color=COLORS[method], alpha=0.12)
        ax.set_title(REGION_LABELS[region], fontsize=12, color="#4B5563", weight="bold")
        ax.set_xlabel("New observations")
        ax.set_xticks(range(0, int(summary["acquisitions"].max()) + 1, 2))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("R²")
    fig.suptitle(
        f"{title} R² by region as observations are added",
        fontsize=17,
        color="#4B5563",
        weight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.92,
        f"MRR; 50 initial observations; median and IQR across {trials} runs",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.86),
        ncol=len(METHODS),
        frameon=False,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.16, wspace=0.16)
    plot_path = output_dir / f"mrr_pulse_energy_{suffix}_regions_r2_comparison.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [plot_path]


def _save_region_figure(
    region: str,
    region_summary: pd.DataFrame,
    suffix: str,
    title: str,
    trials: int,
    output_dir: Path,
    paths: list[Path],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for method in METHODS:
        rows = (
            region_summary.loc[region_summary["method"] == method]
            .sort_values("acquisitions")
        )
        x = rows["acquisitions"].to_numpy(dtype=float)
        for ax, median_name, lower_name, upper_name, label in (
            (axes[0], "r2_median", "r2_lower", "r2_upper", "R²"),
            (axes[1], "rmse_median", "rmse_lower", "rmse_upper", "RMSE"),
        ):
            median = rows[median_name].to_numpy(dtype=float)
            lower = rows[lower_name].to_numpy(dtype=float)
            upper = rows[upper_name].to_numpy(dtype=float)
            ax.plot(
                x,
                median,
                marker="o",
                markersize=4,
                linewidth=2.2,
                color=COLORS[method],
                label=METHOD_LABELS[method],
            )
            ax.fill_between(x, lower, upper, color=COLORS[method], alpha=0.12)
            ax.set_ylabel(label)
            ax.set_xlabel("New observations")
            ax.set_xticks(range(0, int(x.max()) + 1, 2))
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
    fig.text(
        0.5,
        0.98,
        f"{title} prediction as observations are added",
        ha="center",
        va="top",
        fontsize=17,
        color="#4B5563",
        weight="bold",
    )
    fig.text(
        0.5,
        0.935,
        f"MRR - {REGION_LABELS[region]}; 50 initial observations; median and IQR across {trials} runs",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#6B7280",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.78, bottom=0.13, wspace=0.28)
    plot_path = output_dir / f"mrr_pulse_energy_{region}_{suffix}.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    paths.append(plot_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--initial-size", type=int, default=INITIAL_SIZE)
    parser.add_argument("--acquisition-budget", type=int, default=ACQUISITION_BUDGET)
    parser.add_argument("--candidate-size", type=int, default=DEFAULT_CANDIDATE_SIZE)
    parser.add_argument("--evaluation-size", type=int, default=DEFAULT_EVALUATION_SIZE)
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()

    cfg = load_config(args.config)
    frame = pd.read_excel(resolve_path(cfg, cfg["dataset"]["file"]))
    input_columns = cfg["input_columns"]
    archive_dir = resolve_path(cfg, "output/active_learning/equations")
    tasks, _ = discover_tasks(
        cfg["_root"],
        archive_dir,
        cfg["variables"]["outputs"],
        input_columns,
        5,
    )
    task = next(
        (
            task
            for task in tasks
            if task.output_symbol == "MRR"
            and task.axis_column == "PulseEnergy (microJ)"
        ),
        None,
    )
    if task is None:
        raise FileNotFoundError("No saved MRR / PulseEnergy equation archive is available.")

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(cfg, cfg["output"]["dir"])
        / "rbf_continuous_study"
        / "whole_domain_mrr_pulse_energy"
    )
    result = run_whole_domain_experiment(
        frame,
        input_columns,
        task,
        trials=args.trials,
        initial_size=args.initial_size,
        acquisition_budget=args.acquisition_budget,
        candidate_size=args.candidate_size,
        evaluation_size=args.evaluation_size,
        seed=args.seed,
    )
    paths = save_whole_domain_results(result, output_dir)
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()

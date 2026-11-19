"""Focused audit of when saved-equation disagreement identifies valuable queries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

from exploration.active_learning_uncertainty import fit_rbf_truth
from src.active_learning.adaptation import (
    _choose,
    _predict,
)
from src.config_loader import load_config, resolve_path
from .experiment import (
    HOLDOUT_REGIONS,
    METHODS,
    _predict_aligned,
    discover_tasks,
    sample_continuous_design,
)
from src.modeling import _extract_function

FOCUSED_TASKS = (
    ("MRR", "PulseEnergy (microJ)", "lower_edge", "promising"),
    ("MRR", "PulseEnergy (microJ)", "middle_gap", "promising"),
    ("MRR", "PulseEnergy (microJ)", "upper_edge", "promising"),
    ("W", "PulseEnergy (microJ)", "upper_edge", "promising"),
    ("W", "PulseEnergy (microJ)", "middle_gap", "promising"),
    ("W", "ScanningSpeed (mm/s)", "upper_edge", "promising"),
    ("W", "ScanningSpeed (mm/s)", "middle_gap", "promising"),
    ("W", "PulseEnergy (microJ)", "lower_edge", "control"),
    ("W", "ScanningSpeed (mm/s)", "lower_edge", "control"),
)
INITIAL_SIZES = (5, 8, 10, 12, 15, 20)
AUDIT_METHODS = (*METHODS, "hybrid")


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(mean_squared_error(actual, predicted) ** 0.5)


def _rank_metrics(disagreement: np.ndarray, absolute_error: np.ndarray) -> dict[str, float]:
    if len(disagreement) != len(absolute_error) or not len(disagreement):
        raise ValueError("Disagreement and error arrays must have the same nonzero length.")
    if np.std(disagreement) == 0 or np.std(absolute_error) == 0:
        rho = float("nan")
    else:
        rho = float(spearmanr(disagreement, absolute_error).statistic)
    top_error = np.argsort(absolute_error)[-max(1, int(np.ceil(0.1 * len(absolute_error)))) :]
    top_disagreement = np.argsort(disagreement)[-len(top_error) :]
    overlap = len(set(top_error) & set(top_disagreement))
    return {
        "spearman_disagreement_abs_error": rho,
        "top10_error_capture": float(overlap / len(top_error)),
        "top10_error_enrichment": float(overlap / len(top_error) / (len(top_error) / len(absolute_error))),
    }


def _task_lookup(tasks: list[Any]) -> dict[tuple[str, str], Any]:
    return {(task.output_symbol, task.axis_column): task for task in tasks}


def _fit_audit_committee(
    records: list[dict], x: np.ndarray, y: np.ndarray
) -> tuple[list[np.ndarray | None], list[list[float]], list[str], list[str]]:
    fitted: list[np.ndarray | None] = []
    parameters: list[list[float]] = []
    failures: list[str] = []
    underdetermined: list[str] = []
    inputs = tuple(x[:, index] for index in range(x.shape[1]))
    for record in records:
        candidate_id = str(record.get("candidate_id", "unknown"))
        function = _extract_function(record["model_code"])
        n_parameters = len(record.get("parameters", []))
        if not n_parameters:
            n_parameters = len(function.__code__.co_varnames) - 1
        is_underdetermined = len(y) < n_parameters
        try:
            fit, _ = curve_fit(
                function,
                inputs,
                y,
                p0=np.ones(n_parameters),
                method="trf" if is_underdetermined else "lm",
                maxfev=100_000,
            )
            predicted = np.asarray(function(inputs, *fit), dtype=float)
            if not np.all(np.isfinite(predicted)):
                raise ValueError("non-finite fitted prediction")
            fitted.append(fit)
            parameters.append([float(value) for value in fit])
            failures.append("")
            if is_underdetermined:
                underdetermined.append(candidate_id)
        except Exception as exc:
            fitted.append(None)
            parameters.append([])
            failures.append(f"{type(exc).__name__}: {exc}")
    return fitted, parameters, failures, underdetermined


def _make_candidate_value_rows(
    *,
    committee: list[dict],
    current_fit: list[np.ndarray | None],
    observed_x: np.ndarray,
    observed_y: np.ndarray,
    evaluation_x: np.ndarray,
    evaluation_y: np.ndarray,
    candidate_x: np.ndarray,
    candidate_y: np.ndarray,
    candidate_mean: np.ndarray,
    candidate_disagreement: np.ndarray,
    audited_indices: np.ndarray,
    scaler: StandardScaler,
    context: dict,
) -> list[dict]:
    current_predictions = _predict(committee, current_fit, evaluation_x)
    baseline_rmse = _rmse(evaluation_y, current_predictions.mean(axis=0))
    scaled_candidates = scaler.transform(candidate_x[audited_indices])
    scaled_observed = scaler.transform(observed_x)
    score_distances = np.sqrt(
        ((scaled_candidates[:, None, :] - scaled_observed[None, :, :]) ** 2).sum(axis=2)
    )
    audited_disagreement = candidate_disagreement[audited_indices]
    audited_distance = score_distances.min(axis=1)

    rows = []
    for local_index, pool_index in enumerate(audited_indices):
        updated_x = np.vstack([observed_x, candidate_x[pool_index]])
        updated_y = np.append(observed_y, candidate_y[pool_index])
        updated_fit, _, fit_failures, underdetermined = _fit_audit_committee(
            committee, updated_x, updated_y
        )
        updated_predictions = _predict(committee, updated_fit, evaluation_x)
        updated_rmse = _rmse(evaluation_y, updated_predictions.mean(axis=0))
        rows.append(
            {
                **context,
                "candidate_index": int(pool_index),
                "candidate_disagreement": float(audited_disagreement[local_index]),
                "candidate_distance": float(audited_distance[local_index]),
                "candidate_abs_error_before_query": float(
                    abs(candidate_y[pool_index] - candidate_mean[pool_index])
                ),
                "baseline_rmse": baseline_rmse,
                "post_query_rmse": updated_rmse,
                "rmse_improvement": baseline_rmse - updated_rmse,
                "fit_failures": int(sum(bool(value) for value in fit_failures)),
                "underdetermined_models": len(underdetermined),
            }
        )
    return rows


def _audit_one_split(
    *,
    task: Any,
    frame: pd.DataFrame,
    input_columns: list[str],
    region: str,
    trials: int,
    candidate_size: int,
    evaluation_size: int,
    candidate_value_size: int,
    acquisition_budget: int,
    initial_sizes: tuple[int, ...],
    focused_tasks: tuple[tuple[str, str, str, str], ...],
    seed: int,
    candidate_rank_sink: Callable[[list[dict]], None] | None = None,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    x_data = frame[input_columns].to_numpy(dtype=float)
    bounds = np.column_stack([x_data.min(axis=0), x_data.max(axis=0)])
    axis_index = input_columns.index(task.axis_column)
    truth = fit_rbf_truth(frame, input_columns, task.output_column)
    scaler = StandardScaler().fit(x_data)
    committee = task.records[:5]
    if len(committee) != 5:
        raise ValueError(f"Expected a five-model committee for {task.output_symbol}/{task.axis_column}.")
    curves: list[dict] = []
    candidate_rows: list[dict] = []
    acquisition_rows: list[dict] = []
    candidate_rank_rows: list[dict] = []
    rank_summaries: list[dict] = []
    task_id = f"{task.output_symbol}__{task.axis_column}"
    region_index = HOLDOUT_REGIONS.index(region)

    for trial in range(trials):
        trial_rank_rows: list[dict] = []
        stable_task_key = sum(ord(character) for character in task_id)
        design_rng = np.random.default_rng(
            np.random.SeedSequence([seed, stable_task_key, region_index, trial, 0])
        )
        max_initial = max(initial_sizes)
        initial_x_max = sample_continuous_design(
            bounds, axis_index, region, max_initial, design_rng, source=True
        )
        candidate_x = sample_continuous_design(
            bounds, axis_index, region, candidate_size, design_rng, source=False
        )
        evaluation_x = sample_continuous_design(
            bounds, axis_index, region, evaluation_size, design_rng, source=False
        )
        candidate_y = truth(candidate_x)
        evaluation_y = truth(evaluation_x)
        split_id = f"{task_id}:{region}:{trial}"

        for initial_size in initial_sizes:
            observed_x = initial_x_max[:initial_size].copy()
            observed_y = truth(observed_x)
            fitted, _, fit_failures, underdetermined = _fit_audit_committee(
                committee, observed_x, observed_y
            )
            candidate_predictions = _predict(committee, fitted, candidate_x)
            evaluation_predictions = _predict(committee, fitted, evaluation_x)
            candidate_mean = candidate_predictions.mean(axis=0)
            candidate_disagreement = candidate_predictions.std(axis=0)
            audit_metrics = _rank_metrics(
                candidate_disagreement, np.abs(candidate_y - candidate_mean)
            )
            context = {
                "split_id": split_id,
                "task_id": task_id,
                "output_symbol": task.output_symbol,
                "axis_column": task.axis_column,
                "region": region,
                "region_class": next(
                    kind
                    for symbol, axis, named_region, kind in focused_tasks
                    if symbol == task.output_symbol
                    and axis == task.axis_column
                    and named_region == region
                ),
                "trial": trial,
                "initial_size": initial_size,
                "committee_model_count": len(committee),
            }
            baseline_rmse = _rmse(evaluation_y, evaluation_predictions.mean(axis=0))
            curves.append(
                {
                    **context,
                    "method": "baseline",
                    "acquisitions": 0,
                    "rmse": baseline_rmse,
                    "fit_failures": int(sum(bool(value) for value in fit_failures)),
                    "underdetermined_models": len(underdetermined),
                    **audit_metrics,
                }
            )

            audit_rng = np.random.default_rng(
                np.random.SeedSequence(
                    [seed, stable_task_key, trial, initial_size, region_index, 802]
                )
            )
            audited_indices = np.sort(
                audit_rng.choice(
                    candidate_size,
                    size=min(candidate_value_size, candidate_size),
                    replace=False,
                )
            )
            candidate_rows.extend(
                _make_candidate_value_rows(
                    committee=committee,
                    current_fit=fitted,
                    observed_x=observed_x,
                    observed_y=observed_y,
                    evaluation_x=evaluation_x,
                    evaluation_y=evaluation_y,
                    candidate_x=candidate_x,
                    candidate_y=candidate_y,
                    candidate_mean=candidate_mean,
                    candidate_disagreement=candidate_disagreement,
                    audited_indices=audited_indices,
                    scaler=scaler,
                    context=context,
                )
            )

            for method in AUDIT_METHODS:
                curves.append(
                    {
                        **context,
                        "method": method,
                        "acquisitions": 0,
                        "rmse": baseline_rmse,
                        "fit_failures": int(sum(bool(value) for value in fit_failures)),
                        "underdetermined_models": len(underdetermined),
                        **audit_metrics,
                    }
                )

                method_observed_x = observed_x.copy()
                method_observed_y = observed_y.copy()
                available = np.ones(candidate_size, dtype=bool)
                method_index = AUDIT_METHODS.index(method)
                method_rng = np.random.default_rng(
                    np.random.SeedSequence(
                        [seed, trial, initial_size, region_index, method_index + 1]
                    )
                )
                for acquisition_count in range(acquisition_budget):
                    fitted_method, _, failures, underdetermined = _fit_audit_committee(
                        committee, method_observed_x, method_observed_y
                    )
                    available_indices = np.flatnonzero(available)
                    available_x = candidate_x[available]
                    prediction, _, prediction_failures = _predict_aligned(
                        committee, fitted_method, available_x, evaluation_x
                    )
                    current_mean = prediction.mean(axis=0)
                    current_disagreement = prediction.std(axis=0)
                    current_error = np.abs(candidate_y[available_indices] - current_mean)
                    if method == "disagreement":
                        rank_summaries.append(
                            {
                                **context,
                                "method": method,
                                "acquisitions": acquisition_count,
                                "candidate_count": len(available_indices),
                                **_rank_metrics(current_disagreement, current_error),
                            }
                        )
                        scaled_available = scaler.transform(available_x)
                        scaled_observed = scaler.transform(method_observed_x)
                        distances = np.sqrt(
                            (
                                scaled_available[:, None, :]
                                - scaled_observed[None, :, :]
                            )
                            ** 2
                        ).sum(axis=2)
                        for candidate_position, pool_index in enumerate(available_indices):
                            trial_rank_rows.append(
                                {
                                    **context,
                                    "method": method,
                                    "acquisitions": acquisition_count,
                                    "candidate_index": int(pool_index),
                                    "rbf_truth": float(candidate_y[pool_index]),
                                    "committee_mean": float(current_mean[candidate_position]),
                                    "absolute_error": float(current_error[candidate_position]),
                                    "disagreement": float(current_disagreement[candidate_position]),
                                    "nearest_observed_distance": float(
                                        distances[candidate_position].min()
                                    ),
                                    "selected": False,
                                    **{
                                        column: float(value)
                                        for column, value in zip(
                                            input_columns, candidate_x[pool_index]
                                        )
                                    },
                                }
                            )

                    score_index, score_info = _choose(
                        method,
                        available_x,
                        method_observed_x,
                        prediction,
                        method_observed_y,
                        scaler,
                        method_rng,
                    )
                    selected_index = int(available_indices[score_index])

                    if method == "disagreement":
                        selected_rank_row = next(
                            row
                            for row in reversed(trial_rank_rows)
                            if row["candidate_index"] == selected_index
                            and row["split_id"] == split_id
                            and row["initial_size"] == initial_size
                        )
                        selected_rank_row["selected"] = True
                    selected_x = candidate_x[selected_index]
                    selected_y = float(candidate_y[selected_index])
                    available[selected_index] = False
                    method_observed_x = np.vstack([method_observed_x, selected_x])
                    method_observed_y = np.append(method_observed_y, selected_y)
                    updated_fit, _, updated_failures, updated_underdetermined = (
                        _fit_audit_committee(committee, method_observed_x, method_observed_y)
                    )
                    final_prediction = _predict(committee, updated_fit, evaluation_x)
                    acquisition_rows.append(
                        {
                            **context,
                            "method": method,
                            "acquisition": acquisition_count + 1,
                            "selected_index": selected_index,
                            "selected_disagreement": float(
                                np.std(prediction[:, np.flatnonzero(
                                    available_indices == selected_index
                                )[0]])
                            ),
                            "selected_rbf_error_before_query": float(
                                abs(
                                    selected_y
                                    - current_mean[
                                        np.flatnonzero(available_indices == selected_index)[0]
                                    ]
                                )
                            ),
                            "score": float(
                                score_info.get("score", score_info.get("random_score", 0.0))
                            ),
                            "fit_failures": int(sum(bool(value) for value in failures)),
                            "underdetermined_models": len(underdetermined),
                            "prediction_failures": len(prediction_failures),
                            "observations_before_query": len(method_observed_y) - 1,
                            "observations_after_query": len(method_observed_y),
                            "equation_fits_before_query": len(committee)
                            - sum(bool(value) for value in failures),
                            "equation_fits_after_query": len(committee)
                            - sum(bool(value) for value in updated_failures),
                        }
                    )
                    curves.append(
                        {
                            **context,
                            "method": method,
                            "acquisitions": acquisition_count + 1,
                            "rmse": _rmse(evaluation_y, final_prediction.mean(axis=0)),
                            "fit_failures": int(sum(bool(value) for value in updated_failures)),
                            "underdetermined_models": len(updated_underdetermined),
                        }
                    )
        if candidate_rank_sink is not None and trial_rank_rows:
            candidate_rank_sink(trial_rank_rows)
        else:
            candidate_rank_rows.extend(trial_rank_rows)
    return curves, candidate_rows, acquisition_rows, candidate_rank_rows, rank_summaries


def run_disagreement_audit(
    frame: pd.DataFrame,
    input_columns: list[str],
    tasks: list[Any],
    *,
    trials: int = 30,
    candidate_size: int = 600,
    evaluation_size: int = 400,
    candidate_value_size: int = 32,
    acquisition_budget: int = 8,
    initial_sizes: tuple[int, ...] = INITIAL_SIZES,
    focused_tasks: tuple[tuple[str, str, str, str], ...] = FOCUSED_TASKS,
    seed: int = 50,
    candidate_rank_sink: Callable[[list[dict]], None] | None = None,
) -> dict:
    """Audit candidate error/value ranking and paired learning curves."""
    if not initial_sizes or any(size < 1 for size in initial_sizes):
        raise ValueError("Initial sample sizes must be nonempty positive integers.")
    if len(set(initial_sizes)) != len(initial_sizes):
        raise ValueError("Initial sample sizes must be unique.")
    if not focused_tasks:
        raise ValueError("At least one focused task and region is required.")
    task_map = _task_lookup(tasks)
    curves: list[dict] = []
    candidate_values: list[dict] = []
    acquisitions: list[dict] = []
    candidate_rank_rows: list[dict] = []
    rank_summaries: list[dict] = []
    for symbol, axis, region, _ in focused_tasks:
        task = task_map.get((symbol, axis))
        if task is None:
            raise ValueError(f"Focused audit requires saved archive for {symbol}/{axis}.")
        task_curves, task_candidates, task_acquisitions, task_ranks, task_rank_summaries = _audit_one_split(
            task=task,
            frame=frame,
            input_columns=input_columns,
            region=region,
            trials=trials,
            candidate_size=candidate_size,
            evaluation_size=evaluation_size,
            candidate_value_size=candidate_value_size,
            acquisition_budget=acquisition_budget,
            initial_sizes=initial_sizes,
            focused_tasks=focused_tasks,
            seed=seed,
            candidate_rank_sink=candidate_rank_sink,
        )
        curves.extend(task_curves)
        candidate_values.extend(task_candidates)
        acquisitions.extend(task_acquisitions)
        candidate_rank_rows.extend(task_ranks)
        rank_summaries.extend(task_rank_summaries)

    return {
        "settings": {
            "trials": trials,
            "candidate_size": candidate_size,
            "evaluation_size": evaluation_size,
            "counterfactual_candidates_per_trial": candidate_value_size,
            "acquisition_budget": acquisition_budget,
            "seed": seed,
            "initial_sizes": list(initial_sizes),
            "committee_model_count": 5,
            "committee_ids_by_task": {
                f"{task.output_symbol}__{task.axis_column}": [
                    str(record.get("candidate_id", f"equation_{index}"))
                    for index, record in enumerate(task.records[:5])
                ]
                for task in tasks
            },
            "methods": list(AUDIT_METHODS),
            "focused_tasks": [
                {
                    "output_symbol": symbol,
                    "axis_column": axis,
                    "region": region,
                    "region_class": kind,
                }
                for symbol, axis, region, kind in focused_tasks
            ],
            "oracle_is_independent_holdout": False,
            "counterfactual_scope": (
                "uniform random audit subset of candidate pool; oracle regret is "
                "relative to the best candidate in this audited subset"
            ),
        },
        "curves": curves,
        "candidate_values": candidate_values,
        "acquisitions": acquisitions,
        "candidate_rank_rows": candidate_rank_rows,
        "candidate_rank_summaries": rank_summaries,
    }


def save_audit(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "disagreement_audit.json").write_text(
        json.dumps(
            {
                "settings": result["settings"],
                "curve_file": "learning_curves.csv",
                "candidate_value_file": "candidate_value_audit.csv",
                "acquisition_file": "acquisitions.csv",
                "candidate_rank_file": "candidate_error_ranks.csv.gz",
                "candidate_rank_summary_file": "candidate_rank_summary.csv",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    curves = pd.DataFrame(result["curves"])
    candidate_values = pd.DataFrame(result["candidate_values"])
    acquisitions = pd.DataFrame(result["acquisitions"])
    curves.to_csv(output_dir / "learning_curves.csv", index=False)
    candidate_values.to_csv(output_dir / "candidate_value_audit.csv", index=False)
    acquisitions.to_csv(output_dir / "acquisitions.csv", index=False)
    pd.DataFrame(result["candidate_rank_summaries"]).to_csv(
        output_dir / "candidate_rank_summary.csv", index=False
    )
    random_curves = curves[curves["method"] == "random"][
        ["split_id", "task_id", "region", "initial_size", "acquisitions", "rmse"]
    ].rename(columns={"rmse": "random_rmse"})
    paired = curves[
        (curves["method"] != "random") & (curves["acquisitions"] > 0)
    ].merge(
        random_curves,
        on=["split_id", "task_id", "region", "initial_size", "acquisitions"],
        validate="many_to_one",
    )
    paired["rmse_delta_vs_random"] = paired["rmse"] - paired["random_rmse"]
    early_summary = (
        paired[paired["acquisitions"].isin((1, 2))]
        .groupby(["method", "initial_size", "acquisitions"], as_index=False)
        .agg(
            paired_trials=("split_id", "nunique"),
            mean_rmse_delta_vs_random=("rmse_delta_vs_random", "mean"),
            median_rmse_delta_vs_random=("rmse_delta_vs_random", "median"),
            win_rate_vs_random=("rmse_delta_vs_random", lambda values: float((values < 0).mean())),
            tie_rate_vs_random=("rmse_delta_vs_random", lambda values: float((values == 0).mean())),
        )
    )
    early_summary.to_csv(output_dir / "early_query_comparison.csv", index=False)
    paired_summary = (
        paired.groupby(
            ["task_id", "region", "region_class", "initial_size", "method", "acquisitions"],
            as_index=False,
        )
        .agg(
            paired_trials=("split_id", "nunique"),
            mean_rmse_delta_vs_random=("rmse_delta_vs_random", "mean"),
            median_rmse_delta_vs_random=("rmse_delta_vs_random", "median"),
            win_rate_vs_random=("rmse_delta_vs_random", lambda values: float((values < 0).mean())),
        )
    )
    paired_summary.to_csv(output_dir / "paired_strategy_comparison.csv", index=False)

    candidate_trial_rows = []
    trial_keys = [
        "split_id",
        "task_id",
        "region",
        "region_class",
        "initial_size",
    ]
    for keys, group in candidate_values.groupby(trial_keys, dropna=False):
        rank = _rank_metrics(
            group["candidate_disagreement"].to_numpy(float),
            group["candidate_abs_error_before_query"].to_numpy(float),
        )
        chosen = group.loc[group["candidate_disagreement"].idxmax()]
        candidate_trial_rows.append(
            {
                **dict(zip(
                    trial_keys,
                    keys,
                )),
                "candidate_count": len(group),
                "underdetermined_models": float(chosen["underdetermined_models"]),
                **rank,
                "mean_counterfactual_improvement": float(group["rmse_improvement"].mean()),
                "top_disagreement_improvement": float(chosen["rmse_improvement"]),
                "oracle_best_subset_improvement": float(group["rmse_improvement"].max()),
                "top_disagreement_regret": float(
                    group["rmse_improvement"].max() - chosen["rmse_improvement"]
                ),
                "top_disagreement_beats_random_mean": float(
                    chosen["rmse_improvement"] - group["rmse_improvement"].mean()
                ),
            }
        )
    trial_summary = pd.DataFrame(candidate_trial_rows)
    trial_summary.to_csv(output_dir / "candidate_value_by_trial.csv", index=False)
    summary_keys = ["task_id", "region", "region_class", "initial_size"]
    summaries = (
        trial_summary.groupby(summary_keys, as_index=False)
        .agg(
            trial_count=("split_id", "nunique"),
            candidate_count=("candidate_count", "mean"),
            mean_underdetermined_models=("underdetermined_models", "mean"),
            spearman_disagreement_abs_error=("spearman_disagreement_abs_error", "mean"),
            top10_error_capture=("top10_error_capture", "mean"),
            top10_error_enrichment=("top10_error_enrichment", "mean"),
            mean_counterfactual_improvement=("mean_counterfactual_improvement", "mean"),
            mean_top_disagreement_improvement=("top_disagreement_improvement", "mean"),
            mean_oracle_best_subset_improvement=("oracle_best_subset_improvement", "mean"),
            mean_top_disagreement_regret=("top_disagreement_regret", "mean"),
            mean_top_disagreement_beats_random_mean=("top_disagreement_beats_random_mean", "mean"),
        )
    )
    pd.DataFrame(summaries).to_csv(output_dir / "candidate_value_summary.csv", index=False)

    curve_summary = (
        curves.groupby(
            [
                "task_id",
                "region",
                "region_class",
                "initial_size",
                "method",
                "acquisitions",
            ],
            as_index=False,
        )
        .agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"))
        .fillna(0.0)
    )
    curve_summary.to_csv(output_dir / "learning_curve_summary.csv", index=False)
    _write_report(
        curve_summary,
        pd.DataFrame(summaries),
        early_summary,
        output_dir / "REPORT.md",
    )


def _write_report(
    curves: pd.DataFrame,
    candidate: pd.DataFrame,
    early_summary: pd.DataFrame,
    path: Path,
) -> None:
    final = curves[curves["acquisitions"] == curves["acquisitions"].max()]
    comparisons = final.pivot_table(
        index=["task_id", "region", "initial_size"],
        columns="method",
        values="rmse_mean",
    ).reset_index()
    if {"disagreement", "random", "maximin", "gp_uncertainty", "hybrid"}.issubset(comparisons.columns):
        comparisons["disagreement_vs_random"] = comparisons["disagreement"] - comparisons["random"]
        comparisons["disagreement_vs_maximin"] = comparisons["disagreement"] - comparisons["maximin"]
        comparisons["disagreement_vs_gpr"] = comparisons["disagreement"] - comparisons["gp_uncertainty"]
        comparisons["disagreement_vs_hybrid"] = comparisons["disagreement"] - comparisons["hybrid"]
    lines = [
        "# Focused model-disagreement audit",
        "",
        "The audit tests whether disagreement ranks actual candidate errors, whether",
        "a high-disagreement candidate has positive counterfactual value, and how",
        "sequential acquisition changes learning curves across initial design sizes.",
        "",
        "Only the five highest-ranked saved equations are used. Coefficients are",
        "refit after every newly labeled point before choosing the next point.",
        "",
        "This is an RBF-oracle retrospective experiment, not an independent",
        "real-data holdout: the thin-plate-spline oracle is fitted to all observed",
        "data. Counterfactual value is evaluated on a uniform random subset of the",
        "candidate pool; oracle regret is relative only to the best point in that",
        "audited subset.",
        "Some 5-point initial fits are underdetermined; trust-region least squares",
        "returns a fit, but it is non-unique. The mean number of underdetermined",
        "equations is reported in the candidate-value summary.",
        "",
        "## First two queries compared with random",
        "",
        "Negative RMSE deltas favor the named strategy over random. Each row",
        "groups matched task/region/trial outcomes by initial sample",
        "size and query number. Win rate is the fraction of paired trials with",
        "lower RMSE than random.",
        "",
        _markdown_table(
            early_summary.sort_values(
                ["acquisitions", "initial_size", "mean_rmse_delta_vs_random"]
            ),
            floatfmt=".3f",
        ),
        "",
        "## Most promising error-ranking settings",
        "",
    ]
    top = candidate.sort_values("spearman_disagreement_abs_error", ascending=False).head(8)
    lines.append(
        _markdown_table(
            top[
            [
                "task_id",
                "region",
                "initial_size",
                "mean_underdetermined_models",
                "spearman_disagreement_abs_error",
                "top10_error_capture",
                "mean_top_disagreement_improvement",
                "mean_top_disagreement_regret",
            ]
            ],
            floatfmt=".3f",
        )
    )
    lines.extend(["", "## Final RMSE comparison", ""])
    lines.append(
        _markdown_table(
            comparisons[
            [
                column
                for column in (
                    "task_id",
                    "region",
                    "initial_size",
                    "disagreement_vs_random",
                    "disagreement_vs_maximin",
                    "disagreement_vs_gpr",
                    "disagreement_vs_hybrid",
                )
                if column in comparisons
            ]
            ]
            .sort_values(["task_id", "region", "initial_size"]),
            floatfmt=".3f",
        )
    )
    lines.extend(
        [
            "",
            "Negative RMSE differences favor disagreement. Interpret comparisons",
            "paired by task, region, trial, and initial size; error",
            "ranking and counterfactual-value metrics answer different questions.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame, *, floatfmt: str = ".3f") -> str:
    columns = [str(column) for column in frame.columns]
    rendered = []
    for row in frame.itertuples(index=False, name=None):
        rendered.append(
            [
                format(value, floatfmt)
                if isinstance(value, (float, np.floating)) and np.isfinite(value)
                else ("" if pd.isna(value) else str(value))
                for value in row
            ]
        )
    return "\n".join(
        ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        + ["| " + " | ".join(row) + " |" for row in rendered]
    )


def plot_audit(result: dict, output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    curves = pd.DataFrame(result["curves"])
    case = FOCUSED_TASKS[0]
    symbol, axis, region, _ = case
    initial_size = 5
    task_id = f"{symbol}__{axis}"
    subset = curves[
        (curves["task_id"] == task_id)
        & (curves["region"] == region)
        & (curves["initial_size"] == initial_size)
        & curves["method"].isin((*METHODS, "baseline"))
    ].copy()
    baseline = subset.loc[subset["method"] == "baseline", ["split_id", "rmse"]].rename(
        columns={"rmse": "baseline_rmse"}
    )
    subset = subset[subset["method"] != "baseline"].merge(
        baseline, on="split_id", validate="many_to_one"
    )
    subset["relative_rmse"] = subset["rmse"] / subset["baseline_rmse"].clip(lower=1e-12)
    colors = {
        "random": "#65717E",
        "maximin": "#E69F00",
        "gp_uncertainty": "#56B4E9",
        "disagreement": "#CC79A7",
    }

    plt.rcParams.update({"font.size": 13})
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    for method in METHODS:
        rows = subset[subset["method"] == method].groupby("acquisitions")["relative_rmse"]
        median = rows.median()
        lower = rows.quantile(0.25)
        upper = rows.quantile(0.75)
        ax.plot(
            median.index,
            median.to_numpy(),
            marker="o",
            linewidth=2.4,
            color=colors[method],
            label=method.replace("_", " ").title(),
        )
        ax.fill_between(
            median.index.to_numpy(dtype=float),
            lower.reindex(median.index).to_numpy(),
            upper.reindex(median.index).to_numpy(),
            color=colors[method],
            alpha=0.12,
        )
    ax.axhline(1, color="#343A40", linestyle="--", linewidth=1.2)
    ax.set_title("One example: MRR at the low pulse-energy edge")
    ax.set_xlabel("New observations")
    ax.set_ylabel("Median test RMSE / starting RMSE")
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "representative_learning_curve.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--candidate-size", type=int, default=600)
    parser.add_argument("--evaluation-size", type=int, default=400)
    parser.add_argument("--candidate-value-size", type=int, default=32)
    parser.add_argument("--acquisition-budget", type=int, default=8)
    parser.add_argument(
        "--initial-sizes",
        type=lambda value: tuple(int(part) for part in value.split(",")),
        default=INITIAL_SIZES,
        help="Comma-separated initial sample sizes (default: 5,8,10,12,15,20).",
    )
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    if min(
        args.trials,
        args.candidate_size,
        args.evaluation_size,
        args.candidate_value_size,
        args.acquisition_budget,
    ) < 1:
        raise ValueError("All trial, design, and budget sizes must be positive.")
    if not args.initial_sizes or any(size < 1 for size in args.initial_sizes):
        raise ValueError("Initial sample sizes must be nonempty positive integers.")
    if len(set(args.initial_sizes)) != len(args.initial_sizes):
        raise ValueError("Initial sample sizes must be unique.")
    if args.candidate_size <= args.acquisition_budget:
        raise ValueError("candidate-size must exceed acquisition-budget.")
    cfg = load_config(args.config)
    frame = pd.read_excel(resolve_path(cfg, cfg["dataset"]["file"]))
    tasks, _ = discover_tasks(
        cfg["_root"],
        resolve_path(cfg, "output/active_learning/equations"),
        cfg["variables"]["outputs"],
        cfg["input_columns"],
        20,
    )
    task_map = _task_lookup(tasks)
    focused_tasks = []
    seen = set()
    for symbol, axis, _, _ in FOCUSED_TASKS:
        key = (symbol, axis)
        if key not in seen:
            focused_tasks.append(task_map[key])
            seen.add(key)
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(cfg, cfg["output"]["dir"])
        / "rbf_continuous_study"
        / "disagreement_audit"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    rank_path = output_dir / "candidate_error_ranks.csv.gz"
    if rank_path.exists():
        rank_path.unlink()

    def write_candidate_rank_batch(rows: list[dict]) -> None:
        pd.DataFrame(rows).to_csv(
            rank_path,
            index=False,
            mode="a",
            header=not rank_path.exists(),
            compression="gzip",
        )

    result = run_disagreement_audit(
        frame,
        cfg["input_columns"],
        focused_tasks,
        trials=args.trials,
        candidate_size=args.candidate_size,
        evaluation_size=args.evaluation_size,
        candidate_value_size=args.candidate_value_size,
        acquisition_budget=args.acquisition_budget,
        initial_sizes=args.initial_sizes,
        seed=args.seed,
        candidate_rank_sink=write_candidate_rank_batch,
    )
    save_audit(result, output_dir)
    candidate_summary = pd.read_csv(output_dir / "candidate_value_summary.csv")
    result["candidate_value_summary"] = candidate_summary.to_dict("records")
    early_summary = pd.read_csv(output_dir / "early_query_comparison.csv")
    result["early_query_summary"] = early_summary.to_dict("records")
    plot_audit(result, output_dir / "figures")
    print(f"Completed focused disagreement audit: {output_dir}")
    print(f"Curve rows: {len(result['curves'])}; candidate counterfactuals: {len(result['candidate_values'])}")


if __name__ == "__main__":
    main()

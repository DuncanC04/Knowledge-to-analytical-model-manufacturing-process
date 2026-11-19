"""RBF-oracle active-learning study using saved equation archives."""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from exploration.active_learning_uncertainty import fit_rbf_truth
from src.active_learning.adaptation import _choose, _fit_committee, load_equation_committee
from src.config_loader import ROOT
from src.modeling import _extract_function

METHODS = ("random", "maximin", "gp_uncertainty", "disagreement")
HOLDOUT_REGIONS = ("lower_edge", "middle_gap", "upper_edge")
REGION_FRACTIONS = {
    "lower_edge": (0.0, 0.2),
    "middle_gap": (0.4, 0.6),
    "upper_edge": (0.8, 1.0),
}


@dataclass(frozen=True)
class ArchiveTask:
    output_symbol: str
    output_column: str
    axis_column: str
    archive_path: Path
    records: list[dict[str, Any]]


def _safe_task_id(value: str) -> str:
    return "".join(character if character.isalnum() or character in "-_" else "_" for character in value)


def discover_tasks(
    project_root: Path,
    archive_dir: Path,
    outputs: list[dict],
    input_columns: list[str],
    committee_size: int,
) -> tuple[list[ArchiveTask], list[dict[str, str]]]:
    """Load every configured output/axis archive that is already on disk."""
    tasks: list[ArchiveTask] = []
    missing: list[dict[str, str]] = []
    for output in outputs:
        for axis in input_columns:
            task_id = _safe_task_id(f"{output['symbol']}__{axis}")
            archive_path = archive_dir / f"{task_id}_candidates.json"
            if not archive_path.exists():
                missing.append(
                    {
                        "output_symbol": output["symbol"],
                        "axis_column": axis,
                        "expected_archive": str(archive_path.relative_to(project_root)),
                    }
                )
                continue
            archive = json.loads(archive_path.read_text(encoding="utf-8"))
            if not isinstance(archive, list) or not archive:
                raise ValueError(f"Equation archive is empty or invalid: {archive_path}")
            selected_count = min(committee_size, len(archive))
            records = load_equation_committee(archive_path, count=selected_count)
            tasks.append(
                ArchiveTask(
                    output_symbol=output["symbol"],
                    output_column=output["column"],
                    axis_column=axis,
                    archive_path=archive_path,
                    records=records,
                )
            )
    return tasks, missing


def holdout_interval(bounds: np.ndarray, axis_index: int, region: str) -> tuple[float, float]:
    """Return a fixed fraction-of-domain band for the axis being held out."""
    if region not in REGION_FRACTIONS:
        raise ValueError(f"Unknown holdout region: {region}")
    low, high = bounds[axis_index]
    span = high - low
    if not np.isfinite(span) or span <= 0:
        raise ValueError(f"Input axis {axis_index} must have finite, nonzero range.")
    start, end = REGION_FRACTIONS[region]
    return float(low + start * span), float(low + end * span)


def _sample_axis_values(
    low: float,
    high: float,
    region: str,
    count: int,
    rng: np.random.Generator,
    *,
    source: bool,
) -> np.ndarray:
    if source:
        start, end = REGION_FRACTIONS[region]
        intervals = (
            [(low + end * (high - low), high)]
            if start == 0.0
            else ([(low, low + start * (high - low))] if end == 1.0 else [
                (low, low + start * (high - low)),
                (low + end * (high - low), high),
            ])
        )
    else:
        start, end = REGION_FRACTIONS[region]
        intervals = [(low + start * (high - low), low + end * (high - low))]

    widths = np.asarray([right - left for left, right in intervals], dtype=float)
    if np.any(widths <= 0):
        raise ValueError(f"Region {region} has no sampling width for the selected domain.")
    choices = rng.choice(len(intervals), size=count, p=widths / widths.sum())
    return np.asarray(
        [rng.uniform(*intervals[index]) for index in choices],
        dtype=float,
    )


def sample_continuous_design(
    bounds: np.ndarray,
    axis_index: int,
    region: str,
    count: int,
    rng: np.random.Generator,
    *,
    source: bool,
) -> np.ndarray:
    """Draw continuous coordinates inside or outside one held-out axis band."""
    if count < 1:
        raise ValueError("Sample count must be positive.")
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("bounds must have shape (n_features, 2).")
    if not 0 <= axis_index < len(bounds):
        raise IndexError("axis_index is outside the bounds matrix.")
    if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 1] <= bounds[:, 0]):
        raise ValueError("Every input bound must be finite and have positive width.")

    points = rng.uniform(bounds[:, 0], bounds[:, 1], size=(count, len(bounds)))
    points[:, axis_index] = _sample_axis_values(
        bounds[axis_index, 0],
        bounds[axis_index, 1],
        region,
        count,
        rng,
        source=source,
    )
    return points


def _predict_aligned(
    records: list[dict],
    fitted: list[np.ndarray | None],
    candidate_x: np.ndarray,
    evaluation_x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Use one consistent subset of finite equation predictions at both sets."""
    combined_x = np.vstack([candidate_x, evaluation_x])
    inputs = tuple(combined_x[:, index] for index in range(combined_x.shape[1]))
    candidate_predictions: list[np.ndarray] = []
    evaluation_predictions: list[np.ndarray] = []
    failures: list[str] = []
    split = len(candidate_x)

    for record, parameters in zip(records, fitted):
        candidate_id = str(record.get("candidate_id", "unknown"))
        if parameters is None:
            failures.append(f"{candidate_id}: coefficient fitting failed")
            continue
        try:
            prediction = np.asarray(
                _extract_function(record["model_code"])(inputs, *parameters),
                dtype=float,
            ).reshape(-1)
            if len(prediction) != len(combined_x) or not np.all(np.isfinite(prediction)):
                failures.append(f"{candidate_id}: non-finite or wrong-size prediction")
                continue
            candidate_predictions.append(prediction[:split])
            evaluation_predictions.append(prediction[split:])
        except Exception as exc:
            failures.append(f"{candidate_id}: {type(exc).__name__}: {exc}")

    if not candidate_predictions:
        details = "; ".join(failures[:3]) or "no equation models were available"
        raise ValueError(f"No equation produced finite predictions: {details}")
    return (
        np.asarray(candidate_predictions),
        np.asarray(evaluation_predictions),
        failures,
    )


def _score_predictions(y_true: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    mean_prediction = predictions.mean(axis=0)
    mse = float(mean_squared_error(y_true, mean_prediction))
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y_true, mean_prediction)),
        "r2": float(r2_score(y_true, mean_prediction)),
        "mean_model_disagreement": float(np.mean(np.std(predictions, axis=0))),
    }


def run_study(
    frame: pd.DataFrame,
    input_columns: list[str],
    tasks: list[ArchiveTask],
    *,
    trials: int = 3,
    initial_size: int = 20,
    acquisition_budget: int = 8,
    candidate_size: int = 1200,
    evaluation_size: int = 500,
    seed: int = 50,
) -> dict:
    """Run matched continuous-oracle trials for every saved archive."""
    if not tasks:
        raise ValueError("At least one saved equation archive is required.")
    if min(trials, initial_size, acquisition_budget, candidate_size, evaluation_size) < 1:
        raise ValueError("Trial counts, design sizes, and budgets must be positive.")
    if acquisition_budget >= candidate_size:
        raise ValueError("candidate_size must exceed acquisition_budget.")

    x_data = frame[input_columns].to_numpy(dtype=float)
    if not np.all(np.isfinite(x_data)):
        raise ValueError("Configured input columns contain non-finite values.")
    for task in tasks:
        if not np.all(np.isfinite(frame[task.output_column].to_numpy(dtype=float))):
            raise ValueError(f"Configured output contains non-finite values: {task.output_column}")
    bounds = np.column_stack([x_data.min(axis=0), x_data.max(axis=0)])
    input_scaler = StandardScaler().fit(x_data)
    truth_by_output: dict[str, Any] = {}
    for task in tasks:
        if task.output_symbol not in truth_by_output:
            truth_by_output[task.output_symbol] = fit_rbf_truth(
                frame, input_columns, task.output_column
            )
    results: list[dict] = []
    acquisitions: list[dict] = []
    predictions: list[dict] = []
    splits: list[dict] = []

    for task_index, task in enumerate(tasks):
        axis_index = input_columns.index(task.axis_column)
        truth = truth_by_output[task.output_symbol]
        archive_relative = (
            str(task.archive_path.relative_to(ROOT))
            if task.archive_path.is_relative_to(ROOT)
            else str(task.archive_path)
        )
        task_id = f"{task.output_symbol}__{task.axis_column}"
        for region_index, region in enumerate(HOLDOUT_REGIONS):
            heldout_low, heldout_high = holdout_interval(bounds, axis_index, region)
            for trial in range(trials):
                design_rng = np.random.default_rng(
                    np.random.SeedSequence([seed, task_index, region_index, trial, 0])
                )
                initial_x = sample_continuous_design(
                    bounds, axis_index, region, initial_size, design_rng, source=True
                )
                candidate_x = sample_continuous_design(
                    bounds, axis_index, region, candidate_size, design_rng, source=False
                )
                evaluation_x = sample_continuous_design(
                    bounds, axis_index, region, evaluation_size, design_rng, source=False
                )
                initial_y = truth(initial_x)
                evaluation_y = truth(evaluation_x)
                candidate_available = np.ones(candidate_size, dtype=bool)
                split_id = f"{task_id}:{region}:{trial}"
                splits.append(
                    {
                        "task_id": task_id,
                        "output_symbol": task.output_symbol,
                        "axis_column": task.axis_column,
                        "region": region,
                        "trial": trial,
                        "heldout_low": heldout_low,
                        "heldout_high": heldout_high,
                        "initial_size": initial_size,
                        "candidate_size": candidate_size,
                        "evaluation_size": evaluation_size,
                        "initial_inputs": initial_x.tolist(),
                    }
                )

                for method_index, method in enumerate(METHODS):
                    observed_x = initial_x.copy()
                    observed_y = initial_y.copy()
                    method_rng = np.random.default_rng(
                        np.random.SeedSequence(
                            [seed, task_index, region_index, trial, method_index + 1]
                        )
                    )

                    for acquisition_count in range(acquisition_budget + 1):
                        fitted, _, fit_failures = _fit_committee(
                            task.records, observed_x, observed_y
                        )
                        available_x = candidate_x[candidate_available]
                        candidate_predictions, evaluation_predictions, prediction_failures = (
                            _predict_aligned(
                                task.records, fitted, available_x, evaluation_x
                            )
                        )
                        metrics = _score_predictions(evaluation_y, evaluation_predictions)
                        results.append(
                            {
                                "split_id": split_id,
                                "task_id": task_id,
                                "output_symbol": task.output_symbol,
                                "output_column": task.output_column,
                                "axis_column": task.axis_column,
                                "region": region,
                                "trial": trial,
                                "method": method,
                                "acquisitions": acquisition_count,
                                "archive_path": archive_relative,
                                "models_used": int(len(evaluation_predictions)),
                                "fit_failures": int(sum(bool(item) for item in fit_failures)),
                                "fit_failure_details": [item for item in fit_failures if item],
                                "prediction_failures": len(prediction_failures),
                                **metrics,
                            }
                        )
                        if acquisition_count == acquisition_budget:
                            for point_index, (actual, predicted, spread) in enumerate(
                                zip(
                                    evaluation_y,
                                    evaluation_predictions.mean(axis=0),
                                    evaluation_predictions.std(axis=0),
                                )
                            ):
                                predictions.append(
                                    {
                                        "split_id": split_id,
                                        "task_id": task_id,
                                        "output_symbol": task.output_symbol,
                                        "axis_column": task.axis_column,
                                        "region": region,
                                        "trial": trial,
                                        "method": method,
                                        "point_index": point_index,
                                        "actual": float(actual),
                                        "predicted": float(predicted),
                                        "model_disagreement": float(spread),
                                        **{
                                            column: float(value)
                                            for column, value in zip(
                                                input_columns, evaluation_x[point_index]
                                            )
                                        },
                                    }
                                )
                            break

                        with warnings.catch_warnings(record=True) as caught_warnings:
                            warnings.simplefilter("always")
                            choice, score_info = _choose(
                                method,
                                available_x,
                                observed_x,
                                candidate_predictions,
                                observed_y,
                                input_scaler,
                                method_rng,
                            )
                        available_indices = np.flatnonzero(candidate_available)
                        selected_index = int(available_indices[choice])
                        selected_x = candidate_x[selected_index].copy()
                        selected_y = float(truth(selected_x.reshape(1, -1))[0])
                        candidate_available[selected_index] = False
                        observed_x = np.vstack([observed_x, selected_x])
                        observed_y = np.append(observed_y, selected_y)
                        acquisitions.append(
                            {
                                "split_id": split_id,
                                "task_id": task_id,
                                "output_symbol": task.output_symbol,
                                "axis_column": task.axis_column,
                                "region": region,
                                "trial": trial,
                                "method": method,
                                "acquisition": acquisition_count + 1,
                                "selected_rbf_value": selected_y,
                                "score": float(score_info.get("score", score_info.get("random_score", 0.0))),
                                "distance": score_info.get("distance"),
                                "disagreement": score_info.get("disagreement"),
                                "warnings": [
                                    f"{warning.category.__name__}: {warning.message}"
                                    for warning in caught_warnings
                                ],
                                **{
                                    column: float(value)
                                    for column, value in zip(input_columns, selected_x)
                                },
                            }
                        )

    return {
        "settings": {
            "trials": trials,
            "initial_size": initial_size,
            "acquisition_budget": acquisition_budget,
            "candidate_size": candidate_size,
            "evaluation_size": evaluation_size,
            "seed": seed,
            "methods": list(METHODS),
            "regions": list(HOLDOUT_REGIONS),
            "region_fractions": REGION_FRACTIONS,
            "input_columns": input_columns,
            "archive_tasks": [
                {
                    "output_symbol": task.output_symbol,
                    "output_column": task.output_column,
                    "axis_column": task.axis_column,
                    "archive_path": (
                        str(task.archive_path.relative_to(ROOT))
                        if task.archive_path.is_relative_to(ROOT)
                        else str(task.archive_path)
                    ),
                    "candidate_count": len(task.records),
                    "candidate_ids": [record.get("candidate_id") for record in task.records],
                }
                for task in tasks
            ],
            "oracle": "thin_plate_spline_rbf_fitted_to_full_dataset",
            "rbf_smoothing": 1e-3,
            "input_scaling": "StandardScaler fit to all configured input rows",
            "oracle_is_independent_holdout": False,
        },
        "results": results,
        "acquisitions": acquisitions,
        "predictions": predictions,
        "splits": splits,
    }


def save_results(result: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {key: value for key, value in result.items() if key != "predictions"}
    manifest["prediction_file"] = "evaluation_predictions.csv"
    (output_dir / "experiment.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    pd.DataFrame(result["results"]).to_csv(output_dir / "learning_curves.csv", index=False)
    pd.DataFrame(result["acquisitions"]).to_csv(output_dir / "acquisitions.csv", index=False)
    pd.DataFrame(result["predictions"]).to_csv(output_dir / "evaluation_predictions.csv", index=False)
    pd.DataFrame(result["splits"]).to_csv(output_dir / "split_manifest.csv", index=False)
    curves = pd.DataFrame(result["results"])
    summary = (
        curves.groupby(
            ["task_id", "output_symbol", "axis_column", "region", "method", "acquisitions"],
            as_index=False,
        )
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            r2_mean=("r2", "mean"),
            disagreement_mean=("mean_model_disagreement", "mean"),
        )
        .fillna(0.0)
    )
    summary.to_csv(output_dir / "learning_curve_summary.csv", index=False)

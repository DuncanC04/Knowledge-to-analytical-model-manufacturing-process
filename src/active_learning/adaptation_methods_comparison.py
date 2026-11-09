"""Compare target adaptation parameterizations on the stored MRR trials.

This experiment reuses the label-blind acquisition sequences from the long-horizon
run and compares adaptation models on the same locked target tests:

* source_fixed: pretrained equations with no target refit;
* target_only: previously computed unconstrained target-only refit;
* pooled_ols: source observations plus acquired target observations;
* anchored_ridge: target observations with a ridge prior on source coefficients;
* residual_offset: source prediction plus a target residual offset;
* residual_linear: source prediction plus a regularized linear residual model in
  the three non-domain-shift inputs.

The generated equations are never regenerated.  The linear-in-coefficients
design matrix is reconstructed by evaluating each saved equation at basis
coefficient vectors, which makes the anchored fits fast and reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from ..config_loader import load_config, resolve_path
from ..modeling import _extract_function
from .adaptation import _matrix, load_equation_committee


METHODS = ["source_fixed", "target_only", "pooled_ols", "anchored_ridge", "residual_offset", "residual_linear"]
POLICY_METHODS = ["random", "maximin", "disagreement", "hybrid"]
COLORS = {
    "source_fixed": "#666666",
    "target_only": "#CC79A7",
    "pooled_ols": "#0072B2",
    "anchored_ridge": "#D55E00",
    "residual_offset": "#009E73",
    "residual_linear": "#F0A202",
}


def _equation_matrix(record: dict, x: np.ndarray) -> np.ndarray:
    """Return the design matrix for an equation linear in its saved coefficients."""
    function = _extract_function(record["model_code"])
    n_parameters = len(record["parameters"])
    inputs = tuple(x[:, i] for i in range(x.shape[1]))
    zero = np.zeros(n_parameters, dtype=float)
    intercept = np.asarray(function(inputs, *zero), dtype=float)
    columns = []
    for index in range(n_parameters):
        basis = np.zeros(n_parameters, dtype=float)
        basis[index] = 1.0
        columns.append(np.asarray(function(inputs, *basis), dtype=float) - intercept)
    matrix = np.column_stack(columns)
    return matrix


def _source_predictions(records: list[dict], x: np.ndarray) -> np.ndarray:
    predictions = []
    for record in records:
        params = np.asarray(record["parameters"], dtype=float)
        predictions.append(_equation_matrix(record, x) @ params)
    return np.asarray(predictions)


def _fit_linear_equation(record: dict, x: np.ndarray, y: np.ndarray, prior: np.ndarray | None = None, lam: float = 0.0) -> np.ndarray:
    design = _equation_matrix(record, x)
    if prior is None or lam <= 0:
        return np.linalg.lstsq(design, y, rcond=None)[0]
    scale = np.maximum(np.abs(prior), 1.0)
    penalty = np.sqrt(lam) / scale
    augmented_x = np.vstack([design, np.diag(penalty)])
    augmented_y = np.concatenate([y, penalty * prior])
    return np.linalg.lstsq(augmented_x, augmented_y, rcond=None)[0]


def _fit_committee(records: list[dict], x: np.ndarray, y: np.ndarray, *, prior: bool = False, lam: float = 1.0) -> list[np.ndarray]:
    fitted = []
    for record in records:
        source_params = np.asarray(record["parameters"], dtype=float)
        fitted.append(_fit_linear_equation(record, x, y, source_params if prior else None, lam))
    return fitted


def _predict_fitted(records: list[dict], fitted: list[np.ndarray], x: np.ndarray) -> np.ndarray:
    return np.asarray([_equation_matrix(record, x) @ params for record, params in zip(records, fitted)])


def _metrics(predictions: np.ndarray, y: np.ndarray, n_parameters: int = 0) -> dict:
    prediction = np.mean(predictions, axis=0)
    mse = float(mean_squared_error(y, prediction))
    r2 = float(r2_score(y, prediction))
    adjusted = float("nan")
    denominator = len(y) - n_parameters - 1
    if denominator > 0:
        adjusted = float(1.0 - (1.0 - r2) * (len(y) - 1) / denominator)
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(mean_absolute_error(y, prediction)), "r2": r2, "adjusted_r2": adjusted}


def _residual_features(frame: pd.DataFrame, input_columns: list[str], scaler: StandardScaler, *, linear: bool) -> np.ndarray:
    x = frame[input_columns].to_numpy(float)
    scaled = scaler.transform(x)
    # The first input is the shifted domain axis.  It is constant in the target
    # domain, so the correction uses the other three operating variables.
    z = scaled[:, 1:]
    if linear:
        return np.column_stack([np.ones(len(z)), z])
    return np.ones((len(z), 1))


def _fit_residual(base: np.ndarray, features: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    penalty = np.sqrt(alpha) * np.eye(features.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.lstsq(np.vstack([features, penalty]), np.concatenate([y - base, np.zeros(features.shape[1])]), rcond=None)[0]


def _target_only_lookup(root: Path) -> pd.DataFrame:
    path = root / "output/adaptation_target_only/target_only_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    data = pd.read_csv(path)
    return data[(data["method"].isin(POLICY_METHODS)) & (data["acquisitions"] >= 0)].copy()


def generate(root: Path, config_path: str, source_result: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    frame = pd.read_excel(resolve_path(cfg, cfg["dataset"]["file"]))
    source_data = json.loads(source_result.read_text(encoding="utf-8"))
    records = load_equation_committee(resolve_path(cfg, "output/active_learning/equations/MRR__WaterSpeed__m_s__candidates.json"), count=20)
    long_results = pd.DataFrame(source_data["results"])
    long_results = long_results[(long_results["ensemble"] == "all20") & (long_results["source_size"] == 30) & long_results["method"].isin(POLICY_METHODS)].copy()
    splits = {(int(row["trial"]), 30): row for row in source_data["splits"]}
    target_only = _target_only_lookup(root)
    rows = []
    input_columns = cfg["input_columns"]
    output_column = cfg["output_column"]

    for (trial, policy), sequence in long_results.groupby(["trial", "method"]):
        split = splits[(int(trial), 30)]
        source = frame.loc[split["source_indices"]]
        test = frame.loc[split["target_test_indices"]]
        acquired_indices: list[int] = []
        feature_scaler = StandardScaler().fit(frame.loc[split["target_pool_indices"], input_columns].to_numpy(float))
        for _, source_row in sequence.sort_values("acquisitions").iterrows():
            k = int(source_row["acquisitions"])
            if k > 0:
                previous = sequence[sequence["acquisitions"] == k - 1].iloc[0]
                acquired_indices.append(int(previous["selected_index"]))
            acquired = frame.loc[acquired_indices]
            x_test = _matrix(test, input_columns)
            y_test = test[output_column].to_numpy(float)
            source_x = _matrix(source, input_columns)
            source_y = source[output_column].to_numpy(float)
            if k == 0:
                fixed = _source_predictions(records, x_test)
                fitted_pooled = _fit_committee(records, source_x, source_y)
                fitted_anchor = _fit_committee(records, source_x, source_y, prior=True, lam=1.0)
                residual_models = {"residual_offset": np.zeros(1), "residual_linear": np.zeros(4)}
                acquired_train = {name: {"mse": np.nan, "r2": np.nan} for name in METHODS}
            else:
                acquired_x = _matrix(acquired, input_columns)
                acquired_y = acquired[output_column].to_numpy(float)
                fixed = _source_predictions(records, x_test)
                fitted_pooled = _fit_committee(records, np.vstack([source_x, acquired_x]), np.concatenate([source_y, acquired_y]))
                fitted_anchor = _fit_committee(records, acquired_x, acquired_y, prior=True, lam=1.0)
                residual_models = {}
                for name, linear in [("residual_offset", False), ("residual_linear", True)]:
                    features = _residual_features(acquired, input_columns, feature_scaler, linear=linear)
                    base = np.mean(_source_predictions(records, acquired_x), axis=0)
                    residual_models[name] = _fit_residual(base, features, acquired_y, alpha=1.0)

                acquired_train = {}
                for name, preds in [("pooled_ols", _predict_fitted(records, fitted_pooled, acquired_x)), ("anchored_ridge", _predict_fitted(records, fitted_anchor, acquired_x))]:
                    acquired_train[name] = _metrics(preds, acquired_y, n_parameters=8)
                for name, linear in [("residual_offset", False), ("residual_linear", True)]:
                    features = _residual_features(acquired, input_columns, feature_scaler, linear=linear)
                    base = np.mean(_source_predictions(records, acquired_x), axis=0)
                    pred = base + features @ residual_models[name]
                    acquired_train[name] = _metrics(pred[None, :], acquired_y, n_parameters=features.shape[1])
                acquired_train["source_fixed"] = _metrics(_source_predictions(records, acquired_x), acquired_y, n_parameters=0)
                target_row = target_only[(target_only.trial == trial) & (target_only.method == policy) & (target_only.acquisitions == k)].iloc[0]
                acquired_train["target_only"] = {"mse": target_row["acquired_train_mse"], "r2": target_row["acquired_train_r2"]}

            test_preds = {
                "source_fixed": fixed,
                "pooled_ols": _predict_fitted(records, fitted_pooled, x_test),
                "anchored_ridge": _predict_fitted(records, fitted_anchor, x_test),
            }
            for name, linear in [("residual_offset", False), ("residual_linear", True)]:
                features = _residual_features(test, input_columns, feature_scaler, linear=linear)
                base = np.mean(_source_predictions(records, x_test), axis=0)
                test_preds[name] = (base + features @ residual_models[name])[None, :]
            target_row = target_only[(target_only.trial == trial) & (target_only.method == policy) & (target_only.acquisitions == k)].iloc[0]
            target_metrics = {"mse": target_row["target_only_mse"], "r2": target_row["target_only_r2"], "rmse": np.sqrt(target_row["target_only_mse"]) if pd.notna(target_row["target_only_mse"]) else np.nan, "mae": np.nan, "adjusted_r2": target_row["target_only_adjusted_r2"]}
            test_metrics = {"source_fixed": _metrics(test_preds["source_fixed"], y_test), "pooled_ols": _metrics(test_preds["pooled_ols"], y_test), "anchored_ridge": _metrics(test_preds["anchored_ridge"], y_test), "residual_offset": _metrics(test_preds["residual_offset"], y_test, n_parameters=1), "residual_linear": _metrics(test_preds["residual_linear"], y_test, n_parameters=4), "target_only": target_metrics}
            for model in METHODS:
                rows.append({"trial": trial, "policy": policy, "acquisitions": k, "model": model, "test_mse": test_metrics[model]["mse"], "test_rmse": test_metrics[model]["rmse"], "test_mae": test_metrics[model]["mae"], "test_r2": test_metrics[model]["r2"], "test_adjusted_r2": test_metrics[model]["adjusted_r2"], "acquired_train_mse": acquired_train[model]["mse"], "acquired_train_r2": acquired_train[model]["r2"]})

    data = pd.DataFrame(rows)
    data.to_csv(output / "adaptation_methods_metrics.csv", index=False)
    summary = data.groupby(["policy", "model", "acquisitions"], as_index=False).mean(numeric_only=True)
    summary.to_csv(output / "adaptation_methods_summary.csv", index=False)
    for metric, ylabel, filename in [("test_mse", "Locked target-test MSE", "31_adaptation_methods_mse.png"), ("test_r2", "Locked target-test R²", "32_adaptation_methods_r2.png"), ("acquired_train_r2", "Acquired-observation R²", "33_adaptation_methods_training_r2.png")]:
        fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
        for ax, policy in zip(axes, POLICY_METHODS):
            part = summary[summary.policy == policy]
            for model in METHODS:
                curve = part[part.model == model].sort_values("acquisitions")
                ax.plot(curve.acquisitions, curve[metric], marker="o", ms=2.5, lw=1.7, color=COLORS[model], label=model)
            ax.set_title(policy); ax.set_xlabel("Acquired target observations"); ax.grid(alpha=.25); ax.set_xlim(0, 30)
        axes[0].set_ylabel(ylabel); axes[-1].legend(fontsize=8, loc="best")
        fig.suptitle(f"Adaptation parameterization comparison: {ylabel}"); fig.tight_layout(); fig.savefig(output / filename, dpi=220, bbox_inches="tight"); plt.close(fig)
    checkpoints = summary[summary.acquisitions.isin([0, 5, 8, 10, 15, 20, 30])].copy()
    checkpoints.to_csv(output / "adaptation_methods_checkpoints.csv", index=False)
    (output / "adaptation_methods_plan.md").write_text("""# Adaptation parameterization comparison\n\nThe same 30 trials, target pools, locked target tests, and stored acquisition sequences are used for every model. `source_fixed` is the pretrained committee. `target_only` is the unconstrained target-only refit. `pooled_ols` refits on source plus acquired target observations. `anchored_ridge` fits target observations while shrinking coefficients toward the source coefficients. `residual_offset` and `residual_linear` retain the source committee and learn a low-dimensional target residual correction.\n\nTraining R² is diagnostic only; locked target-test MSE/R² are the primary outcomes.\n""", encoding="utf-8")
    return {"output": str(output), "rows": len(data)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--source-result", default="output/adaptation_long_horizon/experiment.json")
    parser.add_argument("--output", default="output/adaptation_methods")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(generate(root, args.config, root / args.source_result, root / args.output))


if __name__ == "__main__":
    main()

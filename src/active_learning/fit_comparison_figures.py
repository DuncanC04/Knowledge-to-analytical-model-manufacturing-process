"""Compare source-fit equation quality with holdout and adaptation-fit quality."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..modeling import _extract_function
from ..research import single_axis_split


INPUTS = ["WaterSpeed (m/s)", "PulseEnergy (microJ)", "Frequency (kHz)", "ScanningSpeed (mm/s)"]
ARCHIVE_GLOB = "*_candidates.json"


def _predict(record: dict, frame: pd.DataFrame) -> np.ndarray:
    function = _extract_function(record["model_code"])
    x = tuple(frame[column].to_numpy(float) for column in INPUTS)
    return np.asarray(function(x, *record["parameters"]), dtype=float)


def _metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "mse": float(mean_squared_error(y, prediction)),
        "rmse": float(mean_squared_error(y, prediction) ** .5),
        "mae": float(mean_absolute_error(y, prediction)),
        "r2": float(r2_score(y, prediction)),
    }


def collect_archive_metrics(root: Path, frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    equation_dir = root / "output" / "active_learning" / "equations"
    for path in sorted(equation_dir.glob(ARCHIVE_GLOB)):
        records = json.loads(path.read_text(encoding="utf-8"))
        if not records or not records[0].get("candidate_id", "").startswith(("W-", "MRR-")):
            continue
        stem = path.stem.replace("_candidates", "").rstrip("_")
        if "__" not in stem:
            continue
        output_symbol, axis_token = stem.split("__", 1)
        axis_lookup = {
            "WaterSpeed__m_s": "WaterSpeed (m/s)",
            "PulseEnergy__microJ": "PulseEnergy (microJ)",
            "Frequency__kHz": "Frequency (kHz)",
            "ScanningSpeed__mm_s": "ScanningSpeed (mm/s)",
        }
        axis = axis_lookup.get(axis_token)
        if axis is None:
            continue
        output_column = {"W": "Width (micrometer)", "MRR": "MRR (cubic micrometer per sec)"}.get(output_symbol)
        if output_column is None:
            continue
        split = single_axis_split(frame, axis, holdout_levels=1, validation_fraction=.25, random_state=50)
        train, validation, test = (frame.loc[list(indices)] for indices in (split.train_indices, split.validation_indices, split.test_indices))
        for record in records:
            row = {"archive": path.name, "output": output_symbol, "axis": axis, "candidate_id": record.get("candidate_id"), "complexity": record.get("expression_complexity"), "parameter_count": record.get("parameter_count"), "validation_adjusted_r2": record.get("validation_adjusted_r2")}
            train_metrics = {f"train_{key}": value for key, value in _metrics(train[output_column].to_numpy(float), _predict(record, train)).items()}
            validation_metrics = {f"validation_{key}": value for key, value in _metrics(validation[output_column].to_numpy(float), _predict(record, validation)).items()}
            test_metrics = {f"holdout_{key}": value for key, value in _metrics(test[output_column].to_numpy(float), _predict(record, test)).items()}
            rows.append({**row, **train_metrics, **validation_metrics, **test_metrics})
    return pd.DataFrame(rows)


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    frame = pd.read_excel(root / "data" / "FLIPMM.xlsx")
    archive_metrics = collect_archive_metrics(root, frame)
    if archive_metrics.empty:
        raise RuntimeError("No saved W or MRR equation archives could be evaluated")
    archive_metrics.to_csv(output / "equation_fit_metrics.csv", index=False)

    width = archive_metrics[archive_metrics["output"] == "W"].copy()
    best_width = width.loc[width.groupby("axis")["validation_adjusted_r2"].idxmax()]

    # 1. Source, validation, and holdout MSE for the best equation per axis.
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(best_width)); width_bar = .24
    for i, metric in enumerate(["train_mse", "validation_mse", "holdout_mse"]):
        bars = ax.bar(x + (i - 1) * width_bar, best_width[metric], width_bar, label=metric.replace("_", " ").title())
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, best_width["axis"], rotation=15, ha="right")
    ax.set_ylabel("MSE"); ax.set_title("Channel Width: source-fit error versus holdout error")
    ax.legend(); _save(fig, output / "16_channel_width_mse_train_validation_holdout.png")

    # 2. Training MSE versus new-domain MSE for every saved equation.
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, axis in zip(axes.ravel(), sorted(width["axis"].unique())):
        part = width[width["axis"] == axis]
        ax.scatter(part["train_mse"], part["holdout_mse"], c=part["validation_adjusted_r2"], cmap="viridis", s=50)
        lo = min(part["train_mse"].min(), part["holdout_mse"].min()); hi = max(part["train_mse"].max(), part["holdout_mse"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set(title=axis, xlabel="Source training MSE", ylabel="New-domain holdout MSE", yscale="log", xscale="log")
    fig.suptitle("Channel Width: low source error does not guarantee low new-domain error")
    _save(fig, output / "17_channel_width_source_vs_new_mse.png")

    # 3. Multiple metrics for the best equation at each axis.
    metric_names = ["rmse", "mae", "r2"]
    metric_labels = ["RMSE", "MAE", "R²"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, metric, label in zip(axes, metric_names, metric_labels):
        source = best_width[f"train_{metric}"] if metric != "r2" else best_width["train_r2"]
        validation = best_width[f"validation_{metric}"]
        holdout = best_width[f"holdout_{metric}"]
        x = np.arange(len(best_width)); bw = .25
        ax.bar(x - bw, source, bw, label="source fit")
        ax.bar(x, validation, bw, label="validation")
        ax.bar(x + bw, holdout, bw, label="new-domain holdout")
        ax.set_title(label); ax.set_xticks(x, best_width["axis"], rotation=30, ha="right")
        if metric == "r2": ax.axhline(0, color="black", lw=.8)
    axes[0].legend(fontsize=8)
    fig.suptitle("Channel Width model quality before and after domain shift")
    _save(fig, output / "18_channel_width_metric_comparison.png")

    # 4. Holdout degradation ratio by equation.
    width["holdout_to_train_mse_ratio"] = width["holdout_mse"] / width["train_mse"].clip(lower=1e-12)
    fig, ax = plt.subplots(figsize=(12, 6))
    for axis, group in width.groupby("axis"):
        ax.scatter([axis] * len(group), group["holdout_to_train_mse_ratio"], s=50, alpha=.7, label=axis)
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set_yscale("log"); ax.set_ylabel("Holdout MSE / source training MSE")
    ax.set_title("Channel Width: deterioration from source fit to new-domain evaluation")
    ax.tick_params(axis="x", rotation=20); _save(fig, output / "19_channel_width_mse_degradation.png")

    # 5. MRR adaptation: source-only versus target-refit MSE.
    adaptation_path = root / "output" / "adaptation_ensembles" / "learning_curves.csv"
    adaptation = pd.read_csv(adaptation_path)
    adaptation = adaptation[(adaptation["ensemble"] == "all20") & (adaptation["method"].isin(["random", "maximin", "disagreement", "hybrid"]))]
    adaptation["mse"] = adaptation["rmse"] ** 2
    fig, ax = plt.subplots(figsize=(11, 6))
    for method, group in adaptation.groupby("method"):
        curve = group.groupby("acquisitions")["mse"].mean()
        ax.plot(curve.index, curve.values, marker="o", label=method)
    ax.set(xlabel="Acquired target observations", ylabel="Target-domain MSE", title="MRR target MSE after refitting with new observations")
    ax.legend(); _save(fig, output / "20_mrr_adaptation_mse_curves.png")

    # 6. Relative MSE improvement from source-only to refit.
    checkpoints = adaptation[adaptation["acquisitions"].isin([0, 1, 3, 10])].copy()
    base = checkpoints[checkpoints["acquisitions"] == 0].set_index(["trial", "source_size", "ensemble", "method"])["mse"]
    checkpoints = checkpoints.reset_index(drop=True)
    base_table = checkpoints[checkpoints["acquisitions"] == 0][["trial", "source_size", "ensemble", "method", "mse"]].rename(columns={"mse": "source_mse"})
    checkpoints = checkpoints.merge(base_table, on=["trial", "source_size", "ensemble", "method"], how="left")
    checkpoints["mse_reduction_pct"] = 100 * (1 - checkpoints["mse"] / checkpoints["source_mse"])
    reduced = checkpoints.groupby(["method", "acquisitions"])["mse_reduction_pct"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(11, 6))
    for method, group in reduced.groupby("method"):
        ax.plot(group["acquisitions"], group["mse_reduction_pct"], marker="o", label=method)
    ax.axhline(0, color="black", lw=.8); ax.set(xlabel="Acquired target observations", ylabel="MSE reduction relative to source-only (%)", title="How much does fitting to new data improve MRR?")
    ax.legend(); _save(fig, output / "21_mrr_relative_mse_reduction.png")

    # 7. Parameter drift after refitting with target observations.
    chosen = adaptation[(adaptation["ensemble"] == "all20") & (adaptation["method"] == "disagreement")].copy()
    drift_rows = []
    for (trial, source_size), group in chosen.groupby(["trial", "source_size"]):
        group = group.sort_values("acquisitions")
        reference = ast.literal_eval(group.iloc[0]["parameters"])
        for _, row in group.iterrows():
            current = ast.literal_eval(row["parameters"])
            deltas = []
            for ref, cur in zip(reference, current):
                if len(ref) == len(cur): deltas.extend(np.abs(np.asarray(cur) - np.asarray(ref)))
            drift_rows.append({"trial": trial, "source_size": source_size, "acquisitions": row["acquisitions"], "mean_abs_parameter_change": float(np.mean(deltas)) if deltas else np.nan})
    drift = pd.DataFrame(drift_rows)
    drift.to_csv(output / "mrr_parameter_drift.csv", index=False)
    curve = drift.groupby("acquisitions")["mean_abs_parameter_change"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(curve["acquisitions"], curve["mean"], marker="o")
    ax.fill_between(curve["acquisitions"], curve["mean"] - curve["std"], curve["mean"] + curve["std"], alpha=.2)
    ax.set(xlabel="Acquired target observations", ylabel="Mean absolute coefficient change", title="How the MRR equation committee changes after target refitting")
    _save(fig, output / "22_mrr_parameter_drift.png")

    summary = adaptation.groupby(["method", "acquisitions"])["mse"].agg(["mean", "std"]).reset_index()
    summary.to_csv(output / "mrr_adaptation_mse_summary.csv", index=False)
    plan = """# Fit-comparison figures\n\n16. Channel Width MSE for source training, validation, and new-domain holdout.\n17. Source MSE versus new-domain holdout MSE for every saved equation.\n18. RMSE, MAE, and R² comparison before and after domain shift.\n19. Holdout-to-training MSE deterioration ratio.\n20. MRR target-domain MSE learning curves after refitting with acquired observations.\n21. MRR relative MSE reduction compared with the source-only fit.\n22. MRR coefficient drift as target observations are added.\n\nThe Channel Width figures evaluate saved equations on the same axis-wise splits used during generation. The MRR adaptation figures use the completed all20 committee experiment.\n"""
    (output / "fit_comparison_plan.md").write_text(plan, encoding="utf-8")
    return {"output": str(output), "archive_rows": len(archive_metrics), "figures": sorted(path.name for path in output.glob("*.png"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/presentation_figures/fit_comparisons")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(generate(root, root / args.output))


if __name__ == "__main__":
    main()

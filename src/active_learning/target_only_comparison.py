"""Evaluate target-only refits along previously recorded acquisition sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

from .adaptation import _adjusted_r2, _fit_committee, _matrix, _predict, load_equation_committee
from ..config_loader import load_config, resolve_path


METHODS = ["random", "maximin", "disagreement", "hybrid"]
COLORS = {"random": "#777777", "maximin": "#0072B2", "disagreement": "#D55E00", "hybrid": "#009E73"}


def _ensemble_metrics(records, fitted, x, y, *, count_for_adjusted: int) -> dict:
    try:
        prediction = _predict(records, fitted, x).mean(axis=0)
        mse = float(mean_squared_error(y, prediction))
        result = {"mse": mse, "rmse": float(mse ** .5), "mae": float(mean_absolute_error(y, prediction)), "r2": float(r2_score(y, prediction))}
        adjusted = []
        for params in fitted:
            if params is not None:
                adjusted.append(_adjusted_r2(r2_score(y, prediction), count_for_adjusted, len(params)))
        result["adjusted_r2"] = float(np.nanmean(adjusted)) if adjusted else np.nan
        return result
    except Exception:
        return {"mse": np.nan, "rmse": np.nan, "mae": np.nan, "r2": np.nan, "adjusted_r2": np.nan}


def generate(root: Path, config_path: str, source_result: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(config_path)
    frame = pd.read_excel(resolve_path(cfg, cfg["dataset"]["file"]))
    source_data = json.loads(source_result.read_text(encoding="utf-8"))
    settings = source_data["settings"]
    records = load_equation_committee(resolve_path(cfg, "output/active_learning/equations/MRR__WaterSpeed__m_s__candidates.json"), count=20)
    results = pd.DataFrame(source_data["results"])
    results = results[(results["ensemble"] == "all20") & (results["source_size"] == 30) & results["method"].isin(METHODS)].copy()
    splits = {(row["trial"], row["source_size"]): row for row in source_data["splits"]}
    rows = []
    for (trial, method), sequence in results.groupby(["trial", "method"]):
        split = splits[(int(trial), 30)]
        test = frame.loc[split["target_test_indices"]]
        acquired_indices = []
        for _, source_row in sequence.sort_values("acquisitions").iterrows():
            k = int(source_row["acquisitions"])
            if k > 0:
                previous = sequence[sequence["acquisitions"] == k - 1].iloc[0]
                if pd.notna(previous.get("selected_index")):
                    acquired_indices.append(int(previous["selected_index"]))
            acquired = frame.loc[acquired_indices]
            if len(acquired) == 0:
                rows.append({"trial": trial, "method": method, "acquisitions": k, "n_acquired": 0, "fit_failures": len(records), "target_only_mse": np.nan, "target_only_rmse": np.nan, "target_only_mae": np.nan, "target_only_r2": np.nan, "target_only_adjusted_r2": np.nan, "acquired_train_mse": np.nan, "acquired_train_r2": np.nan, "acquired_train_adjusted_r2": np.nan, "source_plus_target_mse": source_row["mse"], "source_plus_target_r2": source_row["r2"], "source_plus_target_adjusted_r2": source_row["mean_equation_adjusted_r2"]})
                continue
            fitted, _, failures = _fit_committee(records, _matrix(acquired, cfg["input_columns"]), acquired[cfg["output_column"]].to_numpy(float))
            target_metrics = _ensemble_metrics(records, fitted, _matrix(test, cfg["input_columns"]), test[cfg["output_column"]].to_numpy(float), count_for_adjusted=len(test))
            train_metrics = _ensemble_metrics(records, fitted, _matrix(acquired, cfg["input_columns"]), acquired[cfg["output_column"]].to_numpy(float), count_for_adjusted=len(acquired))
            rows.append({"trial": trial, "method": method, "acquisitions": k, "n_acquired": len(acquired), "fit_failures": sum(bool(value) for value in failures), "target_only_mse": target_metrics["mse"], "target_only_rmse": target_metrics["rmse"], "target_only_mae": target_metrics["mae"], "target_only_r2": target_metrics["r2"], "target_only_adjusted_r2": target_metrics["adjusted_r2"], "acquired_train_mse": train_metrics["mse"], "acquired_train_r2": train_metrics["r2"], "acquired_train_adjusted_r2": train_metrics["adjusted_r2"], "source_plus_target_mse": source_row["mse"], "source_plus_target_r2": source_row["r2"], "source_plus_target_adjusted_r2": source_row["mean_equation_adjusted_r2"]})
    output_data = pd.DataFrame(rows)
    output_data.to_csv(output / "target_only_metrics.csv", index=False)
    summary = output_data.groupby(["method", "acquisitions"], as_index=False)[["target_only_mse", "target_only_r2", "target_only_adjusted_r2", "acquired_train_mse", "acquired_train_r2", "source_plus_target_mse", "source_plus_target_r2"]].mean()
    summary.to_csv(output / "target_only_summary.csv", index=False)

    for metric, label, filename in [("target_only_mse", "Locked target-test MSE", "27_target_only_test_mse.png"), ("target_only_r2", "Locked target-test R²", "28_target_only_test_r2.png"), ("acquired_train_mse", "MSE on acquired observations", "29_acquired_training_mse.png"), ("acquired_train_r2", "R² on acquired observations", "30_acquired_training_r2.png")]:
        fig, ax = plt.subplots(figsize=(12, 6))
        for method in METHODS:
            part = output_data[output_data["method"] == method].groupby("acquisitions")[metric].agg(["mean", "std", "count"]).reset_index()
            ci = 1.96 * part["std"].fillna(0) / np.sqrt(part["count"])
            ax.plot(part["acquisitions"], part["mean"], marker="o", ms=3, color=COLORS[method], label=method)
            ax.fill_between(part["acquisitions"], part["mean"] - ci, part["mean"] + ci, color=COLORS[method], alpha=.13)
        ax.set(xlabel="Acquired target observations", ylabel=label, title=f"Target-only refit: {label}", xlim=(0, 30)); ax.set_xticks(range(0, 31, 5)); ax.grid(alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(output / filename, dpi=220, bbox_inches="tight"); plt.close(fig)

    comparison = summary.pivot_table(index=["method", "acquisitions"], values=["target_only_mse", "source_plus_target_mse", "target_only_r2", "source_plus_target_r2"])
    comparison.to_csv(output / "target_only_vs_source_plus_target.csv")
    (output / "target_only_plan.md").write_text("""# Target-only refit comparison\n\nThe existing acquisition sequences are reused so the comparison remains label-blind and paired. At each acquisition count, the equations are refit using only the acquired target observations. The target-only model is evaluated both on the acquired observations and on the locked target test set. Missing early values indicate that the nonlinear equation could not be fit reliably with the available number of observations.\n\nThe source-plus-target columns provide the original adaptation baseline.\n""", encoding="utf-8")
    return {"output": str(output), "rows": len(output_data), "fit_failures": int(output_data["fit_failures"].sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--source-result", default="output/adaptation_long_horizon/experiment.json")
    parser.add_argument("--output", default="output/adaptation_target_only")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(generate(root, args.config, root / args.source_result, root / args.output))


if __name__ == "__main__":
    main()

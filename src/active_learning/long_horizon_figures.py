"""Plot 0-30 acquisition metrics from the long-horizon adaptation run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHODS = ["random", "maximin", "disagreement", "hybrid"]
COLORS = {"random": "#777777", "maximin": "#0072B2", "disagreement": "#D55E00", "hybrid": "#009E73"}


def save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def curve_frame(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    grouped = data.groupby(["method", "acquisitions"])[metric].agg(["mean", "std", "count"]).reset_index()
    grouped["ci95"] = 1.96 * grouped["std"].fillna(0) / np.sqrt(grouped["count"])
    return grouped


def plot_metric(data: pd.DataFrame, metric: str, ylabel: str, title: str, path: Path) -> None:
    summary = curve_frame(data, metric)
    fig, ax = plt.subplots(figsize=(12, 6))
    for method in METHODS:
        part = summary[summary["method"] == method].sort_values("acquisitions")
        ax.plot(part["acquisitions"], part["mean"], marker="o", ms=3, color=COLORS[method], label=method)
        ax.fill_between(part["acquisitions"], part["mean"] - part["ci95"], part["mean"] + part["ci95"], color=COLORS[method], alpha=.13)
    ax.set(xlabel="Acquired target observations", ylabel=ylabel, title=title, xlim=(0, 30))
    ax.set_xticks(range(0, 31, 5)); ax.grid(alpha=.25); ax.legend()
    save(fig, path)


def generate(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(root / "output" / "adaptation_long_horizon" / "learning_curves.csv")
    data = data[(data["ensemble"] == "all20") & (data["source_size"] == 30) & data["method"].isin(METHODS)].copy()
    if data.empty:
        raise RuntimeError("No all20/source-size-30 long-horizon results found")
    plot_metric(data, "mse", "Target-domain MSE", "MRR adaptation over 0–30 acquired target observations", output / "23_mrr_mse_0_30.png")
    plot_metric(data, "mean_equation_adjusted_r2", "Mean equation adjusted R²", "Equation adjusted R² on the locked target test set", output / "24_mrr_adjusted_r2_0_30.png")
    plot_metric(data, "rmse", "Target-domain RMSE", "MRR target RMSE over 0–30 acquisitions", output / "25_mrr_rmse_0_30.png")
    plot_metric(data, "mae", "Target-domain MAE", "MRR target MAE over 0–30 acquisitions", output / "26_mrr_mae_0_30.png")

    checkpoints = data[data["acquisitions"].isin([0, 1, 3, 5, 10, 20, 30])]
    checkpoint_summary = checkpoints.groupby(["method", "acquisitions"])[["mse", "rmse", "mae", "r2", "mean_equation_adjusted_r2"]].agg(["mean", "std"]).reset_index()
    checkpoint_summary.to_csv(output / "long_horizon_checkpoints.csv", index=False)
    means = data.groupby(["method", "acquisitions"])["mse"].mean().unstack("method")
    means["winner"] = means[METHODS].idxmin(axis=1)
    means.to_csv(output / "mse_winners_by_acquisition.csv")
    plan = """# Long-horizon acquisition figures\n\n23. Target-domain MSE from 0 to 30 acquisitions, with 95% confidence bands across 30 trials.\n24. Mean equation-level adjusted R² on the locked target test set from 0 to 30 acquisitions.\n25. Target-domain RMSE over the same acquisition horizon.\n26. Target-domain MAE over the same acquisition horizon.\n\nAll curves use the fixed all-20 MRR committee, source n=30, identical trial splits, and sequential refitting after every acquired observation. Adjusted R² is calculated separately for each valid equation on the locked target test set and then averaged across the committee.\n"""
    (output / "long_horizon_plan.md").write_text(plan, encoding="utf-8")
    return {"output": str(output), "rows": len(data), "figures": sorted(path.name for path in output.glob("*.png"))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/presentation_figures/long_horizon")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(generate(root, root / args.output))


if __name__ == "__main__":
    main()

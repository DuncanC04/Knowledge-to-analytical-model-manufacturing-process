"""Generate slide-ready figures from saved FLIPMM equation archives."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

from ..modeling import _extract_function
from ..research import single_axis_split


INPUTS = [
    "WaterSpeed (m/s)",
    "PulseEnergy (microJ)",
    "Frequency (kHz)",
    "ScanningSpeed (mm/s)",
]
W_COL = "Width (micrometer)"
OUTPUTS = {
    "Width": W_COL,
    "Depth": "Depth (micrometer)",
    "MRR": "MRR (cubic micrometer per sec)",
    "HAZ": "HAZ (micrometer)",
}
ARCHIVE_NAMES = {
    "WaterSpeed (m/s)": "W__WaterSpeed__m_s__candidates.json",
    "PulseEnergy (microJ)": "W__PulseEnergy__microJ__candidates.json",
    "Frequency (kHz)": "W__Frequency__kHz__candidates.json",
    "ScanningSpeed (mm/s)": "W__ScanningSpeed__mm_s__candidates.json",
}


def _prediction(record: dict, frame: pd.DataFrame) -> np.ndarray:
    function = _extract_function(record["model_code"])
    x = tuple(frame[column].to_numpy(float) for column in INPUTS)
    return np.asarray(function(x, *record["parameters"]), dtype=float)


def _load_width_tasks(root: Path, frame: pd.DataFrame) -> dict:
    tasks = {}
    for axis, filename in ARCHIVE_NAMES.items():
        path = root / "output" / "active_learning" / "equations" / filename
        if not path.exists():
            continue
        records = json.loads(path.read_text(encoding="utf-8"))
        split = single_axis_split(frame, axis, holdout_levels=1, validation_fraction=0.25, random_state=50)
        validation = frame.loc[list(split.validation_indices)]
        test = frame.loc[list(split.test_indices)]
        ranked = sorted(records, key=lambda item: item.get("validation_adjusted_r2", -np.inf), reverse=True)
        tasks[axis] = {"records": records, "ranked": ranked, "split": split, "validation": validation, "test": test}
    return tasks


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.grid": True, "font.size": 11, "figure.dpi": 120})
    frame = pd.read_excel(root / "data" / "FLIPMM.xlsx")
    tasks = _load_width_tasks(root, frame)
    if not tasks:
        raise FileNotFoundError("No Channel Width archives were found")
    metrics = []

    # 1. Experimental design and measured Channel Width.
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, column in zip(axes.ravel(), INPUTS):
        ax.scatter(frame[column], frame[W_COL], c=frame["WaterSpeed (m/s)"], cmap="viridis", s=28, alpha=.75)
        ax.set(xlabel=column, ylabel="Channel Width (micrometer)")
    fig.suptitle("Channel Width across the FLIPMM design space")
    _save(fig, output / "01_channel_width_design_space.png")

    # 2. Best-equation parity plots for each holdout axis.
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, axis in zip(axes.ravel(), INPUTS):
        if axis not in tasks:
            ax.set_visible(False); continue
        task = tasks[axis]; best = task["ranked"][0]
        val, test = task["validation"], task["test"]
        yp_val, yp_test = _prediction(best, val), _prediction(best, test)
        lo = min(val[W_COL].min(), test[W_COL].min(), yp_val.min(), yp_test.min())
        hi = max(val[W_COL].max(), test[W_COL].max(), yp_val.max(), yp_test.max())
        ax.scatter(val[W_COL], yp_val, label="validation", s=26)
        ax.scatter(test[W_COL], yp_test, label="holdout test", s=34, marker="D")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        rmse = mean_squared_error(test[W_COL], yp_test) ** .5
        metrics.append({"figure": 2, "axis": axis, "best_test_rmse": rmse, "best_test_r2": r2_score(test[W_COL], yp_test)})
        ax.set(title=axis, xlabel="Measured width", ylabel="Predicted width")
        ax.legend(fontsize=9)
    fig.suptitle("Best saved Channel Width equation: parity by holdout axis")
    _save(fig, output / "02_channel_width_parity_by_axis.png")

    # 3. Holdout-axis accuracy comparison.
    rows = []
    for axis, task in tasks.items():
        for committee_size in [1, 3, 5, 9, 20]:
            records = task["ranked"][:committee_size]
            pred = np.mean([_prediction(record, task["test"]) for record in records], axis=0)
            rows.append({"axis": axis, "committee_size": committee_size, "rmse": mean_squared_error(task["test"][W_COL], pred) ** .5})
    committee_metrics = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(11, 6))
    for axis, group in committee_metrics.groupby("axis"):
        ax.plot(group["committee_size"], group["rmse"], marker="o", label=axis)
    ax.legend()
    ax.set(xlabel="Number of equations in accuracy-ranked committee", ylabel="Holdout RMSE", title="Does a larger Channel Width committee improve extrapolation?")
    _save(fig, output / "03_channel_width_committee_size.png")

    # 4. Mean prediction and committee disagreement along each holdout axis.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, axis in zip(axes.ravel(), INPUTS):
        if axis not in tasks:
            ax.set_visible(False); continue
        task = tasks[axis]; ordered = frame.sort_values(axis)
        preds = np.array([_prediction(record, ordered) for record in task["records"]])
        mean, spread = preds.mean(axis=0), preds.std(axis=0)
        is_test = ordered.index.isin(task["split"].test_indices)
        ax.scatter(ordered[axis], mean, c=np.where(is_test, "tab:red", "tab:blue"), s=22, alpha=.65)
        order = np.argsort(ordered[axis].to_numpy())
        ax.fill_between(ordered[axis].to_numpy()[order], (mean - spread)[order], (mean + spread)[order], color="tab:orange", alpha=.2, label="committee ±1 SD")
        ax.set(title=axis, xlabel="Holdout-axis value", ylabel="Predicted Channel Width")
        ax.legend(fontsize=9)
    fig.suptitle("Channel Width committee mean and disagreement across the input domain")
    _save(fig, output / "04_channel_width_disagreement_by_axis.png")

    # 5. Two-dimensional disagreement map at the WaterSpeed target boundary.
    task = tasks.get("WaterSpeed (m/s)")
    if task is not None:
        subset = frame[np.isclose(frame["WaterSpeed (m/s)"], 8.0)].copy()
        subset = subset[np.isclose(subset["ScanningSpeed (mm/s)"], 5.0, atol=2.0)]
        if subset.empty:
            subset = frame[np.isclose(frame["WaterSpeed (m/s)"], 8.0)].copy()
        pred = np.array([_prediction(record, subset) for record in task["records"]])
        subset["disagreement"] = pred.std(axis=0)
        pivot = subset.pivot_table(index="Frequency (kHz)", columns="PulseEnergy (microJ)", values="disagreement", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(10, 7))
        image = ax.imshow(pivot.to_numpy(), cmap="magma", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), labels=[f"{v:g}" for v in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), labels=[f"{v:g}" for v in pivot.index])
        for row in range(pivot.shape[0]):
            for col in range(pivot.shape[1]):
                value = pivot.iloc[row, col]
                if np.isfinite(value):
                    ax.text(col, row, f"{value:.2f}", ha="center", va="center", color="white")
        fig.colorbar(image, ax=ax, label="Prediction SD")
        ax.set(title="Channel Width disagreement at the water-speed target boundary", xlabel="Pulse Energy (microJ)", ylabel="Frequency (kHz)")
        _save(fig, output / "05_channel_width_disagreement_heatmap.png")

    # 6. Disagreement versus realized holdout error.
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, axis in zip(axes.ravel(), INPUTS):
        if axis not in tasks:
            ax.set_visible(False); continue
        task = tasks[axis]; test = task["test"]
        pred = np.array([_prediction(record, test) for record in task["records"]])
        disagreement = pred.std(axis=0); error = np.abs(pred.mean(axis=0) - test[W_COL].to_numpy(float))
        ax.scatter(disagreement, error, c=test[axis], cmap="viridis", s=38)
        ax.set(title=axis, xlabel="Committee disagreement", ylabel="Absolute holdout error")
        rho = pd.Series(disagreement).corr(pd.Series(error), method="spearman")
        ax.text(.04, .94, f"Spearman ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=11, bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
    fig.suptitle("Does Channel Width disagreement identify extrapolation error?")
    _save(fig, output / "06_channel_width_disagreement_vs_error.png")

    # 7. Top disagreement holdout locations.
    task = tasks.get("WaterSpeed (m/s)")
    if task is not None:
        test = task["test"].copy(); pred = np.array([_prediction(record, test) for record in task["records"]])
        test["disagreement"] = pred.std(axis=0)
        top = test.nlargest(12, "disagreement")
        fig, ax = plt.subplots(figsize=(11, 7))
        ax.scatter(test["PulseEnergy (microJ)"], test["Frequency (kHz)"], c="lightgray", s=60, label="holdout test")
        points = ax.scatter(top["PulseEnergy (microJ)"], top["Frequency (kHz)"], c=top["disagreement"], cmap="magma", s=110, edgecolor="black", label="top disagreement")
        for _, row in top.iterrows():
            ax.annotate(f"{row['disagreement']:.1f}", (row["PulseEnergy (microJ)"], row["Frequency (kHz)"]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set(title="Where the Channel Width committee disagrees most at WaterSpeed = 8 m/s", xlabel="Pulse Energy (microJ)", ylabel="Frequency (kHz)")
        fig.colorbar(points, ax=ax, label="Prediction SD")
        _save(fig, output / "07_channel_width_top_disagreement_locations.png")

    # 8. Accuracy versus equation complexity.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, axis in zip(axes.ravel(), INPUTS):
        if axis not in tasks:
            ax.set_visible(False); continue
        task = tasks[axis]; rows = []
        for record in task["records"]:
            rows.append({"complexity": record.get("expression_complexity", np.nan), "adjusted_r2": record.get("validation_adjusted_r2", np.nan), "validation_rmse": record.get("validation_mse", np.nan) ** .5})
        q = pd.DataFrame(rows)
        sizes = 35 + 80 * (q["validation_rmse"] - q["validation_rmse"].min()) / max(q["validation_rmse"].max() - q["validation_rmse"].min(), 1e-12)
        ax.scatter(q["complexity"], q["adjusted_r2"], s=sizes, c=q["validation_rmse"], cmap="viridis")
        ax.set(title=axis, xlabel="Expression complexity", ylabel="Validation adjusted R²")
    fig.suptitle("Channel Width equation quality versus structural complexity")
    _save(fig, output / "08_channel_width_quality_complexity.png")

    # 9. Cross-output correlation comparison.
    corr = frame[list(OUTPUTS.values())].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), labels=[str(v) for v in corr.columns], rotation=35, ha="right")
    ax.set_yticks(range(len(corr.index)), labels=[str(v) for v in corr.index])
    for row in range(corr.shape[0]):
        for col in range(corr.shape[1]):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center")
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set(title="Relationships among measured FLIPMM outputs")
    _save(fig, output / "09_cross_output_correlation.png")

    # 10. Response behavior across water-speed domains.
    long = frame.melt(id_vars=["WaterSpeed (m/s)"], value_vars=list(OUTPUTS.values()), var_name="output", value_name="value")
    rename = {value: key for key, value in OUTPUTS.items()}; long["output"] = long["output"].map(rename)
    fig, ax = plt.subplots(figsize=(12, 7))
    output_names = list(OUTPUTS)
    speed_levels = sorted(long["WaterSpeed (m/s)"].unique())
    offsets = np.linspace(-.3, .3, len(speed_levels))
    for output_index, output_name in enumerate(output_names):
        for offset, speed in zip(offsets, speed_levels):
            values = long[(long["output"] == output_name) & (long["WaterSpeed (m/s)"] == speed)]["value"]
            ax.boxplot(values, positions=[output_index + 1 + offset], widths=.14, patch_artist=True, boxprops={"facecolor": plt.cm.viridis(speed_levels.index(speed) / max(len(speed_levels) - 1, 1)), "alpha": .75}, medianprops={"color": "black"})
    ax.set_xticks(range(1, len(output_names) + 1), labels=output_names)
    ax.legend(handles=[plt.Line2D([0], [0], color=plt.cm.viridis(i / max(len(speed_levels) - 1, 1)), lw=8, label=f"{speed:g} m/s") for i, speed in enumerate(speed_levels)], title="Water speed")
    ax.set(title="Measured response distributions across water-speed levels", xlabel="Response", ylabel="Measured value")
    _save(fig, output / "10_cross_output_water_speed_comparison.png")

    committee_metrics.to_csv(output / "committee_size_metrics.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "slide_metrics.csv", index=False)
    plan = """# Slide-worthy figure package\n\n1. **Channel Width design space** — shows the measured response across all four input variables and establishes coverage.\n2. **Channel Width parity by holdout axis** — compares the best saved equation on validation and extrapolative holdout observations.\n3. **Committee size comparison** — tests whether adding lower-ranked equations improves or harms holdout prediction.\n4. **Mean and disagreement by axis** — shows where the fixed Channel Width committee spreads apart.\n5. **2D disagreement heatmap** — identifies high-disagreement regions at the water-speed target boundary.\n6. **Disagreement versus realized error** — tests whether disagreement is a useful error-ranking signal.\n7. **Top disagreement locations** — translates disagreement into concrete experimental conditions.\n8. **Equation quality versus complexity** — shows the accuracy/complexity tradeoff across generated equations.\n9. **Cross-output correlation** — compact comparison of Width, Depth, MRR, and HAZ.\n10. **Water-speed response comparison** — shows how all measured responses change across the domain shift.\n\nThe saved equation archives are fixed model outputs; no new generation is performed by this plotting script. Holdout labels are used for evaluation figures, not for disagreement calculations.\n"""
    (output / "slide_figure_plan.md").write_text(plan, encoding="utf-8")
    return {"figures": sorted(path.name for path in output.glob("*.png")), "tasks": list(tasks), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/presentation_figures")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(json.dumps(generate(root, root / args.output), indent=2))


if __name__ == "__main__":
    main()

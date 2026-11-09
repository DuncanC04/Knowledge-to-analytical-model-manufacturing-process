"""Generate slide-ready acquisition-strategy comparisons from the completed study."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METHOD_ORDER = ["random", "maximin", "disagreement", "hybrid"]
LABELS = {
    "random": "Random",
    "maximin": "Maximin",
    "disagreement": "Disagreement",
    "hybrid": "Hybrid: disagreement + maximin",
    "diversity_disagreement": "Hybrid: disagreement + maximin",
}
COLORS = {"random": "#777777", "maximin": "#0072B2", "disagreement": "#D55E00", "hybrid": "#009E73"}


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(root / "output" / "disagreement_study" / "results.csv")
    sequential = results[results["experiment"] == "sequential"].copy()
    sequential["method"] = sequential["method"].replace({"diversity_disagreement": "hybrid"})
    sequential = sequential[sequential["method"].isin(METHOD_ORDER)]
    summary = sequential.groupby(["shift", "method", "acquisitions"], as_index=False)["rmse"].agg(["mean", "std"]).reset_index()

    # 11. Learning curves with one clearly defined hybrid.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=False)
    for ax, shift in zip(axes.ravel(), sorted(summary["shift"].unique())):
        part = summary[summary["shift"] == shift]
        for method in METHOD_ORDER:
            curve = part[part["method"] == method].sort_values("acquisitions")
            ax.plot(curve["acquisitions"], curve["mean"], marker="o", color=COLORS[method], label=LABELS[method])
        ax.set(title=shift, xlabel="Acquired target observations", ylabel="Mean target RMSE")
        ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("Which acquisition strategy adapts the MRR model fastest?")
    _save(fig, output / "11_strategy_learning_curves.png")

    # 12. Mean winner map.
    pivot = summary.pivot_table(index=["shift", "acquisitions"], columns="method", values="mean")
    winner = pivot.idxmin(axis=1).unstack("acquisitions").reindex(columns=range(6))
    code = {method: index for index, method in enumerate(METHOD_ORDER)}
    image = winner.replace(code).to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(13, 5))
    cmap = plt.matplotlib.colors.ListedColormap([COLORS[m] for m in METHOD_ORDER])
    ax.imshow(image, aspect="auto", cmap=cmap, vmin=-.5, vmax=len(METHOD_ORDER)-.5)
    ax.set_xticks(range(6), labels=[str(k) for k in range(6)])
    ax.set_yticks(range(len(winner.index)), labels=list(winner.index))
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            method = winner.iloc[row, col]
            ax.text(col, row, LABELS[method].replace("Hybrid: disagreement + maximin", "Hybrid"), ha="center", va="center", fontsize=8, color="white")
    ax.set(xlabel="Acquisition count", ylabel="Target shift", title="Mean-RMSE winner by target shift and acquisition count")
    _save(fig, output / "12_strategy_winner_map.png")

    # 13. Trial-level win rates for disagreement.
    piv = sequential.pivot_table(index=["shift", "trial", "acquisitions"], columns="method", values="rmse")
    rows = []
    for (shift, acquisitions), group in piv.groupby(level=[0, 2]):
        for baseline in ["random", "maximin", "hybrid"]:
            rows.append({"shift": shift, "acquisitions": acquisitions, "baseline": baseline, "win_rate": float((group["disagreement"] < group[baseline]).mean())})
    win_rates = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    for ax, shift in zip(axes.ravel(), sorted(win_rates["shift"].unique())):
        part = win_rates[win_rates["shift"] == shift]
        for baseline in ["random", "maximin", "hybrid"]:
            curve = part[part["baseline"] == baseline].sort_values("acquisitions")
            ax.plot(curve["acquisitions"], curve["win_rate"], marker="o", label=f"Disagreement vs {LABELS[baseline]}")
        ax.axhline(.5, color="black", ls="--", lw=1)
        ax.set(title=shift, xlabel="Acquisition count", ylabel="Disagreement win rate")
        ax.set_ylim(0, 1); ax.grid(alpha=.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("How often does disagreement win on the same trial split?")
    _save(fig, output / "13_disagreement_trial_win_rates.png")

    # 14. Number of scenarios won by each method.
    counts = summary.loc[summary.groupby(["shift", "acquisitions"])["mean"].idxmin(), "method"].value_counts().reindex(METHOD_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar([LABELS[m] for m in METHOD_ORDER], counts.values, color=[COLORS[m] for m in METHOD_ORDER])
    ax.bar_label(bars)
    ax.set(title="Count of shift/acquisition scenarios with the lowest mean RMSE", ylabel="Number of scenarios")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, output / "14_strategy_scenario_win_counts.png")

    # 15. Batch comparison, with only one hybrid label.
    batch = results[results["experiment"] == "batch"].copy()
    batch["method"] = batch["method"].replace({"diversity_disagreement": "hybrid"})
    batch = batch[batch["method"].isin(METHOD_ORDER)]
    batch_summary = batch.groupby(["shift", "method"], as_index=False)["rmse"].mean()
    shifts = sorted(batch_summary["shift"].unique())
    x = np.arange(len(shifts)); width = .18
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, method in enumerate(METHOD_ORDER):
        vals = batch_summary[batch_summary["method"] == method].set_index("shift")["rmse"].reindex(shifts)
        ax.bar(x + (index - 1.5) * width, vals, width, label=LABELS[method], color=COLORS[method])
    ax.set_xticks(x, shifts, rotation=15, ha="right")
    ax.set(ylabel="RMSE after 10-point batch", title="Batch adaptation: one disagreement-plus-maximin hybrid")
    ax.legend(fontsize=9)
    _save(fig, output / "15_batch_strategy_comparison.png")

    summary.to_csv(output / "strategy_rmse_summary.csv", index=False)
    win_rates.to_csv(output / "disagreement_win_rates.csv", index=False)
    batch_summary.to_csv(output / "batch_strategy_summary.csv", index=False)
    scenario_table = pivot.copy()
    scenario_table["winner"] = pivot.idxmin(axis=1)
    scenario_table.to_csv(output / "strategy_winner_table.csv")
    plan = """# Strategy comparison figures\n\nThese figures use the completed MRR source-to-target adaptation study. The comparison contains exactly one hybrid: normalized model disagreement combined with maximin coverage. Random and maximin are conventional baselines; disagreement is the pure committee-spread strategy.\n\n11. Learning curves show average RMSE over acquisition count.\n12. Winner map identifies the lowest mean RMSE in every shift/acquisition scenario.\n13. Win-rate curves show trial-level consistency, not only mean performance.\n14. Scenario win counts summarize which strategy most often has the lowest mean RMSE.\n15. Batch comparison evaluates the same four strategy labels after ten selected observations.\n\nThe Channel Width equation archives are available, but a separate Channel Width adaptation experiment has not yet been run; these strategy plots should therefore be labeled MRR results.\n"""
    (output / "strategy_comparison_plan.md").write_text(plan, encoding="utf-8")
    return {"figures": sorted(path.name for path in output.glob("*.png")), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="output/presentation_figures/strategy_comparisons")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    print(generate(root, root / args.output))


if __name__ == "__main__":
    main()

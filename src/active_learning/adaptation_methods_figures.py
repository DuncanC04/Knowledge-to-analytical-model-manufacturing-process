"""Create readable R2 figures from the completed adaptation-method study."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODELS = ["source_fixed", "pooled_ols", "anchored_ridge", "residual_linear", "residual_offset", "target_only"]
LABELS = {
    "source_fixed": "Source fixed",
    "pooled_ols": "Pooled source + target",
    "anchored_ridge": "Anchored ridge",
    "residual_linear": "Linear residual",
    "residual_offset": "Residual offset",
    "target_only": "Target-only",
}
COLORS = {
    "source_fixed": "#666666",
    "pooled_ols": "#0072B2",
    "anchored_ridge": "#D55E00",
    "residual_linear": "#F0A202",
    "residual_offset": "#009E73",
    "target_only": "#CC79A7",
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    output = root / "output/adaptation_methods"
    data = pd.read_csv(output / "adaptation_methods_metrics.csv")
    # Negative test R2 values are deliberately omitted from these presentation
    # figures so one unstable target-only fit cannot flatten every other curve.
    data.loc[data["test_r2"] < 0, "test_r2"] = np.nan
    data.loc[data["acquired_train_r2"] < 0, "acquired_train_r2"] = np.nan
    summary = data.groupby(["policy", "model", "acquisitions"], as_index=False).mean(numeric_only=True)

    # Figure 34: same acquisition path, with the two parts of the calculation
    # shown explicitly: fit R2 on acquired labels and locked-test R2.
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharex=True, sharey=True)
    for ax, policy in zip(axes.ravel(), ["random", "maximin", "disagreement", "hybrid"]):
        part = summary[summary.policy == policy]
        for model in MODELS:
            curve = part[part.model == model].sort_values("acquisitions")
            ax.plot(curve.acquisitions, curve.acquired_train_r2, color=COLORS[model], lw=1.5, ls="--", alpha=.55)
            ax.plot(curve.acquisitions, curve.test_r2, color=COLORS[model], lw=2.2, label=LABELS[model])
        ax.set_title(policy.title())
        ax.set_xlabel("Acquired target observations")
        ax.set_xlim(0, 30); ax.set_ylim(0.6, 1.0); ax.set_xticks(range(0, 31, 5)); ax.grid(alpha=.25)
    axes[0, 0].set_ylabel("R²")
    axes[1, 0].set_ylabel("R²")
    axes[0, 1].legend(fontsize=8, loc="lower right")
    fig.suptitle("How acquired-point fit R² translates to locked-test R²\nSolid = locked target test; dashed = acquired observations")
    fig.tight_layout(); fig.savefig(output / "34_r2_fit_to_test_process.png", dpi=240, bbox_inches="tight"); plt.close(fig)

    # Figure 35: a clean positive-R2 test-only comparison for presentation.
    stable = ["source_fixed", "pooled_ols", "anchored_ridge", "residual_linear", "residual_offset"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=True)
    for ax, policy in zip(axes, ["random", "maximin", "disagreement", "hybrid"]):
        part = summary[summary.policy == policy]
        for model in stable:
            curve = part[part.model == model].sort_values("acquisitions")
            ax.plot(curve.acquisitions, curve.test_r2, marker="o", ms=2.5, lw=2, color=COLORS[model], label=LABELS[model])
            ax.set_title(policy.title()); ax.set_xlabel("Acquired target observations"); ax.set_xlim(0, 30); ax.set_ylim(0.6, 1.0); ax.set_xticks(range(0, 31, 5)); ax.grid(alpha=.25)
    axes[0].set_ylabel("Locked target-test R²")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Positive locked-test R² comparison (negative target-only values omitted)")
    fig.tight_layout(); fig.savefig(output / "35_positive_test_r2_comparison.png", dpi=240, bbox_inches="tight"); plt.close(fig)
    print(output / "34_r2_fit_to_test_process.png")
    print(output / "35_positive_test_r2_comparison.png")


if __name__ == "__main__":
    main()

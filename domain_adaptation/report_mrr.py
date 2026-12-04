"""Build tables and plots from the completed MRR benchmark and refinement runs."""

from collections import defaultdict
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent
LABELS = {
    "gp_uncertainty": "GP uncertainty",
    "coefficient_disagreement": "Coefficient disagreement",
    "refinement_disagreement": "Refinement disagreement",
    "random": "Random",
    "gpr": "Gaussian process",
    "analytical_coefficient_best": "Best coefficient-only equation",
    "analytical_coefficient_ensemble": "Coefficient-only ensemble",
    "analytical_refinement_best": "Best refined equation",
    "analytical_refinement_ensemble": "Refined ensemble",
}
COLORS = {
    "gp_uncertainty": "#2066a8",
    "coefficient_disagreement": "#ae4e13",
    "refinement_disagreement": "#237c68",
    "random": "#686480",
}
SCENARIOS = {"P-interpolation": "Interpolation", "P-extrapolation": "Extrapolation"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def curves(result, acquisition):
    grouped = defaultdict(list)
    for row in result["metrics"]:
        grouped[row["prediction_method"]].append(row)
    for predictor, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: row["iteration"])
        if [row["iteration"] for row in ordered] != list(range(11)):
            raise ValueError(f"Incomplete learning curve: {acquisition}, {predictor}")
        yield result["scenario"], acquisition, predictor, ordered


def table_row(curve, **fields):
    scenario, acquisition, predictor, rows = curve
    y = [row["rmse_target"] for row in rows]
    return {
        "scenario": SCENARIOS[scenario],
        **fields,
        "acquisition": LABELS[acquisition],
        "predictor": LABELS[predictor],
        **{f"target_rmse_{i}": y[i] for i in (0, 1, 3, 5, 10)},
        "target_rmse_aulc_0_3": sum((a + b) / 2 for a, b in zip(y[:3], y[1:4])),
        "target_rmse_aulc_0_10": sum((a + b) / 2 for a, b in zip(y, y[1:])),
        "target_r2_10": rows[-1]["r2_target"],
        "source_rmse_10": rows[-1]["rmse_source"],
        "source_r2_10": rows[-1]["r2_source"],
    }


def figure(data, predictors, methods, title, note, *, bands=None, last_iteration=10):
    fig, axes = plt.subplots(2, len(predictors), figsize=(4.1 * len(predictors), 6.5),
                             squeeze=False, sharex=True, layout="constrained")
    fig.suptitle(title, fontweight="bold", fontsize=16)
    for row, (scenario, label) in enumerate(SCENARIOS.items()):
        for col, predictor in enumerate(predictors):
            ax = axes[row, col]
            for method in methods:
                iterations = range(last_iteration + 1)
                records = data[scenario, method, predictor][:last_iteration + 1]
                ax.plot(iterations, [r["rmse_target"] for r in records],
                        color=COLORS[method], marker="o", markersize=2.7, label=LABELS[method])
                if bands is not None:
                    lower, upper = bands[scenario, method, predictor]
                    ax.fill_between(iterations, lower[:last_iteration + 1], upper[:last_iteration + 1],
                                    color=COLORS[method], alpha=0.13)
            ax.set_title(f"{label} · {LABELS[predictor]}", fontsize=10)
            ax.grid(axis="y", alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xticks([0, 1, 3, 5, 10] if last_iteration == 10 else list(range(last_iteration + 1)))
            if col == 0:
                ax.set_ylabel("Target MRR RMSE (µm³/s)")
            if row == 1:
                ax.set_xlabel("Acquired observations")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(methods),
               frameon=False, title=note)
    return fig


def main():
    output = ROOT / "figures" / "mrr_current"
    output.mkdir(parents=True, exist_ok=True)
    benchmark = ROOT / "results" / "coefficient_study"
    manifest = load(benchmark / "coefficient_benchmark_ordinary_summary.json")
    benchmark_data = defaultdict(dict)
    benchmark_rows = []
    for entry in manifest["trajectories"]:
        size = entry["initial_fitting_size"]
        result = load(benchmark / "trajectories" / f"{entry['run_id']}.json")
        for curve in curves(result, entry["acquisition_method"]):
            scenario, acquisition, predictor, rows = curve
            benchmark_data[size][scenario, acquisition, predictor] = rows
            benchmark_rows.append(table_row(
                curve, initial_fitting_size=size, coverage_seed=entry["coverage_seed"],
                random_acquisition_seed=entry["random_acquisition_seed"],
            ))
    refinement_data = {}
    refinement_rows = []
    for path in sorted((ROOT / "results" / "mrr_pilot_live_legacy_ordinary").glob("P-*.json")):
        result = load(path)
        if (result["acquisition_method"] == "coefficient_disagreement"
                and result.get("acquisition_policy_version") != 2):
            raise ValueError("Refinement comparison requires corrected coefficient trajectories")
        for curve in curves(result, result["acquisition_method"]):
            scenario, acquisition, predictor, rows = curve
            if not predictor.startswith("analytical_refinement_"):
                continue
            refinement_data[scenario, acquisition, predictor] = rows
            refinement_rows.append(table_row(curve, initial_fitting_size=25))
    pd.DataFrame(benchmark_rows).to_csv(output / "coefficient_benchmark.csv", index=False)
    pd.DataFrame(refinement_rows).to_csv(output / "refinement_comparison.csv", index=False)

    coefficient_predictors = ("gpr", "analytical_coefficient_best",
                              "analytical_coefficient_ensemble")
    pages = [
        (f"coefficient_n{size}", figure(
            data, coefficient_predictors,
            ("gp_uncertainty", "coefficient_disagreement", "random"),
            f"MRR coefficient benchmark · {size} source observations",
            "One trajectory per method and split",
        ))
        for size, data in sorted(benchmark_data.items())
    ]
    pages.append(("structural_refinement", figure(
        refinement_data, ("analytical_refinement_best", "analytical_refinement_ensemble"),
        ("gp_uncertainty", "coefficient_disagreement", "refinement_disagreement"),
        "MRR structural refinement · 25 source observations",
        "Ordinary least squares · all three methods refine after each acquisition",
    )))
    with PdfPages(output / "mrr_learning_curves.pdf") as pdf:
        for name, fig in pages:
            fig.savefig(output / f"{name}.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {len(benchmark_rows)} benchmark rows, {len(refinement_rows)} refinement rows, "
          f"and {len(pages)} figure pages")


def replicated_report():
    root = ROOT / "results" / "coefficient_study"
    manifest = load(root / "coefficient_mrr_replications_ordinary_summary.json")
    if len(manifest["trajectories"]) != manifest["requested"]:
        raise ValueError("The replication batch is incomplete")
    grouped = defaultdict(dict)
    for entry in manifest["trajectories"]:
        result = load(root / "trajectories" / f"{entry['run_id']}.json")
        for scenario, acquisition, predictor, rows in curves(result, entry["acquisition_method"]):
            seeds = grouped[scenario, acquisition, predictor]
            seed = entry["coverage_seed"]
            if seed in seeds:
                raise ValueError(f"Duplicate source seed: {scenario}, {acquisition}, {predictor}, {seed}")
            seeds[seed] = rows

    output = ROOT / "figures" / "mrr_matched_trials"
    output.mkdir(parents=True, exist_ok=True)
    data, bands, curve_rows, pair_rows = {}, {}, [], []
    methods = ("gp_uncertainty", "coefficient_disagreement", "random")
    predictors = ("gpr", "analytical_coefficient_best", "analytical_coefficient_ensemble")
    rng = np.random.default_rng(421)
    for scenario in SCENARIOS:
        for predictor in predictors:
            seeds = sorted(grouped[scenario, methods[0], predictor])
            draws = rng.integers(0, len(seeds), size=(5000, len(seeds)))
            baseline = None
            for method in methods:
                key = scenario, method, predictor
                if sorted(grouped[key]) != seeds:
                    raise ValueError(f"Unmatched coverage seeds for {key}")
                values = np.array([
                    [row["rmse_target"] for row in grouped[key][seed]] for seed in seeds
                ])
                means = values.mean(axis=0)
                lower, upper = np.quantile(values[draws].mean(axis=1), [0.025, 0.975], axis=0)
                data[key] = [{"rmse_target": mean} for mean in means]
                bands[key] = lower, upper
                for i, mean in enumerate(means):
                    curve_rows.append({
                        "scenario": SCENARIOS[scenario], "predictor": LABELS[predictor],
                        "acquisition": LABELS[method], "iteration": i, "trials": len(seeds),
                        "mean_target_rmse": mean, "ci_low": lower[i], "ci_high": upper[i],
                    })
                if baseline is None:
                    baseline = values
                    continue
                delta = values - baseline
                for metric, scores in (
                    ("target RMSE at 3", delta[:, 3]), ("target RMSE at 10", delta[:, 10]),
                    ("target RMSE AULC 0–10", np.trapezoid(delta, axis=1)),
                ):
                    low, high = np.quantile(scores[draws].mean(axis=1), [0.025, 0.975])
                    pair_rows.append({
                        "scenario": SCENARIOS[scenario], "predictor": LABELS[predictor],
                        "acquisition": LABELS[method], "reference": LABELS[methods[0]],
                        "metric": metric, "paired_trials": len(seeds), "mean_difference": scores.mean(),
                        "ci_low": low, "ci_high": high, "wins": int((scores < 0).sum()),
                    })
    pd.DataFrame(curve_rows).to_csv(output / "mean_learning_curves.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(output / "paired_comparisons.csv", index=False)
    title = "MRR replications · 50 source observations"
    note = "Mean across matched source designs · pointwise 95% bootstrap intervals"
    pages = [("mean_learning_curves", figure(data, predictors, methods, title, note, bands=bands))]
    pages.append(("first_three_acquisitions", figure(
        data, predictors, methods, "MRR replications · first three acquisitions",
        note, bands=bands, last_iteration=3,
    )))
    with PdfPages(output / "mean_learning_curves.pdf") as pdf:
        for name, fig in pages:
            fig.savefig(output / f"{name}.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Wrote {len(curve_rows)} mean curve rows and {len(pair_rows)} paired comparisons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replications", action="store_true")
    args = parser.parse_args()
    if args.replications:
        replicated_report()
    else:
        main()

import json
from pathlib import Path

import numpy as np
import pandas as pd

from exploration.rbf_continuous_study.experiment import (
    ArchiveTask,
    HOLDOUT_REGIONS,
    holdout_interval,
    run_study,
    sample_continuous_design,
    save_results,
)
from exploration.rbf_continuous_study.disagreement_audit import (
    AUDIT_METHODS,
    FOCUSED_TASKS,
    INITIAL_SIZES,
    _fit_audit_committee,
    _rank_metrics,
    run_disagreement_audit,
    save_audit,
)
from exploration.rbf_continuous_study.presentation import _time_to_target
from exploration.rbf_continuous_study.presentation_questions import (
    _sparse_disagreement_comparison,
    summarize_early_advantage,
    summarize_final_rmse_reduction,
    summarize_target_reach,
)
from exploration.rbf_continuous_study.whole_domain_learning import (
    run_whole_domain_experiment,
    save_whole_domain_results,
)


def _toy_frame() -> pd.DataFrame:
    rng = np.random.default_rng(23)
    x = rng.uniform(0.0, 1.0, size=(56, 2))
    y = 1.2 + 2.1 * x[:, 0] - 0.8 * x[:, 1] + 1.4 * x[:, 0] * x[:, 1]
    return pd.DataFrame({"x": x[:, 0], "z": x[:, 1], "y": y})


def _records() -> list[dict]:
    return [
        {
            "candidate_id": "linear",
            "model_code": """
def linear_model(X, a0, a1, a2):
    x, z = X
    return a0 + a1 * x + a2 * z
""",
            "parameters": [1.0, 1.0, 1.0],
        },
        {
            "candidate_id": "interaction",
            "model_code": """
def interaction_model(X, a0, a1, a2, a3):
    x, z = X
    return a0 + a1 * x + a2 * z + a3 * x * z
""",
            "parameters": [1.0, 1.0, 1.0, 1.0],
        },
    ]


def test_whole_domain_learning_adds_points_inside_each_region(tmp_path):
    frame = _toy_frame().rename(columns={"x": "WaterSpeed", "z": "PulseEnergy (microJ)", "y": "MRR"})
    task = ArchiveTask(
        output_symbol="MRR",
        output_column="MRR",
        axis_column="PulseEnergy (microJ)",
        archive_path=Path("unused.json"),
        records=_records() + _records() + _records()[:1],
    )
    result = run_whole_domain_experiment(
        frame,
        ["WaterSpeed", "PulseEnergy (microJ)"],
        task,
        trials=1,
        initial_size=8,
        acquisition_budget=1,
        candidate_size=8,
        evaluation_size=20,
        seed=7,
    )

    curves = pd.DataFrame(result["curves"])
    acquisitions = pd.DataFrame(result["acquisitions"])
    assert len(curves) == 3 * len(("random", "maximin", "gp_uncertainty", "disagreement")) * 2
    assert len(acquisitions) == 3 * len(("random", "maximin", "gp_uncertainty", "disagreement"))
    assert curves["evaluation_size"].eq(20).all()
    assert curves["target_evaluation_size"].eq(20).all()
    assert curves["r2"].notna().all()
    assert curves["rmse"].ge(0).all()
    assert curves["target_r2"].notna().all()
    assert curves["target_rmse"].ge(0).all()
    assert not np.allclose(curves["r2"], curves["target_r2"])

    bounds = np.column_stack(
        [
            frame[["WaterSpeed", "PulseEnergy (microJ)"]].min().to_numpy(),
            frame[["WaterSpeed", "PulseEnergy (microJ)"]].max().to_numpy(),
        ]
    )
    for region in HOLDOUT_REGIONS:
        low, high = holdout_interval(bounds, 1, region)
        region_queries = acquisitions.loc[acquisitions["region"] == region]
        assert region_queries["PulseEnergy (microJ)"].between(low, high).all()

    baseline = curves.loc[curves["acquisitions"] == 0]
    assert baseline.groupby(["region", "trial"])["r2"].nunique().eq(1).all()
    assert baseline.groupby(["region", "trial"])["target_r2"].nunique().eq(1).all()
    saved_paths = save_whole_domain_results(result, tmp_path / "whole_domain")
    combined_plots = [
        path for path in saved_paths if path.name.endswith("regions_r2_comparison.png")
    ]
    assert {path.name for path in combined_plots} == {
        "mrr_pulse_energy_whole_domain_regions_r2_comparison.png",
        "mrr_pulse_energy_new_domain_regions_r2_comparison.png",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in combined_plots)


def test_continuous_design_respects_holdout_bands_and_is_reproducible():
    bounds = np.asarray([[2.0, 12.0], [1.0, 9.0]])
    for region in HOLDOUT_REGIONS:
        low, high = holdout_interval(bounds, 0, region)
        first = sample_continuous_design(
            bounds, 0, region, 80, np.random.default_rng(51), source=False
        )
        repeat = sample_continuous_design(
            bounds, 0, region, 80, np.random.default_rng(51), source=False
        )
        np.testing.assert_array_equal(first, repeat)
        assert np.all((first[:, 0] >= low) & (first[:, 0] <= high))
        assert np.all(first[:, 1] >= 1.0)
        assert np.all(first[:, 1] <= 9.0)

        source = sample_continuous_design(
            bounds, 0, region, 80, np.random.default_rng(52), source=True
        )
        assert not np.any((source[:, 0] > low) & (source[:, 0] < high))


def test_disagreement_rank_metrics_identify_top_error_candidates():
    metrics = _rank_metrics(
        np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
        np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 2.0]),
    )
    assert metrics["spearman_disagreement_abs_error"] > 0.99
    assert metrics["top10_error_capture"] == 1.0
    assert metrics["top10_error_enrichment"] == 10.0


def test_presentation_counts_new_observations_until_target_is_reached():
    rows = []
    for split_id, target_step in (("trial-1", 1), ("trial-2", 2)):
        rows.append(
            {
                "split_id": split_id,
                "initial_size": 10,
                "method": "baseline",
                "acquisitions": 0,
                "rmse": 10.0,
                "output_symbol": "MRR",
                "axis_column": "PulseEnergy (microJ)",
                "region": "lower_edge",
            }
        )
        for method in ("random", "disagreement"):
            for step in (1, 2):
                rmse = 7.9 if step >= target_step else 8.5
                rows.append(
                    {
                        "split_id": split_id,
                        "initial_size": 10,
                        "method": method,
                        "acquisitions": step,
                        "rmse": rmse,
                        "output_symbol": "MRR",
                        "axis_column": "PulseEnergy (microJ)",
                        "region": "lower_edge",
                    }
                )

    timings = _time_to_target(pd.DataFrame(rows))
    reached = timings[timings["method"] == "disagreement"].set_index("split_id")[
        "new_observations"
    ]
    assert reached.to_dict() == {"trial-1": 1, "trial-2": 2}


def test_question_summaries_use_paired_random_and_keep_unreached_trials():
    rows = []
    values = {
        "random": (9.0, 8.0),
        "maximin": (7.0, 7.0),
        "gp_uncertainty": (10.0, 9.0),
        "disagreement": (6.0, 6.0),
    }
    rows.append(
        {
            "output_symbol": "MRR",
            "axis_column": "PulseEnergy (microJ)",
            "region": "middle_gap",
            "initial_size": 5,
            "split_id": "trial-1",
            "method": "baseline",
            "acquisitions": 0,
            "rmse": 10.0,
        }
    )
    for method, (step_one, step_two) in values.items():
        for step, rmse in enumerate((10.0, step_one, step_two)):
            rows.append(
                {
                    "output_symbol": "MRR",
                    "axis_column": "PulseEnergy (microJ)",
                    "region": "middle_gap",
                    "initial_size": 5,
                    "split_id": "trial-1",
                    "method": method,
                    "acquisitions": step,
                    "rmse": rmse,
                }
            )

    curves = pd.DataFrame(rows)
    early = summarize_early_advantage(curves, steps=(1,))
    advantage = early.set_index("method")["median_advantage_pct"]
    assert advantage.to_dict() == {
        "disagreement": 30.0,
        "gp_uncertainty": -10.0,
        "maximin": 20.0,
    }

    reach = summarize_target_reach(curves)
    by_method = reach.set_index("method")
    assert by_method.loc["random", "median_observations"] == 2
    assert by_method.loc["maximin", "median_observations"] == 1
    assert by_method.loc["disagreement", "reach_rate"] == 1.0
    assert pd.isna(by_method.loc["gp_uncertainty", "median_observations"])
    assert by_method.loc["gp_uncertainty", "reach_rate"] == 0.0

    stricter_reach = summarize_target_reach(curves, target_fraction=0.50)
    assert stricter_reach["reach_rate"].eq(0.0).all()

    final_reduction = summarize_final_rmse_reduction(curves)
    reduction_by_method = final_reduction.set_index("method")[
        "mean_rmse_reduction_pct"
    ]
    assert reduction_by_method.to_dict() == {
        "disagreement": 40.0,
        "gp_uncertainty": 10.0,
        "maximin": 30.0,
        "random": 20.0,
    }


def test_sparse_disagreement_comparison_pairs_query_distance_with_random():
    keys = {
        "output_symbol": "MRR",
        "axis_column": "PulseEnergy (microJ)",
        "region": "middle_gap",
        "initial_size": 5,
        "split_id": "trial-1",
    }
    candidates = pd.DataFrame(
        [
            {
                **keys,
                "method": "disagreement",
                "acquisitions": 0,
                "candidate_index": index,
                "absolute_error": float(index + 1),
                "disagreement": float(index + 1),
                "nearest_observed_distance": float(index + 1),
                "selected": index == 7,
            }
            for index in range(8)
        ]
    )
    curves = pd.DataFrame(
        [
            {**keys, "method": "baseline", "acquisitions": 0, "rmse": 10.0},
            {**keys, "method": "random", "acquisitions": 1, "rmse": 8.0},
            {**keys, "method": "maximin", "acquisitions": 1, "rmse": 7.0},
            {**keys, "method": "gp_uncertainty", "acquisitions": 1, "rmse": 9.0},
            {**keys, "method": "disagreement", "acquisitions": 1, "rmse": 7.0},
        ]
    )

    comparison = _sparse_disagreement_comparison(candidates, curves)

    assert len(comparison) == 3
    assert comparison["distance_percentile"].eq(1.0).all()
    assert comparison["error_percentile"].eq(1.0).all()
    assert comparison["distance_group"].eq("Sparsest quartile").all()
    assert comparison.set_index("comparator_method")["advantage_pct"].to_dict() == {
        "random": 10.0,
        "maximin": 0.0,
        "gp_uncertainty": 20.0,
    }


def test_audit_fits_underdetermined_equations_with_trf():
    x = np.asarray([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    y = 1.0 + x[:, 0] + x[:, 1]

    fitted, parameters, failures, underdetermined = _fit_audit_committee(
        _records(), x, y
    )

    assert fitted[0] is not None
    assert fitted[1] is not None
    assert parameters[0]
    assert parameters[1]
    assert failures == ["", ""]
    assert underdetermined == ["interaction"]


def test_audit_refits_single_five_model_committee_after_each_query(tmp_path):
    assert INITIAL_SIZES == (5, 8, 10, 12, 15, 20)
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 1.0, size=(56, 4))
    y_mrr = 2.0 + x[:, 0] + 0.5 * x[:, 1] + x[:, 2] * x[:, 3]
    y_width = 1.0 + 1.2 * x[:, 1] - 0.4 * x[:, 2] + 0.2 * x[:, 0] * x[:, 3]
    frame = pd.DataFrame(
        x,
        columns=[
            "WaterSpeed (m/s)",
            "PulseEnergy (microJ)",
            "Frequency (kHz)",
            "ScanningSpeed (mm/s)",
        ],
    )
    frame["mrr"] = y_mrr
    frame["width"] = y_width
    input_columns = list(frame.columns[:4])

    def saved_records(target: np.ndarray) -> list[dict]:
        records = []
        formulas = [
            "a0 + a1 * x + a2 * z + a3 * f + a4 * s",
            "a0 + a1 * x + a2 * z + a3 * f + a4 * s + a5 * x * z",
            "a0 + a1 * x + a2 * z + a3 * f + a4 * s + a5 * f * s",
            "a0 + a1 * x + a2 * z + a3 * f + a4 * s + a5 * x * f",
            "a0 + a1 * x + a2 * z + a3 * f + a4 * s + a5 * z * s",
        ]
        for index, formula in enumerate(formulas):
            records.append(
                {
                    "candidate_id": f"model-{index}",
                    "model_code": (
                        "def model(X, a0, a1, a2, a3, a4, a5):\n"
                        "    x, z, f, s = X\n"
                        f"    return {formula}\n"
                    ),
                    "parameters": [1.0] * 6,
                    "validation_predictions": (target + index * 0.01).tolist(),
                    "validation_adjusted_r2": 1.0 - index * 0.01,
                }
            )
        return records

    tasks = [
        ArchiveTask("MRR", "mrr", "PulseEnergy (microJ)", Path("mrr.json"), saved_records(y_mrr)),
        ArchiveTask("W", "width", "PulseEnergy (microJ)", Path("w_pulse.json"), saved_records(y_width)),
        ArchiveTask("W", "width", "ScanningSpeed (mm/s)", Path("w_speed.json"), saved_records(y_width)),
    ]
    result = run_disagreement_audit(
        frame,
        input_columns,
        tasks,
        trials=1,
        candidate_size=10,
        evaluation_size=8,
        candidate_value_size=2,
        acquisition_budget=2,
        initial_sizes=(5, 8, 11),
        focused_tasks=tuple(
            task
            for task in FOCUSED_TASKS
            if (task[0], task[1], task[2])
            in {
                ("MRR", "PulseEnergy (microJ)", "lower_edge"),
                ("W", "PulseEnergy (microJ)", "upper_edge"),
                ("W", "ScanningSpeed (mm/s)", "upper_edge"),
            }
        ),
        seed=3,
    )

    curves = pd.DataFrame(result["curves"])
    acquisitions = pd.DataFrame(result["acquisitions"])
    assert "batch_disagreement" not in result["settings"]["methods"]
    assert "batch_size" not in result["settings"]
    assert set(curves["method"]) == {"baseline", *AUDIT_METHODS}
    assert set(curves["initial_size"]) == {5, 8, 11}
    assert "batch_disagreement" not in set(curves["method"])
    assert curves["committee_model_count"].eq(5).all()
    assert set(acquisitions["method"]) == set(AUDIT_METHODS)
    assert acquisitions["equation_fits_before_query"].eq(5).all()
    assert acquisitions["equation_fits_after_query"].eq(5).all()
    assert acquisitions["observations_after_query"].eq(
        acquisitions["observations_before_query"] + 1
    ).all()
    output_dir = tmp_path / "audit-output"
    save_audit(result, output_dir)
    assert (output_dir / "paired_strategy_comparison.csv").is_file()
    assert (output_dir / "early_query_comparison.csv").is_file()
    assert (output_dir / "REPORT.md").is_file()


def test_study_uses_all_strategies_and_keeps_test_points_inside_region(tmp_path):
    frame = _toy_frame()
    task = ArchiveTask(
        output_symbol="Y",
        output_column="y",
        axis_column="x",
        archive_path=tmp_path / "saved_candidates.json",
        records=_records(),
    )
    result = run_study(
        frame,
        ["x", "z"],
        [task],
        trials=1,
        initial_size=12,
        acquisition_budget=2,
        candidate_size=24,
        evaluation_size=16,
        seed=17,
    )

    assert {row["method"] for row in result["results"]} == {
        "random",
        "maximin",
        "gp_uncertainty",
        "disagreement",
    }
    assert len(result["splits"]) == len(HOLDOUT_REGIONS)
    assert len(result["acquisitions"]) == len(HOLDOUT_REGIONS) * 4 * 2
    for split in result["splits"]:
        low, high = holdout_interval(
            np.asarray([[frame.x.min(), frame.x.max()], [frame.z.min(), frame.z.max()]]),
            0,
            split["region"],
        )
        points = np.asarray(split["initial_inputs"])
        assert points.shape == (12, 2)
        assert not np.any((points[:, 0] > low) & (points[:, 0] < high))
        assert not np.any(
            np.all(np.isclose(points[:, None, :], frame[["x", "z"]].to_numpy()[None, :, :]), axis=2)
        )

    final_points = pd.DataFrame(result["predictions"])
    assert set(final_points["method"]) == {
        "random",
        "maximin",
        "gp_uncertainty",
        "disagreement",
    }
    for split_id, group in final_points.groupby("split_id"):
        assert group.groupby("point_index")[["x", "z"]].nunique().to_numpy().max() == 1

    output_dir = tmp_path / "study-output"
    save_results(result, output_dir)
    assert (output_dir / "experiment.json").is_file()
    assert (output_dir / "learning_curves.csv").is_file()
    assert (output_dir / "evaluation_predictions.csv").is_file()
    saved = json.loads((output_dir / "experiment.json").read_text(encoding="utf-8"))
    assert saved["settings"]["oracle_is_independent_holdout"] is False
    assert saved["prediction_file"] == "evaluation_predictions.csv"
    assert "predictions" not in saved

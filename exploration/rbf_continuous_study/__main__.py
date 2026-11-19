from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config_loader import load_config, resolve_path

from .experiment import discover_tasks, run_study, save_results
from .figures import create_figures


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare active-learning strategies on continuous RBF response surfaces."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--initial-size", type=int, default=20)
    parser.add_argument("--acquisition-budget", type=int, default=8)
    parser.add_argument("--candidate-size", type=int, default=1200)
    parser.add_argument("--evaluation-size", type=int, default=500)
    parser.add_argument("--committee-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    if min(
        args.trials,
        args.initial_size,
        args.acquisition_budget,
        args.candidate_size,
        args.evaluation_size,
        args.committee_size,
    ) < 1:
        raise ValueError("All experiment sizes and budgets must be positive integers.")

    cfg = load_config(args.config)
    frame = pd.read_excel(resolve_path(cfg, cfg["dataset"]["file"]))
    input_columns = cfg["input_columns"]
    outputs = cfg["variables"]["outputs"]
    archive_dir = resolve_path(cfg, "output/active_learning/equations")
    tasks, missing = discover_tasks(
        cfg["_root"], archive_dir, outputs, input_columns, args.committee_size
    )
    if not tasks:
        raise FileNotFoundError(f"No saved equation archives found in {archive_dir}")

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(cfg, cfg["output"]["dir"]) / "rbf_continuous_study"
    )
    result = run_study(
        frame,
        input_columns,
        tasks,
        trials=args.trials,
        initial_size=args.initial_size,
        acquisition_budget=args.acquisition_budget,
        candidate_size=args.candidate_size,
        evaluation_size=args.evaluation_size,
        seed=args.seed,
    )
    result["settings"]["missing_archives"] = missing
    save_results(result, output_dir)
    create_figures(frame, input_columns, tasks, result, output_dir / "figures")

    print(f"Completed {len(tasks)} saved-model tasks.")
    print(f"Results and presentation figures: {output_dir}")
    if missing:
        print(f"Skipped {len(missing)} output/axis combinations without saved archives.")


if __name__ == "__main__":
    main()

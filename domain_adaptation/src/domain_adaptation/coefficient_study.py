"""Run matched coefficient-only trajectories against frozen analytical populations."""

import json
from collections import defaultdict
from itertools import product
from time import perf_counter

from .population import content_hash, write_artifact
from .smoke import prepare_observations, run_gp_smoke


def planned_groups(config, partitions):
    study = config["coefficient_study"]
    outputs = config["data"]["outputs"] if study["outputs"] == "all" else study["outputs"]
    by_id = {scenario.identifier: scenario for scenario in partitions}
    chosen = by_id if study["scenarios"] == "all" else study["scenarios"]
    for output, scenario_id, size in product(outputs, chosen, study["initial_fitting_sizes"]):
        seeds = [None] if size == config["sampling"]["generation_size"] else study["coverage_seeds"]
        for coverage_seed in seeds:
            methods = [
                (method, seed)
                for method in study["acquisition_methods"]
                for seed in (study["random_acquisition_seeds"] if method == "random" else [None])
            ]
            yield output, by_id[scenario_id], size, coverage_seed, methods


def run_coefficient_study(config, oracle, groups, root, *, name, log=print):
    archive = root / "artifacts" / "mrr_pilot_live_legacy" / "initial_populations"
    portfolios = defaultdict(list)
    for path in sorted(archive.glob("*.json")):
        artifact = json.loads(path.read_text(encoding="utf-8"))
        provenance = artifact["provenance"]
        if (provenance["model"] == config["llm"]
                and provenance["fitting"] == config["fitting"]):
            portfolios[provenance["output"], provenance["scenario"]].append(artifact)
    keys = {(output, scenario.identifier) for output, scenario, *_ in groups}
    missing = sorted(key for key in keys if len(portfolios[key]) != 1)
    if missing:
        raise RuntimeError(
            f"Expected one compatible frozen population per scenario and output. "
            f"{len(missing)} missing or ambiguous (first: {missing[0]})."
        )

    total = sum(len(methods) for *_, methods in groups)
    start = perf_counter()
    destination = root / "results" / "coefficient_study"
    summary = {"trajectories": [], "requested": total}
    evaluators = {}
    log(f"Starting {total} coefficient-only trajectories using cached populations.", flush=True)
    for output, scenario, size, coverage_seed, methods in groups:
        key = output, scenario.identifier
        population = portfolios[key][0]
        trajectory_base = {field: value for field, value in config.items()
                           if field not in {"pilot", "coefficient_study"}}
        run_settings = {
            "output": output, "initial_fitting_size": size, "coverage_seed": coverage_seed,
            "acquisition_seed": config["smoke"]["acquisition_seed"],
            "acquisitions": config["acquisition"]["budget"],
        }
        run_config = {**trajectory_base, "smoke": run_settings}
        points, values, evaluator = prepare_observations(run_config, oracle, scenario)
        evaluator = evaluators.setdefault(key, evaluator)
        for method, seed in methods:
            run_config = {**run_config, "smoke": {
                **run_settings, "acquisition_method": method, "random_acquisition_seed": seed,
            }}
            run_id = content_hash({
                "dataset": oracle.dataset_id, "scenario": scenario.identifier,
                "configuration": run_config, "population": population["provenance"], "version": 1,
            })[:20]
            path = destination / "trajectories" / f"{run_id}.json"
            reused = path.exists()
            if reused:
                result = json.loads(path.read_text(encoding="utf-8"))
            else:
                before = perf_counter()
                result = run_gp_smoke(
                    run_config, oracle, scenario, lambda *_: population,
                    observations=(points, values, evaluator),
                )
                result.update(run_id=run_id, runtime_seconds=perf_counter() - before)
                write_artifact(path, result)
            index = len(summary["trajectories"]) + 1
            elapsed = result["runtime_seconds"]
            label = "reused" if reused else f"{elapsed:.1f}s"
            log(f"[{index}/{total}] {output} {scenario.identifier} n={size} "
                f"coverage={coverage_seed} {method} random={seed} {label}", flush=True)
            summary["trajectories"].append({
                "run_id": run_id, "output": output, "scenario": scenario.identifier,
                "initial_fitting_size": size, "coverage_seed": coverage_seed,
                "acquisition_method": method, "random_acquisition_seed": seed,
                "runtime_seconds": elapsed, "reused": reused,
            })
            summary["runtime_seconds"] = perf_counter() - start
            write_artifact(destination / f"{name}_summary.json", summary)
    return summary

"""Offline entry point for inspecting and validating the research inputs."""

import argparse
from functools import partial
import json
from pathlib import Path

from .config import load_config
from .coefficient_study import planned_groups, run_coefficient_study
from .domains import scenarios
from .literature import retrieve_passages
from .oracle import Oracle
from .pilot import run_pilot
from .population import initial_population, literature_library, refine_population, write_artifact
from .smoke import run_gp_smoke


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["list-domains", "validate-oracle", "gp-smoke", "analytical-smoke",
                            "mrr-pilot", "coefficient-study"]
    )
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--live", action="store_true", help="Allow the MRR pilot to call OpenAI")
    parser.add_argument("--initial-only", action="store_true", help="Score frozen populations before acquisition")
    parser.add_argument("--resume", action="store_true", help="Reuse matching completed pilot trajectories")
    parser.add_argument("--dry-run", action="store_true", help="Print the coefficient study workload")
    args = parser.parse_args()
    config = load_config(args.config)
    data = config["data"]
    partitions = list(scenarios(data["inputs"], config["domains"]))
    if args.command == "list-domains":
        print(json.dumps([
            {"id": scenario.identifier, "target_volume": scenario.target_volume}
            for scenario in partitions
        ], indent=2))
        return
    root = args.config.resolve().parent.parent
    if args.command == "coefficient-study":
        groups = list(planned_groups(config, partitions))
        if args.dry_run:
            print(json.dumps({
                "population_groups": len({(output, scenario.identifier) for output, scenario, *_ in groups}),
                "source_designs": len(groups),
                "trajectories": sum(len(methods) for *_, methods in groups),
                "acquisitions_per_trajectory": config["acquisition"]["budget"],
            }, indent=2))
            return
    workbook = root / data["workbook"]
    oracle = Oracle(workbook, data["inputs"], data["outputs"], config["oracle"])
    if args.command == "coefficient-study":
        try:
            run_coefficient_study(config, oracle, groups, root, name=f"{args.config.stem}_ordinary")
        except (ValueError, RuntimeError) as error:
            parser.exit(1, f"{error}\n")
        return
    if args.command == "mrr-pilot":
        try:
            print(json.dumps(run_pilot(
                config, oracle, partitions, root, live=args.live, initial_only=args.initial_only,
                resume=args.resume,
            ), indent=2))
        except (RuntimeError, ValueError) as error:
            parser.exit(1, f"{error}\n")
        return
    if args.command in ("gp-smoke", "analytical-smoke"):
        settings = config["smoke"]
        scenario_id = settings["scenario"]
        scenario = next(item for item in partitions if item.identifier == scenario_id)
        build_population = None
        refine = None
        if args.command == "analytical-smoke":
            output = settings["output"]
            context = retrieve_passages(
                root / "data" / "processed_literature", f"laser micromachining {data['outputs'][output]}",
                limit=3, words_per_passage=150,
            )
            artifact_root = root / "artifacts" / "offline_smoke"
            config["llm"] = {"model": "offline_mock", "fixture": settings}

            def generate(request):
                phase = request["phase"]
                field = {"literature_only": "initial_expressions",
                         "initial_refinement": "refinement_expressions",
                         "sequential_refinement": "sequential_expressions"}[phase]
                expressions = settings[field]
                return [{"expression": expression} for expression in expressions]

            library = literature_library(
                generate, output, data["inputs"], context, config, artifact_root / "llm_cache"
            )

            def build_population(points, values):
                return initial_population(
                    generate, library, config, scenario_id=scenario_id, output=output,
                    bounds=oracle.bounds, normalized_source=points, values=values,
                    context=context, artifact_root=artifact_root,
                )

            if settings["acquisition_method"] == "refinement_disagreement":
                refine = partial(
                    refine_population, generate, config, context=context, output=output,
                    scenario_id=scenario_id, cache=artifact_root / "llm_cache",
                )

        result = run_gp_smoke(config, oracle, scenario, build_population, refine)
        destination = root / "results" / f"{args.config.stem}.json"
        write_artifact(destination, result)
        print(json.dumps({"metric_rows": len(result["metrics"]),
                          "oracle_queries": result["oracle_queries"]}))
        return
    print(json.dumps({"inputs": len(oracle.bounds.low), "outputs": list(oracle.outputs),
                      "scenarios": len(partitions)}))

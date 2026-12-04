"""Run the MRR method matrix locally with one trajectory per acquisition method."""

from functools import partial
import json
from time import perf_counter

from .literature import retrieve_passages
from .openai_generation import OpenAIGenerator
from .population import initial_population, literature_library, refine_population, write_artifact
from .smoke import prepare_observations, run_gp_smoke


def run_pilot(config, oracle, partitions, root, *, live=False, initial_only=False, resume=False):
    started = perf_counter()
    settings = config["smoke"]
    output = settings["output"]
    context_file = config["pilot"].get("literature_context_file")
    if context_file:
        path = root / context_file
        if not path.is_file():
            raise RuntimeError(f"Export the legacy retrieval context to {context_file} first")
        evidence = json.loads(path.read_text(encoding="utf-8"))
        if (evidence["output"] != output
                or evidence["input_symbols"] != list(config["data"]["inputs"])
                or not evidence["context"].strip()):
            raise ValueError("Legacy retrieval context does not match the pilot variables")
        context = evidence["context"]
    else:
        context = retrieve_passages(
            root / "data" / "processed_literature",
            f"laser micromachining {config['data']['outputs'][output]}",
            limit=3, words_per_passage=150,
        )
    fixtures = {
        "literature_only": settings["initial_expressions"],
        "initial_refinement": settings["refinement_expressions"],
        "sequential_refinement": settings["sequential_expressions"],
    }
    mode = "live" if live else "mock"
    study = f"mrr_pilot_{mode}"
    profile = config["llm"].get("prompt_profile")
    if profile == "legacy":
        study += "_legacy"
    artifact_root = root / "artifacts" / study
    result_study = study + "_initial" if initial_only else study
    if suffix := config["pilot"].get("result_suffix"):
        result_study += f"_{suffix}"
    cache = artifact_root / "llm_cache"

    if live:
        generate = OpenAIGenerator(config["llm"], artifact_root / "llm_usage.json")
        generate.check_authentication()
    else:
        config = {**config, "llm": {
            **config["llm"], "model": "offline_mock", "fixtures": fixtures,
        }}

        def generate(request):
            return [{"expression": expression} for expression in fixtures[request["phase"]]]

    library = literature_library(generate, output, config["data"]["inputs"], context, config, cache)
    results = []
    for scenario_id in config["pilot"]["scenarios"]:
        scenario = next(item for item in partitions if item.identifier == scenario_id)
        observations = prepare_observations(config, oracle, scenario)
        population = initial_population(
            generate, library, config, scenario_id=scenario_id, output=output,
            bounds=oracle.bounds, normalized_source=observations[0], values=observations[1],
            context=context, artifact_root=artifact_root,
        )
        refine = partial(
            refine_population, generate, config, cache=cache, context=context,
            scenario_id=scenario_id, output=output,
        )
        methods = ["gp_uncertainty"] if initial_only else config["pilot"]["acquisition_methods"]
        refine_coefficient_trajectory = config["pilot"].get("refine_coefficient_trajectory", False)
        for method in methods:
            trajectory_config = {**config, "smoke": {**settings, "acquisition_method": method}}
            if initial_only:
                trajectory_config["smoke"]["acquisitions"] = 0
            path = root / "results" / result_study / f"{scenario_id}-{method}.json"
            result = None
            if resume and path.exists():
                saved = json.loads(path.read_text(encoding="utf-8"))
                if (saved["configuration"] == trajectory_config
                        and saved["dataset_id"] == oracle.dataset_id
                        and (method != "coefficient_disagreement" or not refine_coefficient_trajectory
                             or saved.get("acquisition_policy_version") == 2)
                        and len(saved["acquisitions"]) == trajectory_config["smoke"]["acquisitions"]):
                    result = saved
            reused = result is not None
            if result is None:
                result = run_gp_smoke(
                    trajectory_config, oracle, scenario, lambda *_: population,
                    None if initial_only or (
                        method == "coefficient_disagreement" and not refine_coefficient_trajectory
                    ) else refine,
                    observations,
                )
                result["acquisition_method"] = method
                write_artifact(path, result)
            results.append({
                "scenario": scenario_id, "method": method,
                "metric_rows": len(result["metrics"]), "acquisitions": len(result["acquisitions"]),
                "elapsed_seconds": round(perf_counter() - started, 3),
                "reused": reused,
            })
    summary = {
        "generation": config["llm"]["model"],
        "trajectories": results,
        "runtime_seconds": round(perf_counter() - started, 3),
        "oracle_queries": {purpose: count for (purpose, _), count in oracle.query_counts.items()},
    }
    write_artifact(root / "results" / result_study / "summary.json", summary)
    return summary

"""Build reusable equation libraries and source-specific populations."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import qmc

from .fitting import rank_population, select_diverse


def content_hash(value):
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    return sha256(payload).hexdigest()


def write_artifact(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def generate_candidates(generate, request, cache):
    path = cache / f"{content_hash(request)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    candidates = generate(request)
    if (
        not isinstance(candidates, list)
        or len(candidates) != request["count"]
        or not all(isinstance(item, dict) and isinstance(item.get("expression"), str)
                   for item in candidates)
    ):
        raise ValueError("Generator did not return the requested equation batch")
    write_artifact(path, candidates)
    return candidates


def literature_library(generate, output, inputs, context, config, cache):
    return generate_candidates(generate, {
        "phase": "literature_only",
        "output": output,
        "inputs": dict(inputs),
        "literature": context,
        "count": config["generation"]["initial_candidates"],
        "model": config["llm"],
    }, cache)


def probe_design(bounds, settings):
    return bounds.physical(qmc.Sobol(
        len(bounds.low), scramble=True, seed=settings["probe_seed"],
    ).random(settings["probe_points"]))


def diagnostics(model, source_size, source_values=None):
    source = model.residuals[:source_size]
    target = model.residuals[source_size:]
    result = {
        "id": model.equation.identifier,
        "expression": model.equation.expression,
        "coefficients": dict(zip(model.equation.parameters, model.coefficients.tolist(), strict=True)),
        "weighted_mse": model.loss,
        "source_mse": float(np.mean(source**2)),
        "target_mse": float(np.mean(target**2)) if len(target) else None,
        "source_mean_residual": float(np.mean(source)),
    }
    if source_values is not None:
        count = len(model.coefficients)
        variance = float(np.var(source_values))
        dof = source_size - count - 1
        result["parameter_count"] = count
        result["source_adjusted_r2"] = (
            1 - (result["source_mse"] / variance) * (source_size - 1) / dof
            if dof > 0 and variance > 0 else None
        )
    return result


def initial_population(generate, library, config, *, scenario_id, output, bounds,
                       normalized_source, values, context, artifact_root):
    data = config["data"]
    size = config["sampling"]["generation_size"]
    if len(normalized_source) != size or len(values) != size:
        raise ValueError("Initial refinement requires exactly the generation observations")
    points = bounds.physical(normalized_source)
    observations = np.column_stack((points, values)).tolist()
    identifying = {
        "version": 1, "scenario": scenario_id, "output": output,
        "inputs": data["inputs"], "output_column": data["outputs"][output],
        "source_hash": content_hash(observations),
        "library_hash": content_hash(library), "literature_hash": content_hash(context),
        "model": config["llm"], "generation": config["generation"],
        "fitting": config["fitting"], "diversity": config["diversity"],
        "seed": config["sampling"]["generation_seed"],
        "bounds": [bounds.low.tolist(), bounds.high.tolist()],
    }
    path = artifact_root / "initial_populations" / f"{content_hash(identifying)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))

    probes = probe_design(bounds, config["diversity"])
    retained = []
    prompt_parents = []
    legacy = config["llm"].get("prompt_profile") == "legacy"
    request_cache = artifact_root / "llm_cache"
    history = []
    for round_index in range(config["generation"]["initial_refinement_rounds"] + 1):
        if round_index == 0:
            candidates = library
        else:
            request = {
                "phase": "initial_refinement",
                "round": round_index,
                "output": output,
                "inputs": data["inputs"],
                "literature": context,
                "source_observations": observations,
                "retained": [diagnostics(model, size, values if legacy else None)
                             for model in prompt_parents],
                "count": config["generation"]["initial_refinement_candidates"],
                "model": config["llm"],
            }
            candidates = [model.candidate for model in prompt_parents] + generate_candidates(
                generate, request, request_cache
            )
        ranked, rejected = rank_population(
            candidates, data["inputs"], points, values, size, probes, config["fitting"],
            np.random.default_rng([identifying["seed"], round_index]), prompt_parents,
        )
        retained = select_diverse(
            ranked, config["diversity"]["retained_population"], config["diversity"],
            float(np.std(values)),
        )
        prompt_parents = ranked[:config["diversity"]["retained_population"]] if legacy else retained
        history.append({
            "round": round_index,
            "retained": [diagnostics(model, size) for model in retained],
            "rejected": rejected,
        })
    artifact = {
        "provenance": identifying, "candidates": [model.candidate for model in retained],
        "history": history,
    }
    write_artifact(path, artifact)
    return artifact


def audit_population_source(artifact, bounds, normalized_points, observed_values, size):
    observed = np.column_stack((bounds.physical(normalized_points[:size]), observed_values[:size]))
    if len(observed) != size or content_hash(observed.tolist()) != artifact["provenance"]["source_hash"]:
        raise ValueError("Population provenance does not match the fixed generation observations")


def refine_population(generate, config, *, cache, context, scenario_id, output, iteration,
                      points, values, source_size, probes, ranked, rng):
    """Refine using only observations from this trajectory and retain competitive parents."""
    if source_size != config["sampling"]["generation_size"] or len(values) <= source_size:
        raise ValueError("Sequential refinement requires the fixed generation set and target data")
    diversity = config["diversity"]
    scale = float(np.std(values[:source_size]))
    parents = select_diverse(ranked, diversity["retained_population"], diversity, scale)
    legacy = config["llm"].get("prompt_profile") == "legacy"
    prompt_parents = ranked[:diversity["retained_population"]] if legacy else parents
    request = {
        "phase": "sequential_refinement", "scenario": scenario_id, "output": output,
        "iteration": iteration, "inputs": config["data"]["inputs"], "literature": context,
        "source_observations": np.column_stack((points[:source_size], values[:source_size])).tolist(),
        "target_observations": np.column_stack((points[source_size:], values[source_size:])).tolist(),
        "retained": [diagnostics(model, source_size, values[:source_size] if legacy else None)
                     for model in prompt_parents],
        "count": config["generation"]["sequential_refinement_candidates"],
        "model": config["llm"],
    }
    try:
        generated = generate_candidates(generate, request, cache)
    except ValueError as error:
        return parents, [{"reason": str(error)}]
    novel, rejected = rank_population(
        generated, config["data"]["inputs"], points, values, source_size, probes,
        config["fitting"], rng,
    )
    ranked = sorted(prompt_parents + novel, key=lambda model: (model.loss, model.equation.identifier))
    return select_diverse(ranked, diversity["retained_population"], diversity, scale), rejected

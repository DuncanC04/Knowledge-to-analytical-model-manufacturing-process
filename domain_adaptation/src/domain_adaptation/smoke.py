"""Offline integration check for a single GP trajectory."""

from functools import partial

import numpy as np

from .acquisition import optimize_acquisition, random_acquisition
from .evaluation import Evaluator
from .fitting import disagreement, ensemble_predictions, rank_population, select_diverse
from .population import audit_population_source, diagnostics, probe_design
from .regression import fit_gp, posterior_sd
from .sampling import evaluation_designs, source_design


def prepare_observations(config, oracle, scenario):
    smoke = config["smoke"]
    sampling = config["sampling"]
    output = smoke["output"]
    dimension = len(oracle.bounds.low)
    size = sampling["generation_size"]
    fitting_size = smoke.get("initial_fitting_size", size)
    points = source_design(
        scenario, dimension, fitting_size, size, sampling["generation_seed"],
        smoke.get("coverage_seed"),
    )
    generation_values = oracle.observe_source(points[:size], output)
    # Preserve the cached generation labels exactly across fitting sizes.
    # RBF matrix multiplication can round differently for larger batches.
    values = generation_values if fitting_size == size else np.concatenate((
        generation_values, oracle.observe_source(points[size:], output),
    ))
    scale = float(generation_values.std())
    evaluator = Evaluator(
        evaluation_designs(scenario, dimension, config["evaluation"], sampling["evaluation_seed"]),
        partial(oracle.evaluation_observations, output=output),
        scale,
    )
    return points, values, evaluator


def run_gp_smoke(config, oracle, scenario, build_population=None, refine=None, observations=None):
    smoke = config["smoke"]
    output = smoke["output"]
    points, values, evaluator = (
        prepare_observations(config, oracle, scenario) if observations is None else observations
    )
    size = len(values)
    generation_size = config["sampling"]["generation_size"]
    scale = evaluator.normalization
    population = build_population(points, values) if build_population is not None else None
    branches = {}
    acquisition_method = smoke.get("acquisition_method", "gp_uncertainty")
    if population is not None:
        audit_population_source(population, oracle.bounds, points, values, generation_size)
        probes = probe_design(oracle.bounds, config["diversity"])
        if acquisition_method != "refinement_disagreement":
            branches["coefficient"] = (population["candidates"], [])
        if refine is not None:
            branches["refinement"] = (population["candidates"], [])
    rows = []
    history = []
    equation_history = []
    random_seed = smoke.get("random_acquisition_seed")
    random_rng = np.random.default_rng(random_seed) if acquisition_method == "random" else None
    for iteration in range(smoke["acquisitions"] + 1):
        seed = smoke["acquisition_seed"] + iteration
        gp = fit_gp(points, values, config["gp"], seed)
        predictors = {"gpr": gp.predict}
        acquire = partial(posterior_sd, gp)
        fallback = False
        baseline_ranked = None
        for branch, (candidates, previous) in branches.items():
            rng = np.random.default_rng(seed)
            physical = oracle.bounds.physical(points)
            ranked, rejected = baseline_ranked if iteration == 0 and baseline_ranked else rank_population(
                candidates, config["data"]["inputs"], physical, values, size, probes,
                config["fitting"], rng, previous,
            )
            if iteration == 0:
                baseline_ranked = ranked, rejected
            if branch == "refinement" and iteration:
                ranked, refinement_rejections = refine(
                    iteration=iteration, points=physical, values=values, source_size=size,
                    probes=probes, ranked=ranked, rng=rng,
                )
                rejected.extend(refinement_rejections)
                if ranked:
                    candidates = [model.candidate for model in ranked]
            branches[branch] = candidates, ranked
            active = select_diverse(
                ranked, config["diversity"]["active_ensemble_size"], config["diversity"], scale,
            )
            equation_history.append({
                "iteration": iteration,
                "branch": branch,
                "active": [diagnostics(model, size) for model in active],
                "rejected": rejected,
            })
            if active:
                predictors[f"analytical_{branch}_best"] = lambda x, active=active: active[0].predict(oracle.bounds.physical(x))
                predictors[f"analytical_{branch}_ensemble"] = lambda x, active=active: ensemble_predictions(
                    active, oracle.bounds.physical(x)
                ).mean(axis=0)
            if acquisition_method == f"{branch}_disagreement":
                if len(active) >= 2:
                    acquire = lambda x, active=active: disagreement(active, oracle.bounds.physical(x))
                else:
                    fallback = True
        for name, predict in predictors.items():
            rows.append({"iteration": iteration, "prediction_method": name,
                         **evaluator.evaluate(predict, points)})
        if iteration == smoke["acquisitions"]:
            break
        if random_rng is not None:
            selection = random_acquisition(
                scenario, points, config["acquisition"]["minimum_distance"], random_rng,
            )
        else:
            selection = optimize_acquisition(acquire, scenario, points, config["acquisition"], seed)
        point = selection.point[None, :]
        observation = oracle.observe_target(point, output, scenario)
        history.append({
            "iteration": iteration + 1,
            "normalized_point": selection.point.tolist(),
            "physical_point": oracle.bounds.physical(selection.point).tolist(),
            "domain_score": float(scenario.score(selection.point)),
            "output": float(observation[0]),
            "score": selection.score,
            "successful_starts": selection.successful_starts,
            "fallback": selection.fallback,
            "gp_fallback": fallback,
        })
        points = np.concatenate((points, point))
        values = np.concatenate((values, observation))
    return {
        "scenario": scenario.identifier,
        "output": output,
        "dataset_id": oracle.dataset_id,
        "configuration": config,
        "metrics": rows,
        "acquisitions": history,
        "equations": equation_history,
        "acquisition_policy_version": 2,
        "oracle_queries": {purpose: count for (purpose, _), count in oracle.query_counts.items()},
    }

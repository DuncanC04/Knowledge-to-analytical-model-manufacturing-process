"""Offline integration check for a single GP trajectory."""

from functools import partial

import numpy as np

from .acquisition import optimize_acquisition
from .evaluation import Evaluator
from .regression import fit_gp, posterior_sd
from .sampling import evaluation_designs, source_design


def run_gp_smoke(config, oracle, scenario):
    smoke = config["smoke"]
    sampling = config["sampling"]
    output = smoke["output"]
    dimension = len(oracle.bounds.low)
    size = sampling["generation_size"]
    points = source_design(
        scenario, dimension, size, size, sampling["generation_seed"], None
    )
    values = oracle.observe_source(points, output)
    evaluator = Evaluator(
        evaluation_designs(scenario, dimension, config["evaluation"], sampling["evaluation_seed"]),
        partial(oracle.evaluation_observations, output=output),
        float(values.std()),
    )
    rows = []
    history = []
    for iteration in range(smoke["acquisitions"] + 1):
        seed = smoke["acquisition_seed"] + iteration
        gp = fit_gp(points, values, config["gp"], seed)
        rows.append({"iteration": iteration, **evaluator.evaluate(gp.predict, points)})
        if iteration == smoke["acquisitions"]:
            break
        selection = optimize_acquisition(
            partial(posterior_sd, gp), scenario, points, config["acquisition"], seed
        )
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
        "oracle_queries": {purpose: count for (purpose, _), count in oracle.query_counts.items()},
    }

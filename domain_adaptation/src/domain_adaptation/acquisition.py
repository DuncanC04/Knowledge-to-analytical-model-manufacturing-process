"""Target-domain optimization using only fitted-model scores."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize
from scipy.spatial.distance import cdist
from scipy.stats import qmc


@dataclass(frozen=True)
class Selection:
    point: np.ndarray
    score: float
    successful_starts: int
    fallback: bool


def random_acquisition(scenario, observed, minimum_distance, rng):
    """Sample uniformly from the feasible target region by rejection."""
    for _ in range(1024):
        candidates = rng.random((256, observed.shape[1]))
        candidates = candidates[scenario.target(candidates)]
        eligible = (cdist(candidates, observed).min(axis=1) >= minimum_distance)
        if eligible.any():
            return Selection(candidates[np.flatnonzero(eligible)[0]], None, 0, False)
    raise RuntimeError("Random acquisition could not find a feasible point")


def optimize_acquisition(score, scenario, observed, settings, seed):
    dimensions = observed.shape[1]
    count = settings["sobol_points"]
    starts = settings["local_starts"]
    distance = settings["minimum_distance"]
    if count < 1 or count & (count - 1) or starts < 1 or distance <= 0:
        raise ValueError("Expected a power-of-two Sobol count and positive starts and distance")

    def feasible(points):
        return (
            ((0 <= points) & (points <= 1)).all(axis=1)
            & scenario.target(points)
            & (cdist(points, observed).min(axis=1) >= distance)
        )

    candidates = qmc.Sobol(dimensions, scramble=True, seed=seed).random_base2(count.bit_length() - 1)
    candidates = candidates[feasible(candidates)]
    values = np.asarray(score(candidates), dtype=float) if len(candidates) else np.array([])
    ranked = np.flatnonzero(np.isfinite(values))
    if not len(ranked):
        raise ValueError("No feasible Sobol candidates with a finite acquisition score")
    ranked = ranked[np.argsort(-values[ranked], kind="stable")]
    best = candidates[ranked[0]]
    best_value = float(values[ranked[0]])
    scale = max(abs(best_value), np.finfo(float).eps)
    axis_weights = np.zeros(dimensions)
    axis_weights[list(scenario.axes)] = 1 / len(scenario.axes)
    constraints = (
        LinearConstraint(axis_weights, scenario.low, scenario.high),
        NonlinearConstraint(lambda x: np.linalg.norm(observed - x, axis=1), distance, np.inf),
    )

    def objective(point):
        value = float(score(point[None, :])[0])
        return -value / scale if np.isfinite(value) else 1e12

    successful = 0
    for index in ranked[:starts]:
        result = minimize(
            objective, candidates[index], method="SLSQP",
            bounds=[(0, 1)] * dimensions, constraints=constraints,
        )
        if not result.success or not feasible(result.x[None, :])[0]:
            continue
        value = float(score(result.x[None, :])[0])
        if np.isfinite(value):
            successful += 1
            if value > best_value:
                best, best_value = result.x, value
    return Selection(best, best_value, successful, successful == 0)

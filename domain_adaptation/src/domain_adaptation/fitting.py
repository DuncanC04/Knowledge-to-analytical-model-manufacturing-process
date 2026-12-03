"""Bounded weighted least squares and greedy diverse population selection."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .equations import Equation, parse_equation
from .regression import observation_weights


@dataclass
class FittedEquation:
    equation: Equation
    candidate: dict
    coefficients: np.ndarray
    loss: float
    residuals: np.ndarray
    probe_predictions: np.ndarray

    def predict(self, points):
        return self.equation.predict(points, self.coefficients)


def fit_equation(equation, candidate, points, values, source_size, probes, settings, rng, warm):
    count = len(equation.parameters)
    if count >= len(values):
        raise ValueError("Insufficient observations for parameter identification")
    bound = settings["parameter_bound"]
    specs = candidate.get("parameters", {})
    lower = np.array([specs.get(name, {}).get("lower", -bound) for name in equation.parameters])
    upper = np.array([specs.get(name, {}).get("upper", bound) for name in equation.parameters])
    default = np.array([specs.get(name, {}).get("initial", 1.0) for name in equation.parameters])
    if not np.isfinite([lower, upper, default]).all() or np.any(lower >= upper):
        raise ValueError("Invalid parameter bounds or initial values")
    weights = observation_weights(source_size, len(values) - source_size, settings["target_weight"])
    sqrt_weights = np.sqrt(weights)
    scale = max(float(np.std(values[:source_size])), np.finfo(float).eps)
    ceiling = settings["maximum_absolute_prediction"]

    def residual(coefficients):
        delta = equation.predict(points, coefficients) - values
        delta = np.where(np.isfinite(delta), delta, ceiling)
        return np.clip(delta, -ceiling, ceiling) * sqrt_weights / scale

    if warm is None:
        trials = [default]
        trials.extend(default + rng.normal(size=count) * np.maximum(abs(default), 1)
                      for _ in range(settings["initial_multistarts"] - 1))
    else:
        trials = [warm]
        trials.extend(warm + rng.normal(size=count) * np.maximum(abs(warm), 1)
                      for _ in range(settings["sequential_additional_multistarts"]))
    best = None
    for start in trials if count else [default]:
        if count:
            try:
                result = least_squares(
                    residual, np.clip(start, lower, upper), bounds=(lower, upper),
                    x_scale="jac", max_nfev=settings["max_evaluations"],
                )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if not result.success or np.linalg.matrix_rank(result.jac) < count:
                continue
            coefficients = result.x
        else:
            coefficients = start
        prediction = equation.predict(points, coefficients)
        probe_prediction = equation.predict(probes, coefficients)
        if any(not np.isfinite(p).all() or np.any(abs(p) > ceiling)
               for p in (prediction, probe_prediction)):
            continue
        delta = prediction - values
        loss = float(weights @ delta**2)
        if best is None or loss < best.loss:
            best = FittedEquation(equation, candidate, coefficients, loss, delta, probe_prediction)
    if best is None:
        raise ValueError("No stable, identifiable fit across configured multistarts")
    return best


def rank_population(candidates, inputs, points, values, source_size, probes, settings, rng, previous=()):
    fitted, rejected = [], []
    seen = set()
    warm = {model.equation.identifier: model.coefficients for model in previous}
    for candidate in candidates:
        try:
            equation = parse_equation(candidate["expression"], inputs, settings["maximum_parameters"])
            if equation.identifier in seen:
                raise ValueError("Duplicate expression")
            seen.add(equation.identifier)
            fitted.append(fit_equation(
                equation, candidate, points, values, source_size, probes, settings, rng,
                warm.get(equation.identifier),
            ))
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            rejected.append({"candidate": candidate, "reason": str(error)})
    return sorted(fitted, key=lambda model: (model.loss, model.equation.identifier)), rejected


def select_diverse(ranked, size, settings, scale):
    selected = []
    for model in ranked:
        for existing in selected:
            left, right = model.equation, existing.equation
            similarity = len(left.features & right.features) / len(left.features | right.features)
            distance = np.sqrt(np.mean((model.probe_predictions - existing.probe_predictions)**2))
            if (
                left.structure == right.structure
                or similarity > settings["maximum_structural_similarity"]
                or distance < settings["minimum_normalized_prediction_difference"] * scale
            ):
                break
        else:
            selected.append(model)
            if len(selected) == size:
                break
    return selected


def ensemble_predictions(models, physical_points):
    if not models:
        raise ValueError("No analytical models available")
    return np.stack([model.predict(physical_points) for model in models])


def disagreement(models, physical_points):
    if len(models) < 2:
        raise ValueError("Sample variance requires at least two models")
    return ensemble_predictions(models, physical_points).var(axis=0, ddof=1)

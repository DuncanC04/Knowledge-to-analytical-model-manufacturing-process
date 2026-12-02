import numpy as np
import pytest

from domain_adaptation.acquisition import optimize_acquisition
from domain_adaptation.domains import Bounds, scenarios
from domain_adaptation.evaluation import Evaluator
from domain_adaptation.regression import observation_weights
from domain_adaptation.sampling import evaluation_designs, source_design


def test_domain_volumes_and_normalization():
    partitions = list(scenarios(
        "abcd", {"interpolation": (0.4, 0.6), "extrapolation": (0.8, 1.0)}
    ))
    assert len({scenario.identifier for scenario in partitions}) == 20
    for scenario in partitions:
        expected = 0.2 if len(scenario.axes) == 1 else {
            "interpolation": 0.36, "extrapolation": 0.08
        }[scenario.shift]
        assert scenario.target_volume == pytest.approx(expected)
    bounds = Bounds(np.array([2, 10]), np.array([7, 30]))
    points = [[0, 0.5], [0.25, 1]]
    np.testing.assert_allclose(bounds.normalize(bounds.physical(points)), points)


def test_nested_designs_preserve_generation_observations():
    scenario = next(scenarios("abcd", {"interpolation": (0.4, 0.6)}))
    samples = [source_design(scenario, 4, size, 25, 50, 51) for size in (25, 50, 75, 100)]
    for smaller, larger in zip(samples, samples[1:]):
        np.testing.assert_array_equal(smaller, larger[:len(smaller)])
    alternative = source_design(scenario, 4, 100, 25, 50, 52)
    np.testing.assert_array_equal(samples[0], alternative[:25])
    assert not np.array_equal(samples[-1][25:], alternative[25:])
    assert not scenario.target(alternative).any()
    sizes = {f"{region}_points": 32 for region in ("overall", "source", "target")}
    designs = evaluation_designs(scenario, 4, sizes, 53)
    assert not scenario.target(designs["source"]).any()
    assert scenario.target(designs["target"]).all()


def test_evaluation_keeps_labels_out_of_prediction_and_excludes_observed_rows():
    points = np.array([[0.1], [0.2], [0.3]])
    query_counts = []

    def labels(x):
        query_counts.append(len(x))
        return x[:, 0]

    def predict(x):
        np.testing.assert_array_equal(x, points[1:])
        return np.zeros(len(x))

    evaluator = Evaluator({"target": points}, labels, normalization=0.5)
    for _ in range(2):
        metrics = evaluator.evaluate(predict, points[:1])
        assert metrics["mae_target"] == pytest.approx(0.25)
        assert metrics["r2_target"] < 0
    assert query_counts == [3]


def test_domain_weighting_and_continuous_acquisition():
    weights = observation_weights(25, 3)
    assert weights[:25].sum() == pytest.approx(0.8)
    assert weights[25:].sum() == pytest.approx(0.2)
    scenario = next(scenarios("ab", {"interpolation": (0.4, 0.6)}))
    goal = np.array([0.52, 0.83])
    observed = np.array([[0.1, 0.1], [0.51, 0.83]])

    def score(points):
        return 1 - np.square(points - goal).sum(axis=1)

    settings = {"sobol_points": 256, "local_starts": 3, "minimum_distance": 0.005}
    result = optimize_acquisition(score, scenario, observed, settings, seed=17)
    assert scenario.target(result.point)
    assert np.linalg.norm(observed - result.point, axis=1).min() >= 0.005
    np.testing.assert_allclose(result.point, goal, atol=1e-4)

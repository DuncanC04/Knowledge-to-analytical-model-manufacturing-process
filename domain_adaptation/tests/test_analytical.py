from pathlib import Path

import numpy as np
import pytest

from domain_adaptation.config import load_config
from domain_adaptation.domains import Bounds
from domain_adaptation.equations import parse_equation
from domain_adaptation.fitting import disagreement, rank_population
from domain_adaptation.generation_prompts import instructions_for
from domain_adaptation.population import audit_population_source, initial_population, literature_library


def test_restricted_grammar_and_structural_equivalence():
    first = parse_equation("a0 + a1 * x", ["x"], 8)
    second = parse_equation("x * a7 + a3", ["x"], 8)
    assert first.structure == second.structure
    for expression in ("np.exp(x)", "__import__('os')", "x[0]", "x if x else 0"):
        with pytest.raises(ValueError):
            parse_equation(expression, ["x"], 8)


def test_ordinary_fit_and_sample_variance():
    config = load_config(Path("configs/analytical_smoke.yaml"))
    x = np.arange(1, 7, dtype=float)[:, None]
    y = 3 + 2 * x[:, 0]
    models, rejected = rank_population(
        [{"expression": "a0 + a1*x"}, {"expression": "a0*x**2"}],
        ["x"], x, y, 4, x, config["fitting"], np.random.default_rng(10),
    )
    assert not rejected
    np.testing.assert_allclose(models[0].coefficients, [3, 2], atol=1e-8)
    np.testing.assert_allclose(
        disagreement(models, x), (models[0].predict(x) - models[1].predict(x))**2 / 2
    )

    # The two target observations enter the same loss as the first four.
    conflicting_values = y.copy()
    conflicting_values[-2:] += 3
    models, rejected = rank_population(
        [{"expression": "a0 + a1*x"}], ["x"], x, conflicting_values, 4, x,
        config["fitting"], np.random.default_rng(10),
    )
    assert not rejected
    expected = np.linalg.lstsq(np.column_stack((np.ones(len(x)), x)), conflicting_values,
                               rcond=None)[0]
    np.testing.assert_allclose(models[0].coefficients, expected, atol=1e-8)


@pytest.mark.parametrize("legacy", [False, True])
def test_refinement_observations_and_cache(tmp_path, legacy):
    config = load_config(Path("configs/analytical_smoke.yaml"))
    config["data"] = {"inputs": {"x": "Input"}, "outputs": {"y": "Output"}}
    config["generation"].update(initial_candidates=1, initial_refinement_candidates=1)
    if legacy:
        config["llm"].update(prompt_profile="legacy", maximum_parameters=12)
    points = np.linspace(0, 1, 25)[:, None]
    values = 10 + points[:, 0]
    bounds = Bounds(np.array([1.0]), np.array([2.0]))
    requests = []

    def generate(request):
        requests.append(request)
        return [{"expression": "a0 + a1*x"}]

    arguments = dict(
        scenario_id="x-interpolation", output="y", bounds=bounds,
        normalized_source=points, values=values, context=[], artifact_root=tmp_path,
    )
    library = literature_library(generate, "y", {"x": "Input"}, [], config, tmp_path / "llm_cache")
    artifact = initial_population(generate, library, config, **arguments)
    assert "source_observations" not in requests[0]
    assert [len(request["source_observations"]) for request in requests[1:]] == [25] * 3
    if legacy:
        assert "source_adjusted_r2" in requests[1]["retained"][0]
        assert "source adjusted R²" in instructions_for(requests[1], "default")
        initial_prompt = instructions_for(requests[0], "default")
        assert "a11" in initial_prompt
        assert "full additive quadratic" in initial_prompt
        assert "pairwise interactions" in initial_prompt
    assert len(artifact["history"]) == 4
    assert initial_population(generate, library, config, **arguments) == artifact
    assert len(requests) == 4
    audit_population_source(artifact, bounds, points, values, 25)
    with pytest.raises(ValueError, match="provenance"):
        audit_population_source(artifact, bounds, points, values + 1, 25)


def test_legacy_profile_keeps_pilot_splits_and_accepts_archived_quadratic():
    original = load_config(Path("configs/mrr_pilot_live.yaml"))
    legacy = load_config(Path("configs/mrr_pilot_legacy.yaml"))
    for section in ("data", "domains", "sampling", "evaluation", "smoke", "acquisition", "generation"):
        assert legacy[section] == original[section]
    assert legacy["pilot"]["scenarios"] == original["pilot"]["scenarios"]
    expression = (
        "a0 + a1*WS + a2*P + a3*F + a4*SS + a5*WS**2 + a6*P**2 + a7*F**2 + a8*SS**2"
    )
    assert len(parse_equation(
        expression, legacy["data"]["inputs"], legacy["fitting"]["maximum_parameters"]
    ).parameters) == 9

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from domain_adaptation.config import load_config
from domain_adaptation.domains import Bounds, Scenario
from domain_adaptation import smoke


def test_coefficient_acquisition_uses_its_own_models_when_refinement_is_enabled(monkeypatch):
    config = load_config(Path("configs/analytical_smoke.yaml"))
    config["smoke"].update(acquisitions=2, acquisition_method="coefficient_disagreement")
    points = np.zeros((25, 4))
    values = np.ones(25)
    evaluator = SimpleNamespace(normalization=1, evaluate=lambda *_: {})
    oracle = SimpleNamespace(
        bounds=Bounds(np.zeros(4), np.ones(4)), dataset_id="fixture",
        query_counts=Counter(), observe_target=lambda *_: np.ones(1),
    )
    gp = SimpleNamespace(predict=lambda x: np.zeros(len(x)))
    selected_scores = []

    def optimize(score, scenario, observed, settings, seed):
        point = np.full((1, 4), 0.5)
        selected_scores.append(score(point)[0])
        return SimpleNamespace(point=point[0], score=0, successful_starts=1, fallback=False)

    monkeypatch.setattr(smoke, "audit_population_source", lambda *_: None)
    monkeypatch.setattr(smoke, "probe_design", lambda *_: points)
    monkeypatch.setattr(smoke, "fit_gp", lambda *_: gp)
    coefficient = SimpleNamespace(score=1, candidate={})
    refined = SimpleNamespace(score=2, candidate={})
    monkeypatch.setattr(smoke, "rank_population", lambda *args: ([coefficient] * 2, []))
    monkeypatch.setattr(smoke, "select_diverse", lambda models, *_: models)
    monkeypatch.setattr(smoke, "diagnostics", lambda *_: {})
    monkeypatch.setattr(smoke, "disagreement", lambda models, x: np.full(len(x), models[0].score))
    monkeypatch.setattr(smoke, "optimize_acquisition", optimize)

    smoke.run_gp_smoke(
        config, oracle, Scenario("P-interpolation", (1,), "interpolation", 0.4, 0.6),
        lambda *_: {"candidates": []}, lambda **_: ([refined] * 2, []),
        (points, values, evaluator),
    )
    assert selected_scores == [1, 1]

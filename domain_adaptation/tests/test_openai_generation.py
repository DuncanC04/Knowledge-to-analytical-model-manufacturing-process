import json
from pathlib import Path

import pytest

from domain_adaptation.config import load_config
from domain_adaptation.openai_generation import OpenAIGenerator, OpenAIHTTPError


def test_live_budget_reserves_before_call_and_records_usage(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    config = load_config(Path("configs/mrr_pilot_live.yaml"))
    settings = config["llm"]
    ledger = tmp_path / "usage.json"
    provider = OpenAIGenerator(settings, ledger)
    requests = []

    def fake_request(path, payload=None):
        requests.append(path)
        if not payload:
            return {}
        assert json.loads(payload)["reasoning"] == {"effort": "none"}
        assert json.loads(ledger.read_text())[0]["status"] == "reserved"
        return {
            "model": settings["model"], "status": "completed",
            "usage": {"input_tokens": 200, "output_tokens": 100},
            "output": [{"content": [{"type": "output_text", "text": '{"equations": []}'}]}],
        }

    monkeypatch.setattr(provider, "_request", fake_request)
    provider.check_authentication()
    assert not ledger.exists()
    assert provider._generate_batch({"phase": "literature_only"}) == []
    assert json.loads(ledger.read_text())[0]["usd"] == pytest.approx(0.00007)
    settings["budget_usd"] = 0.00001
    with pytest.raises(RuntimeError, match="budget exhausted"):
        provider._generate_batch({"phase": "initial_refinement"})
    assert requests == ["/models/gpt-6-luna", "/responses"]


def test_model_lookup_uses_configured_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://us.api.openai.com/v1/")
    provider = OpenAIGenerator({"model": "gpt-6-luna"}, tmp_path / "usage.json")

    def stop_at_request(request, **kwargs):
        assert request.full_url == "https://us.api.openai.com/v1/models/gpt-6-luna"
        raise TimeoutError

    monkeypatch.setattr("domain_adaptation.openai_generation.urlopen", stop_at_request)
    with pytest.raises(RuntimeError, match="connection failed"):
        provider.check_authentication()


def test_short_batches_are_topped_up_and_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    provider = OpenAIGenerator({"candidates_per_request": 2}, tmp_path / "usage.json")
    requests = []

    def generate(batch):
        requests.append(batch)
        return [{"expression": f"x + {batch['batch']}"}]

    monkeypatch.setattr(provider, "_generate_batch", generate)
    request = {"count": 3, "phase": "literature_only"}
    candidates = provider(request)
    assert len(candidates) == 3
    assert [batch["count"] for batch in requests] == [2, 2, 1]
    assert requests[-1]["exclude_expressions"] == ["x + 1", "x + 2"]
    assert provider(request) == candidates
    assert len(requests) == 3


def test_rejected_sequential_request_is_logged_and_can_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-value")
    settings = load_config(Path("configs/mrr_pilot_legacy.yaml"))["llm"]
    ledger = tmp_path / "usage.json"
    provider = OpenAIGenerator(settings, ledger)

    def reject(path, payload):
        raise OpenAIHTTPError(400)

    monkeypatch.setattr(provider, "_request", reject)
    with pytest.raises(ValueError, match="HTTP 400"):
        provider._generate_batch({"phase": "sequential_refinement"})
    assert json.loads(ledger.read_text())[0]["status"] == "http_400"
    with pytest.raises(OpenAIHTTPError):
        provider._generate_batch({"phase": "literature_only"})

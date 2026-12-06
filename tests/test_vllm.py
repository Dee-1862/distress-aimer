"""The vLLM provider: local-only address, request shape and model fingerprints."""

import pytest

from prey_sim.llm_backend import APIBackend
from prey_sim.rung3 import model_digests
from prey_sim.vllm_client import VLLMClient


class FakeVLLM:
    """Stand-in for VLLMClient with the same chat signature."""

    def chat(self, model, system, user, output_cap, json_mode=False):
        """Return a perception-shaped JSON answer."""
        return (
            '{"valence": 0.0, "arousal": 0.0, "dominance": 0.0, '
            '"hedging_rate": 0.2, "reply_length": 0.8, "slot_cues": {"a": 0}}',
            10,
            5,
        )


def test_vllm_refuses_a_remote_server():
    """Text must not leave the node."""
    with pytest.raises(ValueError):
        VLLMClient("https://example.com/v1")
    assert VLLMClient("http://127.0.0.1:8000/v1").base_url == "http://127.0.0.1:8000/v1"


def test_vllm_provider_perceives_through_the_chat_endpoint():
    """APIBackend routes vllm calls to the local client and records usage."""
    backend = APIBackend("vllm", ["a"], model="prey-user", client=FakeVLLM())
    features = backend.perceive("hello")
    assert features.valence == 0.0
    assert features.slot_cues == [0.0]
    assert backend.provider_usage == [(10, 5)]


class VolatileList:
    """Mimics vLLM 0.33: created and permission are rebuilt on every request."""

    calls = 0

    def models(self):
        """Return one model card with fresh per-request fields."""
        VolatileList.calls += 1
        n = VolatileList.calls
        return [
            {
                "id": "prey-user",
                "object": "model",
                "created": 1000 + n,
                "owned_by": "vllm",
                "root": "Qwen/Qwen2.5-7B-Instruct",
                "parent": None,
                "max_model_len": 8192,
                "permission": [{"id": f"modelperm-{n}", "created": 1000 + n}],
            }
        ]


def test_vllm_model_digest_is_stable(monkeypatch, tmp_path):
    """Prepare and score agree although vLLM rebuilds the card per request."""
    ref = tmp_path / "models--Qwen--Qwen2.5-7B-Instruct" / "refs"
    ref.mkdir(parents=True)
    (ref / "main").write_text("abc123")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("prey_sim.rung3.VLLMClient", lambda: VolatileList())
    first = model_digests(["vllm:prey-user"])
    assert model_digests(["vllm:prey-user"]) == first
    # A different weights revision is a different model.
    (ref / "main").write_text("def456")
    assert model_digests(["vllm:prey-user"]) != first

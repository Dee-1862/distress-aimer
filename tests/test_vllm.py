"""The vLLM provider: local-only address, request shape and model fingerprints."""

import hashlib
import json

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


class FakeList:
    """Stand-in for VLLMClient.models."""

    def models(self):
        """Return one served model."""
        return [{"id": "prey-user", "created": 1}]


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


def test_vllm_model_digest_is_stable(monkeypatch):
    """The pre-registration can fingerprint a served model."""
    monkeypatch.setattr("prey_sim.rung3.VLLMClient", lambda: FakeList())
    expected = hashlib.sha256(
        json.dumps({"id": "prey-user", "created": 1}, sort_keys=True).encode()
    ).hexdigest()
    assert model_digests(["vllm:prey-user"]) == {"vllm:prey-user": expected}

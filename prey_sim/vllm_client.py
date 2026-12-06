"""Minimal client for a local vLLM OpenAI-compatible server, stdlib only.

vLLM exposes the OpenAI chat-completions API. This client exists so the project
environment does not need the `openai` package, and so the same local-only rule as the
Ollama client applies: the server must be on this machine.

Inputs:
    A chat request and a model served by vLLM.
Outputs:
    Reply text and the token counts the server reports.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "http://127.0.0.1:8000/v1"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
TIMEOUT_SECONDS = 600
DEFAULT_KEY = "EMPTY"


def require_local_url(base_url: str) -> str:
    """Refuse a vLLM server that is not on this machine.

    Inputs:
        base_url: Server address ending in /v1.
    Outputs:
        The address without a trailing slash. Raises ValueError if remote.
    """
    host = urllib.parse.urlparse(base_url).hostname
    if host not in LOCAL_HOSTS:
        raise ValueError(f"only a local vLLM server is allowed, not {base_url}")
    return base_url.rstrip("/")


class VLLMClient:
    """Talks to a vLLM server on this machine.

    Inputs:
        base_url: Server address, read from PREY_VLLM_URL when None.
        api_key: Bearer token, read from PREY_VLLM_KEY when None. vLLM accepts a
            placeholder unless the server was started with a real key.
    Outputs:
        A client.
    """

    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        """Resolve and check the address.

        Inputs:
            base_url: Server address, read from PREY_VLLM_URL when None.
            api_key: Bearer token, read from PREY_VLLM_KEY when None.
        Outputs:
            None.
        """
        if base_url is None:
            base_url = os.environ.get("PREY_VLLM_URL", DEFAULT_URL)
        self.base_url = require_local_url(base_url)
        self.api_key = api_key or os.environ.get("PREY_VLLM_KEY", DEFAULT_KEY)

    def _headers(self) -> dict[str, str]:
        """Build the request headers.

        Inputs:
            None.
        Outputs:
            Header mapping with the bearer token.
        """
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _get(self, path: str) -> dict:
        """GET a JSON document from the server.

        Inputs:
            path: Endpoint below the base URL, for example "/models".
        Outputs:
            Parsed JSON.
        """
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        request = urllib.request.Request(
            f"{self.base_url}{path}", headers=self._headers()
        )
        with opener.open(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))

    def models(self) -> list[dict]:
        """List the models the server is serving.

        Inputs:
            None.
        Outputs:
            The `data` list of the /models answer.
        """
        return list(self._get("/models").get("data", []))

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        output_cap: int,
        json_mode: bool = False,
    ) -> tuple[str, int, int]:
        """Request one completion.

        Inputs:
            model: Served model name.
            system: System instruction.
            user: User content.
            output_cap: Largest number of output tokens.
            json_mode: Whether to ask for a JSON object.
        Outputs:
            Reply text, prompt tokens and completion tokens.
        """
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            # Match the Ollama client's intent: greedy, no repetition penalty, fixed seed.
            # The model's own generation_config.json would otherwise inject a penalty.
            "temperature": 0,
            "top_p": 1.0,
            "top_k": -1,
            "repetition_penalty": 1.0,
            "seed": 0,
            "max_tokens": output_cap,
            "stream": False,
        }
        if json_mode and os.environ.get("PREY_VLLM_JSON", "1") != "0":
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"vLLM error {error.code}: {detail}") from error
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        return (
            text,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

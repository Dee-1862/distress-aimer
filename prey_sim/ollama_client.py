"""Minimal client for a local Ollama server, using only the standard library.

Inputs:
    A chat request.
Outputs:
    The reply text and the token counts Ollama reports.
"""

import json
import os
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11434"
LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")
TIMEOUT_SECONDS = 300
CONTEXT_WINDOW = 8192


def require_local_model(model: str) -> None:
    """Refuse Ollama cloud models, which would send text off this machine.

    Inputs:
        model: Ollama model name.
    Outputs:
        None. Raises ValueError for a cloud model.
    """
    tag = model.split(":")[-1]
    if tag == "cloud" or tag.endswith("-cloud"):
        raise ValueError(f"{model} is a cloud model, choose a local one")


class OllamaClient:
    """Talks to an Ollama server on this machine.

    Inputs:
        base_url: Server address, read from PREY_OLLAMA_URL when None.
    Outputs:
        A client.
    """

    def __init__(self, base_url: str | None = None) -> None:
        """Check that the address is local.

        Inputs:
            base_url: Server address, read from PREY_OLLAMA_URL when None.
        Outputs:
            None.
        """
        if base_url is None:
            base_url = os.environ.get("PREY_OLLAMA_URL", DEFAULT_URL)
        if urllib.parse.urlparse(base_url).hostname not in LOCAL_HOSTS:
            raise ValueError(f"only a local Ollama server is allowed, not {base_url}")
        self.base_url = base_url.rstrip("/")
        self.context_window = CONTEXT_WINDOW

    def ollama_chat(
        self, model: str, system: str, user: str, output_cap: int, json_mode: bool
    ) -> tuple[str, int, int]:
        """Request one completion.

        Inputs:
            model: Local model name.
            system: System instruction.
            user: User content.
            output_cap: Largest number of output tokens.
            json_mode: Whether to require a JSON answer.
        Outputs:
            Reply text, prompt tokens and completion tokens.
        """
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            # Thinking would spend the output cap before any answer appears.
            "think": False,
            "options": {
                "num_predict": output_cap,
                "num_ctx": self.context_window,
                "temperature": 0,
                "seed": 0,
            },
        }
        if json_mode:
            payload["format"] = "json"
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        # An empty proxy map keeps localhost traffic away from any system proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"Ollama error {error.code}: {detail}") from error
        return (
            data["message"]["content"],
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
        )

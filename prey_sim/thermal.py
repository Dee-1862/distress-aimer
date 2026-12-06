"""Keep long local runs gentle on a laptop.

Before each model call the GPU temperature is read, and the run pauses when it is too
high. After a model loads, it must sit entirely in GPU memory: a model that spills
into system memory or the page file stops the run.

Inputs:
    nvidia-smi and the local Ollama server.
Outputs:
    An Ollama client that waits when hot and refuses to spill.
"""

import json
import logging
import os
import subprocess
import time
import urllib.request
from collections.abc import Callable

from prey_sim.ollama_client import OllamaClient

logger = logging.getLogger("prey_sim.thermal")

# Set PREY_THERMAL=off on a cluster, where the scheduler owns the GPU. The laptop guard
# pauses at a temperature that a shared GPU node may legitimately exceed, and it reads
# whichever GPU the job happens to see.
THERMAL_ENV = "PREY_THERMAL"


def thermal_guard_enabled() -> bool:
    """Report whether the laptop temperature guard should run.

    Inputs:
        None.
    Outputs:
        False when PREY_THERMAL is off/0/false/no, True otherwise.
    """
    value = os.environ.get(THERMAL_ENV, "on").strip().lower()
    return value not in {"off", "0", "false", "no"}


def make_local_client() -> OllamaClient:
    """Build the local Ollama client appropriate to this machine.

    Inputs:
        None.
    Outputs:
        A guarded client on a laptop, a plain one when the guard is switched off.
    """
    if thermal_guard_enabled():
        return GuardedOllamaClient()
    logger.info("thermal guard off; using the plain Ollama client")
    return OllamaClient()

# Well under the 87 C target temperature this GPU reports.
PAUSE_AT_CELSIUS = 78
RESUME_AT_CELSIUS = 68
# A short rest after every call lowers the average load.
REST_SECONDS = 0.15
POLL_SECONDS = 10.0
# Smaller than the default, so two models fit in 8 GB with room to spare.
CONTEXT_WINDOW = 4096


class SpillError(RuntimeError):
    """Raised when a model is not entirely on the GPU.

    Inputs:
        A message string.
    Outputs:
        An exception instance.
    """


def gpu_temperature() -> float:
    """Read the GPU temperature.

    Inputs:
        None.
    Outputs:
        Degrees Celsius. Raises if it cannot be read, so the guard never goes blind.
    """
    answer = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    return float(answer.stdout.split()[0])


def wait_until_cool(
    read: Callable[[], float] = gpu_temperature,
    sleep: Callable[[float], None] = time.sleep,
) -> float:
    """Pause while the GPU is hot.

    Inputs:
        read: Temperature reader.
        sleep: Sleep function.
    Outputs:
        Seconds spent waiting.
    """
    temperature = read()
    if temperature < PAUSE_AT_CELSIUS:
        return 0.0
    logger.warning("GPU at %.0f C, pausing to cool", temperature)
    waited = 0.0
    while temperature > RESUME_AT_CELSIUS:
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS
        temperature = read()
    return waited


def spilled_models(listing: dict) -> list[str]:
    """Find loaded models that are only partly in GPU memory.

    Inputs:
        listing: Answer of the Ollama /api/ps endpoint.
    Outputs:
        Names of the spilled models.
    """
    return [m["name"] for m in listing["models"] if m["size_vram"] < m["size"]]


class GuardedOllamaClient(OllamaClient):
    """An Ollama client with a temperature guard and a GPU-only check.

    Inputs:
        None.
    Outputs:
        A client.
    """

    def __init__(self) -> None:
        """Start with the smaller context window.

        Inputs:
            None.
        Outputs:
            None.
        """
        super().__init__()
        self.context_window = CONTEXT_WINDOW
        self.calls = 0
        self.seconds_cooling = 0.0
        self.hottest = 0.0

    def ollama_chat(
        self, model: str, system: str, user: str, output_cap: int, json_mode: bool
    ) -> tuple[str, int, int]:
        """Cool if needed, call the model, then check where it is loaded.

        Inputs:
            model: Local model name.
            system: System instruction.
            user: User content.
            output_cap: Output limit.
            json_mode: JSON flag.
        Outputs:
            Reply text and token counts.
        """
        self.seconds_cooling += wait_until_cool(self._read_temperature)
        answer = super().ollama_chat(model, system, user, output_cap, json_mode)
        # Checking the first calls and then periodically keeps the overhead small.
        if self.calls < 4 or self.calls % 200 == 0:
            self.require_on_gpu()
        self.calls += 1
        time.sleep(REST_SECONDS)
        return answer

    def require_on_gpu(self) -> None:
        """Stop if any loaded model has spilled out of GPU memory.

        Inputs:
            None.
        Outputs:
            None. Raises SpillError.
        """
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{self.base_url}/api/ps", timeout=30) as response:
            listing = json.loads(response.read().decode("utf-8"))
        spilled = spilled_models(listing)
        if spilled:
            raise SpillError(f"not fully on the GPU: {spilled}. Close other GPU apps.")

    def _read_temperature(self) -> float:
        """Read and remember the temperature.

        Inputs:
            None.
        Outputs:
            Degrees Celsius.
        """
        temperature = gpu_temperature()
        self.hottest = max(self.hottest, temperature)
        return temperature

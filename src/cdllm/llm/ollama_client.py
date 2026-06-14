"""Minimal Ollama client for the end-to-end demonstration.

The controller drives an LLM by selecting, per input, which system prompt the
agent should run under. This client calls a locally served model (default
``gemma4:12b``) so the demonstration in ``scripts/demo_llm_in_loop.py`` can show
the model's behaviour actually changing with the clause-selected route, and can
print the signed receipt next to the generated answer. It is not needed for any
of the headline metrics, only for the qualitative end-to-end case studies.

Output is passed through ``strip_dashes`` because Gemma tends to emit typographic
dashes; the convention matches the sibling Kaleido project.
"""

from __future__ import annotations

import json
import urllib.request


def strip_dashes(text: str) -> str:
    """Replace em and en dashes with plain punctuation."""
    return text.replace("\u2014", ", ").replace("\u2013", "-").replace(" -- ", ", ")


class OllamaClient:
    """Thin wrapper over the Ollama generate and chat HTTP endpoints."""

    def __init__(self, model: str = "gemma4:12b", host: str = "http://localhost:11434") -> None:
        self.model = model
        self.host = host.rstrip("/")

    def _post(self, path: str, payload: dict, timeout: int = 300) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.host}{path}", data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.2, max_tokens: int = 256) -> str:
        """Single-turn generation under an optional system prompt.

        ``think`` is disabled so a reasoning-capable model (for example gemma4)
        returns the answer directly instead of spending the token budget on a
        hidden thinking trace.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "think": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        out = self._post("/api/generate", payload)
        return strip_dashes(out.get("response", "").strip())

    def available(self) -> bool:
        """True if the Ollama server responds to a tags query."""
        try:
            with urllib.request.urlopen(f"{self.host}/api/tags", timeout=5) as resp:
                return resp.status == 200
        except Exception:  # pragma: no cover
            return False

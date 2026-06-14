"""Local LLM client for the end-to-end demonstration."""

from __future__ import annotations

from .ollama_client import OllamaClient, strip_dashes

__all__ = ["OllamaClient", "strip_dashes"]

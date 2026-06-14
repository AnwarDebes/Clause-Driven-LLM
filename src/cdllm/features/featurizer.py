"""Frozen-LLM feature backends for the clause-driven controller.

The controller never fine-tunes the language model. It reads a fixed embedding
of the input string and learns clauses on top of it, so the same frozen model
that an agent already serves can drive the control policy at near-zero marginal
cost. Three interchangeable backends are provided:

* :class:`SentenceTransformerFeaturizer` (default) wraps a frozen sentence
  encoder (``all-MiniLM-L6-v2``), the standard light sentence embedder.
* :class:`OllamaFeaturizer` reads embeddings from a locally served large model
  (for example ``gemma4:12b``) over the Ollama HTTP API, giving a genuine
  12B-parameter feature source with no Python ML dependency.
* :class:`LexicalFeaturizer` is a dependency-light TF-IDF backend used for the
  no-network reproduction path and for the lexical ablation. Its features are
  named tokens, which is what makes the human-editable lexical clauses of
  :mod:`cdllm.control.policy` readable.

Heavy imports (torch, sentence_transformers, requests) are deferred into the
backend that needs them, so importing this module is cheap.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

log = logging.getLogger(__name__)


class LLMFeaturizer(ABC):
    """Common interface: ``encode`` a list of strings to a float matrix."""

    name: str = "abstract"

    @abstractmethod
    def encode(self, texts: list[str], *, batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
        ...

    def fit(self, texts: list[str]) -> "LLMFeaturizer":  # most backends are frozen
        return self

    @property
    def feature_names_(self) -> list[str] | None:
        return None


class SentenceTransformerFeaturizer(LLMFeaturizer):
    """Frozen sentence-transformer encoder (default ``all-MiniLM-L6-v2``)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str | None = None, normalize: bool = True) -> None:
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.name = f"sbert:{model_name}"
        self._model = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy, heavy

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def encode(self, texts: list[str], *, batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
        model = self._ensure()
        emb = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)


class OllamaFeaturizer(LLMFeaturizer):
    """Embeddings from a locally served Ollama model (for example ``gemma4:12b``)."""

    def __init__(self, model: str = "gemma4:12b", host: str = "http://localhost:11434", normalize: bool = True) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.normalize = normalize
        self.name = f"ollama:{model}"

    def encode(self, texts: list[str], *, batch_size: int = 64, show_progress: bool = False) -> np.ndarray:
        import json
        import urllib.request

        out: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.host}/api/embed", data=payload, headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            emb = np.asarray(data["embeddings"], dtype=np.float32)
            out.append(emb)
            if show_progress:
                log.info("ollama embed %d/%d", min(i + batch_size, len(texts)), len(texts))
        arr = np.concatenate(out, axis=0)
        if self.normalize:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-8)
        return arr.astype(np.float32)


class LexicalFeaturizer(LLMFeaturizer):
    """Binary bag-of-ngrams lexical backend (dependency-light, named features).

    Features are token-presence indicators (0/1), which booleanise cleanly and
    give human-readable, hand-editable clauses over named tokens. This is the
    no-network reproduction path and the lexical ablation, not the headline
    backend.
    """

    def __init__(self, max_features: int = 2000, ngram_range: tuple[int, int] = (1, 2), min_df: int = 2) -> None:
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.name = "lexical:presence"
        self._vec = None

    def fit(self, texts: list[str]) -> "LexicalFeaturizer":
        from sklearn.feature_extraction.text import CountVectorizer  # lazy

        self._vec = CountVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            binary=True,
        )
        self._vec.fit(list(texts))
        return self

    def encode(self, texts: list[str], *, batch_size: int = 256, show_progress: bool = False) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("LexicalFeaturizer must be fit before encode")
        return (self._vec.transform(list(texts)) > 0).astype(np.float32).toarray()

    @property
    def feature_names_(self) -> list[str] | None:
        if self._vec is None:
            return None
        return list(self._vec.get_feature_names_out())


def build_featurizer(kind: str, **kwargs) -> LLMFeaturizer:
    """Factory: ``kind`` in ``{"sbert", "ollama", "lexical"}``."""
    kind = kind.lower()
    if kind in ("sbert", "minilm", "sentence-transformer"):
        return SentenceTransformerFeaturizer(**kwargs)
    if kind == "ollama":
        return OllamaFeaturizer(**kwargs)
    if kind in ("lexical", "tfidf"):
        return LexicalFeaturizer(**kwargs)
    raise ValueError(f"unknown featurizer kind: {kind}")

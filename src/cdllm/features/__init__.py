"""Feature extraction: frozen-LLM embeddings and booleanisation."""

from __future__ import annotations

from .binarize import Booleanizer, percentile_thresholds, thermometer_encode
from .featurizer import (
    LexicalFeaturizer,
    LLMFeaturizer,
    OllamaFeaturizer,
    SentenceTransformerFeaturizer,
    build_featurizer,
)

__all__ = [
    "Booleanizer",
    "thermometer_encode",
    "percentile_thresholds",
    "LLMFeaturizer",
    "SentenceTransformerFeaturizer",
    "OllamaFeaturizer",
    "LexicalFeaturizer",
    "build_featurizer",
]

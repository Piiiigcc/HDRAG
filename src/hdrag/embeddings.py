from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Sequence

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize as sklearn_normalize

from .config import Config
from .utils import ensure_dir, stable_hash


class TextEmbedder(ABC):
    """Minimal embedding interface shared by retrieval and evaluation."""

    name: str

    @abstractmethod
    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        raise NotImplementedError


@dataclass
class HashingEmbedder(TextEmbedder):
    n_features: int = 384
    name: str = "hashing-word-char"

    def __post_init__(self) -> None:
        # The deterministic hashing backend supports isolated algorithm verification.
        self._word = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            analyzer="word",
            ngram_range=(1, 2),
            norm=None,
        )
        self._char = HashingVectorizer(
            n_features=self.n_features,
            alternate_sign=False,
            analyzer="char_wb",
            ngram_range=(3, 5),
            norm=None,
        )

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        del batch_size
        values = [str(text) for text in texts]
        if not values:
            return np.empty((0, self.n_features), dtype=np.float32)
        word = self._word.transform(values)
        char = self._char.transform(values)
        matrix = word + char
        matrix = sklearn_normalize(matrix, norm="l2", copy=False)
        return matrix.toarray().astype(np.float32, copy=False)


class SentenceTransformerEmbedder(TextEmbedder):
    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        normalize_embeddings: bool = True,
        default_batch_size: int = 64,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for formal embeddings; install `.[embeddings]`."
            ) from exc
        selected_device = None if device == "auto" else device
        self._model = SentenceTransformer(model_id, device=selected_device)
        self._normalize = normalize_embeddings
        self._batch_size = default_batch_size
        self.name = model_id

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        values = [str(text) for text in texts]
        if not values:
            dimension = self._model.get_sentence_embedding_dimension()
            return np.empty((0, int(dimension)), dtype=np.float32)
        matrix = self._model.encode(
            values,
            batch_size=batch_size or self._batch_size,
            show_progress_bar=len(values) >= 1000,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
        )
        return np.asarray(matrix, dtype=np.float32)


class CachedEmbedder(TextEmbedder):
    """Content-addressed on-disk cache without changing embedding semantics."""

    def __init__(self, base: TextEmbedder, cache_dir: str | Path) -> None:
        self.base = base
        self.name = base.name
        self.cache_dir = ensure_dir(cache_dir)
        # SentenceTransformer inference and joblib writes are shared by
        # method-parallel experiment jobs. Serialize cache misses so two jobs
        # cannot encode or overwrite the same cache artifact concurrently.
        self._encode_lock = threading.Lock()

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        values = [str(text) for text in texts]
        if not values:
            return self.base.encode(values, batch_size=batch_size)
        key = stable_hash(self.name, *values, length=32)
        path = self.cache_dir / f"{key}.joblib"
        if path.exists():
            cached = joblib.load(path)
            return np.asarray(cached, dtype=np.float32)
        with self._encode_lock:
            if path.exists():
                cached = joblib.load(path)
                return np.asarray(cached, dtype=np.float32)
            matrix = self.base.encode(values, batch_size=batch_size)
            joblib.dump(matrix, path, compress=3)
            return matrix


def create_embedder(config: Config, purpose: str = "retrieval", cached: bool = True) -> TextEmbedder:
    section = config["embeddings"]
    backend = section.get("backend", "sentence_transformers")
    if backend == "sentence_transformers":
        model_key = "evaluation_model" if purpose == "evaluation" else "retrieval_model"
        base: TextEmbedder = SentenceTransformerEmbedder(
            section[model_key],
            device=section.get("device", "auto"),
            normalize_embeddings=bool(section.get("normalize", True)),
            default_batch_size=int(section.get("batch_size", 64)),
        )
    else:
        raise ValueError(f"Unsupported embedding backend: {backend}")
    if not cached:
        return base
    return CachedEmbedder(base, config.path("project", "cache_root") / "embeddings" / purpose)


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or query.ndim != 1:
        raise ValueError("Query must be one-dimensional and the embedding matrix must be two-dimensional")
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    row_norms = np.linalg.norm(matrix, axis=1)
    denominator = np.maximum(row_norms * max(query_norm, 1e-12), 1e-12)
    return (matrix @ query / denominator).astype(np.float32, copy=False)

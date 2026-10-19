from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Sequence

import joblib
import json
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize as sklearn_normalize

from .config import Config
from .utils import ensure_dir, stable_hash


class TextEmbedder(ABC):
    """Minimal embedding interface shared by retrieval and evaluation."""

    name: str

    def metadata(self) -> dict:
        return {"model_id": self.name}

    @abstractmethod
    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        raise NotImplementedError


@dataclass
class HashingEmbedder(TextEmbedder):
    n_features: int = 384
    name: str = "hashing-word-char"

    def __post_init__(self) -> None:
        # The hashing backend is deterministic, offline and intended for tests only.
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
        revision: str | None = None,
        max_seq_length: int | None = None,
        expected_dimension: int | None = None,
        expected_pooling: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for formal embeddings; install `.[embeddings]`."
            ) from exc
        selected_device = None if device == "auto" else device
        self._model = SentenceTransformer(model_id, device=selected_device, revision=revision)
        if max_seq_length is not None:
            self._model.max_seq_length = int(max_seq_length)
        self._revision = revision
        self._normalize = normalize_embeddings
        self._batch_size = default_batch_size
        self.name = model_id
        if expected_dimension is not None and self._model.get_sentence_embedding_dimension() != expected_dimension:
            raise ValueError(f"Embedding dimension differs from configured {expected_dimension}: {model_id}")
        if expected_pooling is not None:
            modules = [module for module in self._model._modules.values() if type(module).__name__ == "Pooling"]
            if len(modules) != 1:
                raise ValueError(f"Expected exactly one pooling module: {model_id}")
            pooling = modules[0].get_config_dict()
            active = {key for key, value in pooling.items() if key.startswith("pooling_mode_") and value is True}
            wanted = {"cls": "pooling_mode_cls_token", "mean": "pooling_mode_mean_tokens"}[expected_pooling]
            if active != {wanted}:
                raise ValueError(f"Embedding pooling differs from configured {expected_pooling}: {pooling}")

    def metadata(self) -> dict:
        modules = list(self._model._modules.values())
        transformer = modules[0] if modules else None
        model_config = getattr(getattr(transformer, "auto_model", None), "config", None)
        return {"model_id": self.name, "requested_revision": self._revision,
                "loaded_model_commit": getattr(model_config, "_commit_hash", None),
                "dimension": self._model.get_sentence_embedding_dimension(),
                "max_seq_length": self._model.max_seq_length,
                "pooling_configuration": [module.get_config_dict() for module in modules
                                           if type(module).__name__ == "Pooling"],
                "normalized": self._normalize}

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

    def metadata(self) -> dict:
        return self.base.metadata()

    def encode(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        values = [str(text) for text in texts]
        if not values:
            return self.base.encode(values, batch_size=batch_size)
        key = stable_hash(json.dumps(self.base.metadata(), sort_keys=True, default=str), *values, length=32)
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
            revision=section.get("evaluation_revision" if purpose == "evaluation" else "retrieval_revision"),
            max_seq_length=section.get("evaluation_max_seq_length" if purpose == "evaluation" else "retrieval_max_seq_length"),
            expected_dimension=section.get("evaluation_dimension" if purpose == "evaluation" else "retrieval_dimension"),
            expected_pooling=section.get("evaluation_pooling" if purpose == "evaluation" else "retrieval_pooling"),
        )
    else:
        raise ValueError(f"Unsupported embedding backend: {backend}")
    if not cached:
        return base
    return CachedEmbedder(base, config.path("project", "cache_root") / "embeddings" / purpose)


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or query.ndim != 1:
        raise ValueError("Expected a one-dimensional query and a two-dimensional matrix")
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    row_norms = np.linalg.norm(matrix, axis=1)
    denominator = np.maximum(row_norms * max(query_norm, 1e-12), 1e-12)
    return (matrix @ query / denominator).astype(np.float32, copy=False)

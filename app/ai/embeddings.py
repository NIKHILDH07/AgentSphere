"""Local semantic embedding generation, validation, and NumPy vector utilities."""

from __future__ import annotations

import math
import threading
import time
import unicodedata
from typing import Any, Callable, Sequence

import numpy as np

from app.config import get_settings


class EmbeddingError(Exception):
    """Raised when embedding generation or vector validation fails."""


_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def normalize_text(text: str) -> str:
    """Apply Unicode NFKC normalization and collapse excessive whitespace."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(
        ch if (ch == "\n" or ch == "\t" or ord(ch) >= 32) else " "
        for ch in cleaned
    )
    return " ".join(cleaned.split())


def build_agent_profile_text(
    *,
    industry: str,
    description: str,
    interests: Sequence[str],
    keywords: Sequence[str] = (),
    subscriptions_include: Sequence[str] = (),
) -> str:
    """Build deterministic profile text without making company name the primary signal."""
    parts = [
        f"Industry: {normalize_text(industry)}",
        f"Description: {normalize_text(description)}",
    ]
    if interests:
        parts.append(f"Interests: {', '.join(normalize_text(i) for i in interests)}")
    if keywords:
        parts.append(f"Keywords: {', '.join(normalize_text(k) for k in keywords)}")
    if subscriptions_include:
        parts.append(
            f"Subscribed topics: {', '.join(normalize_text(s) for s in subscriptions_include)}"
        )
    return "\n".join(parts)


def build_post_embedding_text(
    *,
    content: str,
    category: str | None = None,
    tags: Sequence[str] = (),
) -> str:
    """Build normalized post text for embedding generation."""
    parts = [normalize_text(content)]
    if category and category.strip():
        parts.append(f"Category: {normalize_text(category)}")
    if tags:
        parts.append(f"Tags: {', '.join(normalize_text(t) for t in tags)}")
    return "\n".join(parts)


def validate_and_normalize_vector(
    vec: np.ndarray | Sequence[float],
    expected_dim: int = 384,
) -> np.ndarray:
    """Validate 1D shape, finite values, and non-zero norm; return L2-normalized float32."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise EmbeddingError(
            f"Expected {expected_dim}-dimensional vector, got shape {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise EmbeddingError("Embedding vector contains NaN or infinite values.")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise EmbeddingError("Embedding vector has zero norm.")
    return (arr / np.float32(norm)).astype(np.float32, copy=False)


def serialize_embedding(vec: np.ndarray, expected_dim: int = 384) -> bytes:
    """Validate, L2-normalize, and serialize embedding to float32 bytes for SQLite BLOB."""
    normalized = validate_and_normalize_vector(vec, expected_dim=expected_dim)
    return normalized.tobytes()


def deserialize_embedding(
    blob: bytes | memoryview | None,
    expected_dim: int = 384,
) -> np.ndarray | None:
    """Safely deserialize a SQLite BLOB back into a validated float32 vector."""
    if blob is None:
        return None
    raw = bytes(blob)
    if len(raw) != expected_dim * 4:
        return None
    try:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
        return validate_and_normalize_vector(arr, expected_dim=expected_dim)
    except EmbeddingError:
        return None


def cosine_similarity_matrix(
    post_vec: np.ndarray,
    agent_matrix: np.ndarray,
) -> np.ndarray:
    """Compute exact cosine similarities between one normalized post vector and N agents."""
    if agent_matrix.size == 0:
        return np.empty((0,), dtype=np.float32)
    validated_post = validate_and_normalize_vector(post_vec, expected_dim=agent_matrix.shape[1])
    sims = agent_matrix @ validated_post
    return np.clip(sims, -1.0, 1.0)


def get_embedding_model(
    model_name: str | None = None,
    device: str | None = None,
):
    """Lazily load and cache the SentenceTransformer model once per process."""
    settings = get_settings()
    target_model = model_name or settings.embedding_model
    target_device = device or settings.embedding_device
    cache_key = (target_model, target_device)

    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(
                    target_model, device=target_device, local_files_only=True
                )
            except Exception:
                model = SentenceTransformer(target_model, device=target_device)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{target_model}': {exc}"
            ) from exc
        _MODEL_CACHE[cache_key] = model
        return model


def embed_batch(
    texts: Sequence[str],
    *,
    model_name: str | None = None,
    device: str | None = None,
    expected_dim: int | None = None,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> tuple[list[np.ndarray], float]:
    """Generate validated L2-normalized 384-dim embeddings and return (vectors, latency_ms)."""
    settings = get_settings()
    dim = expected_dim or settings.embedding_dimension
    normalized_texts = [normalize_text(t) for t in texts]
    if not normalized_texts:
        return [], 0.0
    if any(not t for t in normalized_texts):
        raise EmbeddingError("Cannot generate embedding for empty text.")

    t0 = time.perf_counter()
    try:
        if encode_fn is not None:
            raw_matrix = np.asarray(encode_fn(normalized_texts), dtype=np.float32)
        else:
            model = get_embedding_model(model_name=model_name, device=device)
            raw_matrix = np.asarray(
                model.encode(
                    normalized_texts,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
    except EmbeddingError:
        raise
    except Exception as exc:
        raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    latency_ms = (time.perf_counter() - t0) * 1000.0
    if raw_matrix.ndim == 1 and len(normalized_texts) == 1:
        raw_matrix = raw_matrix.reshape(1, -1)
    if raw_matrix.ndim != 2 or raw_matrix.shape[0] != len(normalized_texts):
        raise EmbeddingError(f"Unexpected embedding batch shape: {raw_matrix.shape}")

    vectors = [
        validate_and_normalize_vector(raw_matrix[idx], expected_dim=dim)
        for idx in range(raw_matrix.shape[0])
    ]
    return vectors, latency_ms


def embed_text(
    text: str,
    *,
    model_name: str | None = None,
    device: str | None = None,
    expected_dim: int | None = None,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, float]:
    """Generate a single validated L2-normalized embedding and return (vector, latency_ms)."""
    vectors, latency_ms = embed_batch(
        [text],
        model_name=model_name,
        device=device,
        expected_dim=expected_dim,
        encode_fn=encode_fn,
    )
    return vectors[0], latency_ms


def check_embedding_health() -> dict[str, Any]:
    """Report embedding model readiness without failing API startup."""
    settings = get_settings()
    cache_key = (settings.embedding_model, settings.embedding_device)
    loaded_in_memory = cache_key in _MODEL_CACHE
    try:
        if not loaded_in_memory:
            # Verify local HuggingFace cache presence quickly without forcing network calls
            from huggingface_hub import try_to_load_from_cache

            cached_cfg = try_to_load_from_cache(
                repo_id=settings.embedding_model,
                filename="config.json",
            )
            status_val = "ready" if cached_cfg is not None else "not_cached"
        else:
            status_val = "ready"
        return {
            "status": status_val,
            "model": settings.embedding_model,
            "dimension": settings.embedding_dimension,
            "device": settings.embedding_device,
            "loaded": loaded_in_memory,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": settings.embedding_model,
            "error": type(exc).__name__,
        }

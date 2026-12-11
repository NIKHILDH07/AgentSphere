"""Deterministic unit tests for embeddings math and hybrid relevance routing (mocked vectors)."""

import json
import numpy as np
import pytest

from app.ai.embeddings import (
    EmbeddingError,
    cosine_similarity_matrix,
    deserialize_embedding,
    serialize_embedding,
    validate_and_normalize_vector,
)
from app.ai.routing import (
    RoutingConfig,
    compute_feedback_score,
    compute_industry_score,
    compute_keyword_score,
    score_candidates,
)


def _unit_vec(index: int, weight_other: float = 0.0, other_idx: int = 1) -> np.ndarray:
    v = np.zeros(384, dtype=np.float32)
    v[index] = 1.0
    if weight_other:
        v[other_idx] = weight_other
    return validate_and_normalize_vector(v)


def test_embedding_validation_serialization_and_cosine() -> None:
    raw = np.full(384, 2.0, dtype=np.float32)
    normed = validate_and_normalize_vector(raw)
    assert normed.shape == (384,)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed), 1.0, atol=1e-5)

    blob = serialize_embedding(normed)
    assert len(blob) == 384 * 4
    restored = deserialize_embedding(blob)
    assert restored is not None
    assert np.allclose(normed, restored, atol=1e-6)

    # Invalid vectors rejected
    with pytest.raises(EmbeddingError):
        validate_and_normalize_vector(np.zeros(384, dtype=np.float32))
    with pytest.raises(EmbeddingError):
        validate_and_normalize_vector(np.ones(128, dtype=np.float32))
    bad_nan = np.ones(384, dtype=np.float32)
    bad_nan[0] = np.nan
    with pytest.raises(EmbeddingError):
        validate_and_normalize_vector(bad_nan)

    assert deserialize_embedding(b"corrupt") is None
    assert deserialize_embedding(None) is None

    # Cosine similarity matrix
    v1 = _unit_vec(0)
    v2 = _unit_vec(1)
    sims = cosine_similarity_matrix(v1, np.vstack([v1, v2]))
    assert np.isclose(sims[0], 1.0, atol=1e-6)
    assert np.isclose(sims[1], 0.0, atol=1e-6)


def test_keyword_word_boundary_and_phrase_matching() -> None:
    # "car" must NOT match "card" or "cashback"
    score_card, matched_card = compute_keyword_score(
        post_text="Get 5% discount with credit card and cashback offers.",
        interests=["car"],
        keywords=["car"],
    )
    assert score_card == 0.0
    assert matched_card == []

    # Multi-word phrase & plural inflection matching
    score_food, matched_food = compute_keyword_score(
        post_text="Swiggy is offering 5% off all food deliveries during Diwali.",
        interests=["Food delivery", "Delivery discounts", "Food delivery"],  # duplicate handled
        keywords=["diwali"],
    )
    assert 0.0 < score_food <= 1.0
    assert "Food delivery" in matched_food
    assert "diwali" in matched_food


def test_industry_compatibility_and_feedback_bounds() -> None:
    rel_score, rel_matches = compute_industry_score(
        post_text="5% off all food deliveries during Diwali with UPI checkout.",
        post_category="Promotion",
        agent_industry="Digital payments",
    )
    assert rel_score >= 0.85
    assert len(rel_matches) >= 1

    unrelated_score, unrelated_matches = compute_industry_score(
        post_text="5% off all food deliveries during Diwali.",
        post_category="Promotion",
        agent_industry="Automotive",
    )
    assert unrelated_score == 0.0
    assert unrelated_matches == []

    assert compute_feedback_score(0, 0) == 0.5
    assert compute_feedback_score(1, 0) == 0.6
    assert compute_feedback_score(0, 1) == 0.4


def test_routing_config_weight_validation() -> None:
    with pytest.raises(ValueError):
        RoutingConfig(semantic_weight=0.70, keyword_weight=0.20, industry_weight=0.15, feedback_weight=0.05)


def test_hybrid_scoring_exclusions_limits_and_deterministic_ranking() -> None:
    post_vec = _unit_vec(0)
    model_id = "sentence-transformers/all-MiniLM-L6-v2"

    agents = [
        {
            "id": "author-1",
            "name": "AuthorAgent",
            "industry": "Food delivery",
            "interests_json": json.dumps(["Food delivery"]),
            "keywords_json": json.dumps(["diwali"]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": serialize_embedding(_unit_vec(0)),
            "embedding_model": model_id,
            "is_active": 1,
        },
        {
            "id": "inactive-1",
            "name": "InactiveAgent",
            "industry": "Digital payments",
            "interests_json": json.dumps(["UPI"]),
            "keywords_json": json.dumps(["payment"]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": serialize_embedding(_unit_vec(0)),
            "embedding_model": model_id,
            "is_active": 0,
        },
        {
            "id": "excluded-1",
            "name": "ExcludedAgent",
            "industry": "Digital payments",
            "interests_json": json.dumps(["UPI"]),
            "keywords_json": json.dumps(["diwali"]),
            "subscriptions_include_json": json.dumps(["Food delivery"]),
            "subscriptions_exclude_json": json.dumps(["Food delivery"]),
            "embedding_blob": serialize_embedding(_unit_vec(0)),
            "embedding_model": model_id,
            "is_active": 1,
        },
        {
            "id": "missing-emb-1",
            "name": "NoEmbedAgent",
            "industry": "Digital payments",
            "interests_json": json.dumps(["UPI"]),
            "keywords_json": json.dumps([]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": None,
            "embedding_model": None,
            "is_active": 1,
        },
        {
            "id": "winner-b",
            "name": "WinnerB",
            "industry": "Digital payments",
            "interests_json": json.dumps(["Food delivery", "Diwali"]),
            "keywords_json": json.dumps(["discount"]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": serialize_embedding(_unit_vec(0)),
            "embedding_model": model_id,
            "is_active": 1,
        },
        {
            "id": "winner-a",
            "name": "WinnerA",
            "industry": "Digital payments",
            "interests_json": json.dumps(["Food delivery", "Diwali"]),
            "keywords_json": json.dumps(["discount"]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": serialize_embedding(_unit_vec(0)),
            "embedding_model": model_id,
            "is_active": 1,
        },
        {
            "id": "low-1",
            "name": "LowAgent",
            "industry": "Automotive",
            "interests_json": json.dumps(["Motorcycles"]),
            "keywords_json": json.dumps(["ev"]),
            "subscriptions_include_json": json.dumps([]),
            "subscriptions_exclude_json": json.dumps([]),
            "embedding_blob": serialize_embedding(_unit_vec(1)),
            "embedding_model": model_id,
            "is_active": 1,
        },
    ]

    cfg = RoutingConfig(max_recipients=1, threshold=0.60)
    decisions, _ = score_candidates(
        post_id="p1",
        author_agent_id="author-1",
        post_content="5% discount on food delivery during Diwali",
        post_category="Promotion",
        post_tags=["Diwali"],
        post_vec=post_vec,
        agents=agents,
        config=cfg,
    )
    by_id = {d.agent_id: d for d in decisions}

    assert by_id["author-1"].outcome == "source_agent"
    assert by_id["author-1"].final_score is None
    assert by_id["inactive-1"].outcome == "inactive_agent"
    assert by_id["excluded-1"].outcome == "explicit_exclusion"
    assert by_id["missing-emb-1"].outcome == "embedding_unavailable"
    assert by_id["low-1"].outcome == "below_threshold"

    # Deterministic tie-break by agent_id ASC ("winner-a" before "winner-b") with max_recipients=1
    assert by_id["winner-a"].outcome == "notified"
    assert by_id["winner-b"].outcome == "recipient_limit"
    expected_final = round(0.60 * 1.0 + 0.20 * 1.0 + 0.15 * 0.95 + 0.05 * 0.50, 6)
    assert by_id["winner-a"].final_score == expected_final

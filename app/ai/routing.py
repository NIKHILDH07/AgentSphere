"""Hybrid semantic relevance-routing engine for AgentSphere."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import sqlite3
import time
from typing import Any, Sequence
from uuid import uuid4

import numpy as np

from app.ai.embeddings import (
    cosine_similarity_matrix,
    deserialize_embedding,
    normalize_text,
)
from app.config import DEFAULT_INDUSTRY_RELATIONSHIPS, get_settings
from app.db import db_session, utc_now_iso

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _stem_token(token: str) -> str:
    """Apply conservative inflection normalization while keeping distinct words separate."""
    t = token.lower()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed") and not t.endswith("eed"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize_normalized(text: str) -> list[str]:
    """Return lowercase alphanumeric tokens from normalized text."""
    return _TOKEN_RE.findall(normalize_text(text).lower())


def _stemmed_tokens(text: str) -> list[str]:
    return [_stem_token(tok) for tok in tokenize_normalized(text)]


def term_matches_text(term: str, raw_tokens: Sequence[str], stemmed_tokens: Sequence[str]) -> bool:
    """Word-boundary and multi-word phrase match supporting simple plurals safely."""
    term_raw = tokenize_normalized(term)
    if not term_raw:
        return False
    term_stem = [_stem_token(t) for t in term_raw]
    n = len(term_raw)
    if n == 1:
        target_raw = term_raw[0]
        target_stem = term_stem[0]
        # Exact token match or stemmed inflection match (e.g. "car" never matches "card")
        return target_raw in raw_tokens or target_stem in stemmed_tokens

    # Multi-word contiguous phrase match
    for idx in range(len(raw_tokens) - n + 1):
        if list(raw_tokens[idx : idx + n]) == term_raw:
            return True
        if list(stemmed_tokens[idx : idx + n]) == term_stem:
            return True
    return False


@dataclass(frozen=True)
class RoutingConfig:
    semantic_weight: float = 0.60
    keyword_weight: float = 0.20
    industry_weight: float = 0.15
    feedback_weight: float = 0.05
    threshold: float = 0.60
    max_recipients: int = 20
    allow_subscription_override: bool = True
    expected_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    expected_embedding_dim: int = 384
    industry_relationships: dict[str, dict[str, Any]] = field(
        default_factory=lambda: DEFAULT_INDUSTRY_RELATIONSHIPS
    )

    def __post_init__(self) -> None:
        weights = [
            self.semantic_weight,
            self.keyword_weight,
            self.industry_weight,
            self.feedback_weight,
        ]
        if any(not math.isfinite(w) or w < 0.0 or w > 1.0 for w in weights):
            raise ValueError("All routing weights must be finite numbers in [0.0, 1.0].")
        if abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"Routing weights must sum to 1.0 (got {sum(weights):.6f}).")
        if not math.isfinite(self.threshold) or self.threshold < 0.0 or self.threshold > 1.0:
            raise ValueError("Relevance threshold must be in [0.0, 1.0].")
        if self.max_recipients < 1:
            raise ValueError("max_recipients must be at least 1.")

    def weights_dict(self) -> dict[str, float]:
        return {
            "semantic": self.semantic_weight,
            "keyword": self.keyword_weight,
            "industry": self.industry_weight,
            "feedback": self.feedback_weight,
        }

    @classmethod
    def from_settings(cls) -> "RoutingConfig":
        s = get_settings()
        return cls(
            semantic_weight=s.routing_semantic_weight,
            keyword_weight=s.routing_keyword_weight,
            industry_weight=s.routing_industry_weight,
            feedback_weight=s.routing_feedback_weight,
            threshold=s.routing_threshold,
            max_recipients=s.routing_max_recipients,
            allow_subscription_override=s.routing_allow_subscription_override,
            expected_embedding_model=s.embedding_model,
            expected_embedding_dim=s.embedding_dimension,
        )

    @classmethod
    def from_db_or_settings(cls, db_path: str | None = None) -> "RoutingConfig":
        """Load persisted runtime routing_config row if present, else fall back to env settings."""
        s = get_settings()
        try:
            with db_session(db_path) as conn:
                row = conn.execute("SELECT * FROM routing_config WHERE id = 1;").fetchone()
        except Exception:
            row = None
        if row is None:
            return cls.from_settings()
        return cls(
            semantic_weight=float(row["semantic_weight"]),
            keyword_weight=float(row["keyword_weight"]),
            industry_weight=float(row["industry_weight"]),
            feedback_weight=float(row["feedback_weight"]),
            threshold=float(row["relevance_threshold"]),
            max_recipients=int(row["max_recipients"]),
            allow_subscription_override=bool(row["allow_subscription_override"]),
            expected_embedding_model=s.embedding_model,
            expected_embedding_dim=s.embedding_dimension,
        )


def compute_keyword_score(
    *,
    post_text: str,
    interests: Sequence[str],
    keywords: Sequence[str],
    subscriptions_include: Sequence[str] = (),
    _post_tokens: Sequence[str] | None = None,
    _post_stemmed: Sequence[str] | None = None,
    _post_stemmed_set: set[str] | frozenset[str] | None = None,
) -> tuple[float, list[str]]:
    """Calculate bounded [0, 1] word-boundary keyword/phrase relevance and matched terms."""
    raw_tokens = list(_post_tokens) if _post_tokens is not None else tokenize_normalized(post_text)
    stemmed = list(_post_stemmed) if _post_stemmed is not None else [_stem_token(t) for t in raw_tokens]
    if not raw_tokens:
        return 0.0, []

    # Deduplicate candidate terms case-insensitively while preserving order
    unique_terms: list[str] = []
    seen: set[str] = set()
    for term in [*interests, *keywords, *subscriptions_include]:
        cleaned = normalize_text(term)
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            unique_terms.append(cleaned)

    if not unique_terms:
        return 0.0, []

    matched_exact: list[str] = []
    partial_hits = 0.0
    stemmed_post_set = (
        _post_stemmed_set
        if _post_stemmed_set is not None
        else (set(stemmed) - _STOPWORDS)
    )

    for term in unique_terms:
        if term_matches_text(term, raw_tokens, stemmed):
            matched_exact.append(term)
            continue
        # Soft credit for multi-word interests when at least one non-stopword token matches
        term_parts = [
            _stem_token(t) for t in tokenize_normalized(term) if t not in _STOPWORDS
        ]
        if len(term_parts) > 1 and any(part in stemmed_post_set for part in term_parts):
            partial_hits += 0.35

    effective_hits = len(matched_exact) + partial_hits
    denominator = float(min(max(len(unique_terms), 1), 3))
    score = min(1.0, effective_hits / denominator)
    return round(score, 6), matched_exact


def _extract_triggered_domains(
    *,
    post_text: str,
    post_category: str | None,
    relationships: dict[str, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Identify relationship domains whose trigger terms match the post once per post."""
    combined_post = f"{post_text} {post_category or ''}".strip()
    raw_tokens = tokenize_normalized(combined_post)
    stemmed = [_stem_token(t) for t in raw_tokens]
    triggered: list[tuple[str, dict[str, Any]]] = []
    for domain_name, domain_cfg in relationships.items():
        triggers = domain_cfg.get("triggers", [])
        if any(term_matches_text(trig, raw_tokens, stemmed) for trig in triggers):
            triggered.append((domain_name, domain_cfg.get("industries", {})))
    return triggered


def compute_industry_score(
    *,
    post_text: str,
    post_category: str | None,
    agent_industry: str,
    relationships: dict[str, dict[str, Any]] | None = None,
    _triggered_domains: Sequence[tuple[str, dict[str, Any]]] | None = None,
) -> tuple[float, list[str]]:
    """Score generic topic-to-industry compatibility without company-name hardcoding."""
    rel_map = relationships if relationships is not None else DEFAULT_INDUSTRY_RELATIONSHIPS
    triggered = (
        list(_triggered_domains)
        if _triggered_domains is not None
        else _extract_triggered_domains(
            post_text=post_text,
            post_category=post_category,
            relationships=rel_map,
        )
    )
    agent_ind_norm = normalize_text(agent_industry).lower()
    agent_ind_tokens_list = _stemmed_tokens(agent_industry)
    agent_ind_raw = tokenize_normalized(agent_industry)
    agent_ind_tokens = set(agent_ind_tokens_list) - _STOPWORDS

    best_score = 0.0
    matched_relations: list[str] = []

    # Direct industry-category mention in post text/category
    if post_category and term_matches_text(post_category, agent_ind_raw, agent_ind_tokens_list):
        best_score = max(best_score, 0.85)
        matched_relations.append(f"category:{normalize_text(post_category)}")

    for domain_name, industries in triggered:
        for ind_key, weight in industries.items():
            ind_tokens = set(_stemmed_tokens(str(ind_key))) - _STOPWORDS
            if str(ind_key).lower() in agent_ind_norm or (ind_tokens and ind_tokens.issubset(agent_ind_tokens)):
                score_val = float(max(0.0, min(1.0, float(weight))))
                if score_val > best_score:
                    best_score = score_val
                matched_relations.append(f"{domain_name} -> {ind_key} ({score_val:.2f})")

    return round(best_score, 6), matched_relations


def compute_feedback_score(
    positive_feedback: int,
    negative_feedback: int,
) -> float:
    """Calculate bounded Laplace-smoothed feedback score in (0, 1)."""
    pos = max(0, int(positive_feedback))
    neg = max(0, int(negative_feedback))
    return round((pos + 2.0) / (pos + neg + 4.0), 6)


def fetch_agent_feedback_counts(
    conn: sqlite3.Connection,
    *,
    agent_id: str,
    post_category: str | None,
    post_tags: Sequence[str],
) -> tuple[int, int, str]:
    """Fetch persisted explicit feedback counts (topic-matched if >=1, else agent-level)."""
    rows = conn.execute(
        """
        SELECT f.relevance_label, p.category, p.tags_json
        FROM feedback f
        JOIN notifications n ON n.id = f.notification_id
        JOIN posts p ON p.id = n.post_id
        WHERE f.agent_id = ?;
        """,
        (agent_id,),
    ).fetchall()

    if not rows:
        return 0, 0, "none"

    current_topics = {normalize_text(t).casefold() for t in post_tags if t.strip()}
    if post_category and post_category.strip():
        current_topics.add(normalize_text(post_category).casefold())

    topic_pos = 0
    topic_neg = 0
    total_pos = 0
    total_neg = 0

    for row in rows:
        label = row["relevance_label"]
        if label == "relevant":
            total_pos += 1
        elif label == "irrelevant":
            total_neg += 1

        if current_topics:
            hist_topics = {
                normalize_text(t).casefold() for t in json.loads(row["tags_json"] or "[]")
            }
            if row["category"]:
                hist_topics.add(normalize_text(row["category"]).casefold())
            if current_topics & hist_topics:
                if label == "relevant":
                    topic_pos += 1
                elif label == "irrelevant":
                    topic_neg += 1

    if topic_pos + topic_neg >= 1:
        return topic_pos, topic_neg, "topic"
    return total_pos, total_neg, "agent"


def _build_explanation(
    *,
    agent_name: str,
    outcome: str,
    reason_code: str,
    semantic_score: float | None,
    keyword_score: float | None,
    industry_score: float | None,
    feedback_score: float | None,
    final_score: float | None,
    threshold: float,
    matched_keywords: Sequence[str],
    matched_industries: Sequence[str],
    matched_subscriptions: Sequence[str],
    excluded_topics: Sequence[str] = (),
) -> str:
    if outcome == "source_agent":
        return f"{agent_name} was excluded because it authored this post."
    if outcome == "inactive_agent":
        return f"{agent_name} was excluded because the agent is currently inactive."
    if outcome == "explicit_exclusion":
        topics_str = ", ".join(excluded_topics)
        return (
            f"{agent_name} was excluded because its explicit topic exclusions "
            f"({topics_str}) override semantic relevance."
        )
    if outcome == "embedding_unavailable":
        return (
            f"{agent_name} was skipped because a compatible 384-dimensional embedding "
            f"is currently unavailable."
        )

    assert final_score is not None and semantic_score is not None
    assert keyword_score is not None and industry_score is not None and feedback_score is not None

    details: list[str] = [
        f"semantic={semantic_score:.3f}",
        f"keyword={keyword_score:.3f}",
        f"industry={industry_score:.3f}",
        f"feedback={feedback_score:.3f}",
        f"final={final_score:.4f} vs threshold={threshold:.2f}",
    ]
    if matched_keywords:
        details.append(f"matched keywords: {', '.join(matched_keywords[:5])}")
    if matched_industries:
        details.append(f"industry match: {', '.join(matched_industries[:2])}")
    if matched_subscriptions:
        details.append(f"subscription match: {', '.join(matched_subscriptions[:3])}")

    joined = "; ".join(details)
    if outcome == "notified":
        if reason_code == "EXPLICIT_SUBSCRIPTION_MATCH":
            return f"{agent_name} was notified via explicit topic subscription match ({joined})."
        return f"{agent_name} was notified because it met the relevance threshold ({joined})."
    if outcome == "recipient_limit":
        return f"{agent_name} qualified for relevance but was omitted due to the max_recipients limit ({joined})."
    return f"{agent_name} was excluded because its final score was below threshold ({joined})."


@dataclass
class EvaluatedCandidate:
    agent_id: str
    agent_name: str
    agent_industry: str
    semantic_score: float | None
    keyword_score: float | None
    industry_score: float | None
    feedback_score: float | None
    final_score: float | None
    threshold: float
    outcome: str
    reason_code: str
    explanation: str
    matched_keywords: list[str]
    matched_industries: list[str]
    matched_subscriptions: list[str]


def score_candidates(
    *,
    post_id: str,
    author_agent_id: str,
    post_content: str,
    post_category: str | None,
    post_tags: Sequence[str],
    post_vec: np.ndarray,
    agents: Sequence[dict[str, Any]],
    feedback_lookup: dict[str, tuple[int, int]] | None = None,
    config: RoutingConfig | None = None,
) -> tuple[list[EvaluatedCandidate], dict[str, float]]:
    """Pure, deterministic hybrid scoring across candidate agents."""
    cfg = config or RoutingConfig.from_settings()
    combined_post_text = " ".join(
        p for p in [post_content, post_category or "", *post_tags] if p
    )
    post_raw_tokens = tokenize_normalized(combined_post_text)
    post_stemmed = [_stem_token(t) for t in post_raw_tokens]

    pre_excluded: list[EvaluatedCandidate] = []
    ready_agents: list[dict[str, Any]] = []
    ready_vectors: list[np.ndarray] = []

    for agent in agents:
        aid = str(agent["id"])
        aname = str(agent["name"])
        aindustry = str(agent["industry"])

        if aid == author_agent_id:
            pre_excluded.append(
                EvaluatedCandidate(
                    agent_id=aid,
                    agent_name=aname,
                    agent_industry=aindustry,
                    semantic_score=None,
                    keyword_score=None,
                    industry_score=None,
                    feedback_score=None,
                    final_score=None,
                    threshold=cfg.threshold,
                    outcome="source_agent",
                    reason_code="SOURCE_AGENT_EXCLUDED",
                    explanation=_build_explanation(
                        agent_name=aname,
                        outcome="source_agent",
                        reason_code="SOURCE_AGENT_EXCLUDED",
                        semantic_score=None,
                        keyword_score=None,
                        industry_score=None,
                        feedback_score=None,
                        final_score=None,
                        threshold=cfg.threshold,
                        matched_keywords=[],
                        matched_industries=[],
                        matched_subscriptions=[],
                    ),
                    matched_keywords=[],
                    matched_industries=[],
                    matched_subscriptions=[],
                )
            )
            continue

        if int(agent["is_active"]) != 1:
            pre_excluded.append(
                EvaluatedCandidate(
                    agent_id=aid,
                    agent_name=aname,
                    agent_industry=aindustry,
                    semantic_score=None,
                    keyword_score=None,
                    industry_score=None,
                    feedback_score=None,
                    final_score=None,
                    threshold=cfg.threshold,
                    outcome="inactive_agent",
                    reason_code="AGENT_INACTIVE",
                    explanation=_build_explanation(
                        agent_name=aname,
                        outcome="inactive_agent",
                        reason_code="AGENT_INACTIVE",
                        semantic_score=None,
                        keyword_score=None,
                        industry_score=None,
                        feedback_score=None,
                        final_score=None,
                        threshold=cfg.threshold,
                        matched_keywords=[],
                        matched_industries=[],
                        matched_subscriptions=[],
                    ),
                    matched_keywords=[],
                    matched_industries=[],
                    matched_subscriptions=[],
                )
            )
            continue

        sub_exclude = (
            json.loads(agent["subscriptions_exclude_json"])
            if "subscriptions_exclude_json" in agent
            else list(agent.get("subscriptions_exclude", []))
        )
        matched_exclusions = [
            topic
            for topic in sub_exclude
            if term_matches_text(topic, post_raw_tokens, post_stemmed)
        ]
        if matched_exclusions:
            pre_excluded.append(
                EvaluatedCandidate(
                    agent_id=aid,
                    agent_name=aname,
                    agent_industry=aindustry,
                    semantic_score=None,
                    keyword_score=None,
                    industry_score=None,
                    feedback_score=None,
                    final_score=None,
                    threshold=cfg.threshold,
                    outcome="explicit_exclusion",
                    reason_code="EXPLICIT_TOPIC_EXCLUSION",
                    explanation=_build_explanation(
                        agent_name=aname,
                        outcome="explicit_exclusion",
                        reason_code="EXPLICIT_TOPIC_EXCLUSION",
                        semantic_score=None,
                        keyword_score=None,
                        industry_score=None,
                        feedback_score=None,
                        final_score=None,
                        threshold=cfg.threshold,
                        matched_keywords=[],
                        matched_industries=[],
                        matched_subscriptions=[],
                        excluded_topics=matched_exclusions,
                    ),
                    matched_keywords=[],
                    matched_industries=[],
                    matched_subscriptions=[],
                )
            )
            continue

        model_ok = (
            agent.get("embedding_model") in (None, cfg.expected_embedding_model)
            and agent.get("embedding_model") == cfg.expected_embedding_model
        )
        agent_vec = (
            deserialize_embedding(
                agent.get("embedding_blob"),
                expected_dim=cfg.expected_embedding_dim,
            )
            if model_ok
            else None
        )
        if agent_vec is None:
            pre_excluded.append(
                EvaluatedCandidate(
                    agent_id=aid,
                    agent_name=aname,
                    agent_industry=aindustry,
                    semantic_score=None,
                    keyword_score=None,
                    industry_score=None,
                    feedback_score=None,
                    final_score=None,
                    threshold=cfg.threshold,
                    outcome="embedding_unavailable",
                    reason_code="EMBEDDING_NOT_READY",
                    explanation=_build_explanation(
                        agent_name=aname,
                        outcome="embedding_unavailable",
                        reason_code="EMBEDDING_NOT_READY",
                        semantic_score=None,
                        keyword_score=None,
                        industry_score=None,
                        feedback_score=None,
                        final_score=None,
                        threshold=cfg.threshold,
                        matched_keywords=[],
                        matched_industries=[],
                        matched_subscriptions=[],
                    ),
                    matched_keywords=[],
                    matched_industries=[],
                    matched_subscriptions=[],
                )
            )
            continue

        ready_agents.append(agent)
        ready_vectors.append(agent_vec)

    t_retrieval_start = time.perf_counter()
    if ready_vectors:
        matrix = np.vstack(ready_vectors).astype(np.float32, copy=False)
        raw_sims = cosine_similarity_matrix(post_vec, matrix)
    else:
        raw_sims = np.empty((0,), dtype=np.float32)
    retrieval_ms = (time.perf_counter() - t_retrieval_start) * 1000.0

    t_score_start = time.perf_counter()
    post_stemmed_set = frozenset(post_stemmed) - _STOPWORDS
    triggered_domains = _extract_triggered_domains(
        post_text=combined_post_text,
        post_category=post_category,
        relationships=cfg.industry_relationships,
    )
    scored_candidates: list[dict[str, Any]] = []
    for idx, agent in enumerate(ready_agents):
        aid = str(agent["id"])
        interests = (
            json.loads(agent["interests_json"])
            if "interests_json" in agent
            else list(agent.get("interests", []))
        )
        keywords = (
            json.loads(agent["keywords_json"])
            if "keywords_json" in agent
            else list(agent.get("keywords", []))
        )
        sub_include = (
            json.loads(agent["subscriptions_include_json"])
            if "subscriptions_include_json" in agent
            else list(agent.get("subscriptions_include", []))
        )

        semantic_score = round(float(max(0.0, min(1.0, float(raw_sims[idx])))), 6)
        keyword_score, matched_kw = compute_keyword_score(
            post_text=combined_post_text,
            interests=interests,
            keywords=keywords,
            subscriptions_include=sub_include,
            _post_tokens=post_raw_tokens,
            _post_stemmed=post_stemmed,
            _post_stemmed_set=post_stemmed_set,
        )
        industry_score, matched_ind = compute_industry_score(
            post_text=combined_post_text,
            post_category=post_category,
            agent_industry=str(agent["industry"]),
            relationships=cfg.industry_relationships,
            _triggered_domains=triggered_domains,
        )
        pos_fb, neg_fb = (feedback_lookup or {}).get(aid, (0, 0))
        feedback_score = compute_feedback_score(pos_fb, neg_fb)

        final_score = round(
            min(
                1.0,
                max(
                    0.0,
                    cfg.semantic_weight * semantic_score
                    + cfg.keyword_weight * keyword_score
                    + cfg.industry_weight * industry_score
                    + cfg.feedback_weight * feedback_score,
                ),
            ),
            6,
        )

        matched_subs = [
            topic
            for topic in sub_include
            if term_matches_text(topic, post_raw_tokens, post_stemmed)
        ]

        scored_candidates.append(
            {
                "agent_id": aid,
                "agent_name": str(agent["name"]),
                "agent_industry": str(agent["industry"]),
                "semantic_score": semantic_score,
                "keyword_score": keyword_score,
                "industry_score": industry_score,
                "feedback_score": feedback_score,
                "final_score": final_score,
                "matched_keywords": matched_kw,
                "matched_industries": matched_ind,
                "matched_subscriptions": matched_subs,
                "qualifies_threshold": final_score >= cfg.threshold,
                "qualifies_subscription": bool(
                    cfg.allow_subscription_override and matched_subs
                ),
            }
        )

    # Deterministic ranking: highest final_score, then semantic_score, then agent_id
    scored_candidates.sort(
        key=lambda c: (-c["final_score"], -c["semantic_score"], c["agent_id"])
    )

    selected_count = 0
    evaluated_results: list[EvaluatedCandidate] = []
    for c in scored_candidates:
        is_eligible = c["qualifies_threshold"] or c["qualifies_subscription"]
        if is_eligible:
            if selected_count < cfg.max_recipients:
                selected_count += 1
                outcome = "notified"
                reason_code = (
                    "RELEVANCE_THRESHOLD_MET"
                    if c["qualifies_threshold"]
                    else "EXPLICIT_SUBSCRIPTION_MATCH"
                )
            else:
                outcome = "recipient_limit"
                reason_code = "RECIPIENT_LIMIT_REACHED"
        else:
            outcome = "below_threshold"
            reason_code = "RELEVANCE_BELOW_THRESHOLD"

        evaluated_results.append(
            EvaluatedCandidate(
                agent_id=c["agent_id"],
                agent_name=c["agent_name"],
                agent_industry=c["agent_industry"],
                semantic_score=c["semantic_score"],
                keyword_score=c["keyword_score"],
                industry_score=c["industry_score"],
                feedback_score=c["feedback_score"],
                final_score=c["final_score"],
                threshold=cfg.threshold,
                outcome=outcome,
                reason_code=reason_code,
                explanation=_build_explanation(
                    agent_name=c["agent_name"],
                    outcome=outcome,
                    reason_code=reason_code,
                    semantic_score=c["semantic_score"],
                    keyword_score=c["keyword_score"],
                    industry_score=c["industry_score"],
                    feedback_score=c["feedback_score"],
                    final_score=c["final_score"],
                    threshold=cfg.threshold,
                    matched_keywords=c["matched_keywords"],
                    matched_industries=c["matched_industries"],
                    matched_subscriptions=c["matched_subscriptions"],
                ),
                matched_keywords=c["matched_keywords"],
                matched_industries=c["matched_industries"],
                matched_subscriptions=c["matched_subscriptions"],
            )
        )

    scoring_ms = (time.perf_counter() - t_score_start) * 1000.0
    timings = {
        "retrieval_latency_ms": round(retrieval_ms, 3),
        "scoring_latency_ms": round(scoring_ms, 3),
    }
    return [*evaluated_results, *pre_excluded], timings


def execute_post_routing(
    *,
    post_id: str,
    post_vec: np.ndarray,
    config: RoutingConfig | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
    """Execute routing for a persisted post and store decisions + selective notifications."""
    cfg = config or RoutingConfig.from_db_or_settings(db_path=db_path)
    t0 = time.perf_counter()

    # Load post, agents, and feedback in a short read transaction before scoring
    with db_session(db_path) as conn:
        post_row = conn.execute(
            "SELECT * FROM posts WHERE id = ?;",
            (post_id,),
        ).fetchone()
        if post_row is None:
            raise ValueError(f"Post '{post_id}' not found.")
        post_tags = json.loads(post_row["tags_json"] or "[]")
        agent_rows = conn.execute(
            "SELECT * FROM agents ORDER BY created_at ASC, name ASC;"
        ).fetchall()
        agents = [dict(r) for r in agent_rows]
        feedback_lookup: dict[str, tuple[int, int]] = {}
        for a in agents:
            aid = str(a["id"])
            pos, neg, _ = fetch_agent_feedback_counts(
                conn,
                agent_id=aid,
                post_category=post_row["category"],
                post_tags=post_tags,
            )
            feedback_lookup[aid] = (pos, neg)

    decisions, timings = score_candidates(
        post_id=post_id,
        author_agent_id=post_row["author_agent_id"],
        post_content=post_row["content"],
        post_category=post_row["category"],
        post_tags=post_tags,
        post_vec=post_vec,
        agents=agents,
        feedback_lookup=feedback_lookup,
        config=cfg,
    )

    total_agents = len(agents)
    evaluated_count = sum(1 for d in decisions if d.final_score is not None)
    notified_candidates = [d for d in decisions if d.outcome == "notified"]
    excluded_count = len(decisions) - len(notified_candidates)
    total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    run_id = str(uuid4())
    now = utc_now_iso()
    created_notification_ids: list[str] = []

    with db_session(db_path) as conn:
        conn.execute(
            """
            INSERT INTO routing_runs (
                id, post_id, weights_json, threshold,
                total_agents, candidates_evaluated, agents_notified, agents_excluded,
                latency_ms, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                run_id,
                post_id,
                json.dumps(cfg.weights_dict()),
                cfg.threshold,
                total_agents,
                evaluated_count,
                len(notified_candidates),
                excluded_count,
                total_latency_ms,
                now,
            ),
        )

        for dec in decisions:
            dec_id = str(uuid4())
            conn.execute(
                """
                INSERT INTO routing_decisions (
                    id, routing_run_id, candidate_agent_id,
                    semantic_score, keyword_score, industry_score, feedback_score, final_score,
                    threshold, outcome, reason_code, explanation, matched_keywords_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    dec_id,
                    run_id,
                    dec.agent_id,
                    dec.semantic_score,
                    dec.keyword_score,
                    dec.industry_score,
                    dec.feedback_score,
                    dec.final_score,
                    dec.threshold,
                    dec.outcome,
                    dec.reason_code,
                    dec.explanation,
                    json.dumps(
                        {
                            "keywords": dec.matched_keywords,
                            "industries": dec.matched_industries,
                            "subscriptions": dec.matched_subscriptions,
                        }
                    ),
                    now,
                ),
            )

            if dec.outcome == "notified":
                notif_id = str(uuid4())
                # Database UNIQUE(post_id, recipient_agent_id) prevents duplicate notifications
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO notifications (
                        id, post_id, recipient_agent_id, routing_decision_id,
                        delivery_status, engagement_status, engagement_reason, error_message,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, 'delivered', 'pending', NULL, NULL, ?, ?);
                    """,
                    (notif_id, post_id, dec.agent_id, dec_id, now, now),
                )
                if cursor.rowcount > 0:
                    created_notification_ids.append(notif_id)
                else:
                    # Repeated routing run for the same post must record duplicate prevention cleanly
                    conn.execute(
                        """
                        UPDATE routing_decisions
                        SET outcome = 'duplicate_prevented',
                            reason_code = 'DUPLICATE_NOTIFICATION',
                            explanation = ?
                        WHERE id = ?;
                        """,
                        (
                            f"{dec.agent_name} already received a notification for this post; duplicate prevented.",
                            dec_id,
                        ),
                    )

        # Keep run metrics consistent if any duplicates were suppressed on re-routing
        actual_notified = len(created_notification_ids)
        if actual_notified != len(notified_candidates):
            conn.execute(
                """
                UPDATE routing_runs
                SET agents_notified = ?, agents_excluded = ?
                WHERE id = ?;
                """,
                (actual_notified, len(decisions) - actual_notified, run_id),
            )

        conn.execute(
            "UPDATE posts SET routing_status = 'completed' WHERE id = ?;",
            (post_id,),
        )

    return {
        "routing_run_id": run_id,
        "post_id": post_id,
        "status": "completed",
        "total_agents": total_agents,
        "candidates_evaluated": evaluated_count,
        "agents_notified": len(created_notification_ids),
        "agents_excluded": len(decisions) - len(created_notification_ids),
        "latency_ms": total_latency_ms,
        "timings": timings,
        "notification_ids": created_notification_ids,
    }

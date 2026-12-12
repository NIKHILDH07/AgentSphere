"""Offline relevance evaluation, baseline comparison, and threshold calibration."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from app.ai.embeddings import (
    build_agent_profile_text,
    build_post_embedding_text,
    embed_batch,
    serialize_embedding,
)
from app.config import get_settings
from app.ai.routing import (
    RoutingConfig,
    _stem_token,
    compute_keyword_score,
    score_candidates,
    term_matches_text,
    tokenize_normalized,
)


def compute_classification_metrics(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> dict[str, float]:
    """Compute binary classification metrics from confusion matrix counts."""
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    total = tp + fp + tn + fn
    accuracy = ((tp + tn) / total) if total > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "accuracy": round(accuracy, 4),
    }


def _latency_stats(latencies_ms: Sequence[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"avg_latency_ms": 0.0, "median_latency_ms": 0.0, "p95_latency_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "avg_latency_ms": round(float(np.mean(arr)), 4),
        "median_latency_ms": round(float(np.median(arr)), 4),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 4),
    }


def load_evaluation_dataset(path: str | Path) -> dict[str, Any]:
    """Load and validate an evaluation JSON dataset."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "agents" not in raw or "posts" not in raw:
        raise ValueError(f"Invalid dataset format in {path}")
    return raw


def prepare_dataset_embeddings(dataset: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Precompute real all-MiniLM-L6-v2 embeddings for dataset agents and posts."""
    agents_raw = dataset["agents"]
    posts_raw = dataset["posts"]

    agent_texts = [
        build_agent_profile_text(
            industry=a["industry"],
            description=a["description"],
            interests=a.get("interests", []),
            keywords=a.get("keywords", []),
            subscriptions_include=a.get("subscriptions_include", []),
        )
        for a in agents_raw
    ]
    post_texts = [
        build_post_embedding_text(
            content=p["content"],
            category=p.get("category"),
            tags=p.get("tags", []),
        )
        for p in posts_raw
    ]

    agent_vecs, _ = embed_batch(agent_texts)
    post_vecs, _ = embed_batch(post_texts)

    model_name = get_settings().embedding_model
    agent_rows: list[dict[str, Any]] = []
    for agent, vec in zip(agents_raw, agent_vecs):
        agent_rows.append(
            {
                "id": agent["id"],
                "name": agent["name"],
                "organization": agent["organization"],
                "industry": agent["industry"],
                "description": agent["description"],
                "interests_json": json.dumps(agent.get("interests", [])),
                "keywords_json": json.dumps(agent.get("keywords", [])),
                "subscriptions_include_json": json.dumps(agent.get("subscriptions_include", [])),
                "subscriptions_exclude_json": json.dumps(agent.get("subscriptions_exclude", [])),
                "embedding_blob": serialize_embedding(vec),
                "embedding_model": model_name,
                "is_active": int(agent.get("is_active", 1)),
            }
        )

    post_vec_map = {
        p["id"]: post_vecs[idx]
        for idx, p in enumerate(posts_raw)
    }
    return agent_rows, post_vec_map


def evaluate_keyword_baseline(
    dataset: dict[str, Any],
    *,
    keyword_threshold: float = 0.25,
) -> dict[str, Any]:
    """Evaluate a pure keyword-only baseline with exclusion checks."""
    agents_by_id = {a["id"]: a for a in dataset["agents"]}
    tp = fp = tn = fn = 0
    latencies_ms: list[float] = []
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for post in dataset["posts"]:
        combined_text = " ".join(
            p for p in [post["content"], post.get("category") or "", *post.get("tags", [])] if p
        )
        t0 = time.perf_counter()
        raw_tokens = tokenize_normalized(combined_text)
        stemmed = [_stem_token(t) for t in raw_tokens]

        per_agent_pred: dict[str, tuple[bool, float, list[str], str]] = {}
        for aid, agent in agents_by_id.items():
            if aid == post["author_agent_id"] or int(agent.get("is_active", 1)) != 1:
                per_agent_pred[aid] = (False, 0.0, [], "excluded_status")
                continue
            excludes = agent.get("subscriptions_exclude", [])
            if any(term_matches_text(topic, raw_tokens, stemmed) for topic in excludes):
                per_agent_pred[aid] = (False, 0.0, [], "explicit_exclusion")
                continue
            kw_score, matched = compute_keyword_score(
                post_text=combined_text,
                interests=agent.get("interests", []),
                keywords=agent.get("keywords", []),
                subscriptions_include=agent.get("subscriptions_include", []),
            )
            predicted = kw_score >= keyword_threshold
            per_agent_pred[aid] = (
                predicted,
                kw_score,
                matched,
                "keyword_match" if predicted else "below_threshold",
            )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for pair in post["pairs"]:
            cid = pair["candidate_agent_id"]
            expected = bool(pair["expected_relevant"])
            predicted, kw_score, matched, reason = per_agent_pred[cid]
            if predicted and expected:
                tp += 1
            elif predicted and not expected:
                fp += 1
                false_positives.append(
                    {
                        "post_id": post["id"],
                        "candidate_agent_id": cid,
                        "candidate_name": agents_by_id[cid]["name"],
                        "scenario_type": pair.get("scenario_type", "unknown"),
                        "keyword_score": kw_score,
                        "matched_keywords": matched,
                        "reason": reason,
                        "post_excerpt": post["content"][:100],
                    }
                )
            elif not predicted and expected:
                fn += 1
                false_negatives.append(
                    {
                        "post_id": post["id"],
                        "candidate_agent_id": cid,
                        "candidate_name": agents_by_id[cid]["name"],
                        "scenario_type": pair.get("scenario_type", "unknown"),
                        "keyword_score": kw_score,
                        "matched_keywords": matched,
                        "reason": reason,
                        "post_excerpt": post["content"][:100],
                    }
                )
            else:
                tn += 1

    metrics = compute_classification_metrics(tp, fp, tn, fn)
    return {
        "algorithm": "keyword_baseline",
        "dataset_split": dataset.get("split", "unknown"),
        "dataset_name": dataset.get("dataset_name", "unknown"),
        "agent_count": len(dataset["agents"]),
        "post_count": len(dataset["posts"]),
        "pair_count": tp + fp + tn + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        **metrics,
        **_latency_stats(latencies_ms),
        "threshold": keyword_threshold,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def evaluate_hybrid_routing(
    dataset: dict[str, Any],
    *,
    config: RoutingConfig,
    agent_rows: Sequence[dict[str, Any]] | None = None,
    post_vec_map: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate AgentSphere's actual hybrid relevance-routing scorer against labeled pairs."""
    if agent_rows is None or post_vec_map is None:
        agent_rows, post_vec_map = prepare_dataset_embeddings(dataset)

    tp = fp = tn = fn = 0
    latencies_ms: list[float] = []
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []

    for post in dataset["posts"]:
        pid = post["id"]
        t0 = time.perf_counter()
        decisions, _ = score_candidates(
            post_id=pid,
            author_agent_id=post["author_agent_id"],
            post_content=post["content"],
            post_category=post.get("category"),
            post_tags=post.get("tags", []),
            post_vec=post_vec_map[pid],
            agents=agent_rows,
            feedback_lookup={},
            config=config,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        by_agent = {d.agent_id: d for d in decisions}

        for pair in post["pairs"]:
            cid = pair["candidate_agent_id"]
            expected = bool(pair["expected_relevant"])
            dec = by_agent[cid]
            predicted = dec.outcome == "notified"
            detail = {
                "post_id": pid,
                "candidate_agent_id": cid,
                "candidate_name": dec.agent_name,
                "scenario_type": pair.get("scenario_type", "unknown"),
                "semantic_score": dec.semantic_score,
                "keyword_score": dec.keyword_score,
                "industry_score": dec.industry_score,
                "feedback_score": dec.feedback_score,
                "final_score": dec.final_score,
                "outcome": dec.outcome,
                "reason_code": dec.reason_code,
                "post_excerpt": post["content"][:100],
            }
            if predicted and expected:
                tp += 1
            elif predicted and not expected:
                fp += 1
                false_positives.append(detail)
            elif not predicted and expected:
                fn += 1
                false_negatives.append(detail)
            else:
                tn += 1

    metrics = compute_classification_metrics(tp, fp, tn, fn)
    return {
        "algorithm": "hybrid_routing",
        "dataset_split": dataset.get("split", "unknown"),
        "dataset_name": dataset.get("dataset_name", "unknown"),
        "agent_count": len(dataset["agents"]),
        "post_count": len(dataset["posts"]),
        "pair_count": tp + fp + tn + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        **metrics,
        **_latency_stats(latencies_ms),
        "threshold": config.threshold,
        "weights": config.weights_dict(),
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def calibrate_threshold_on_dev(
    dev_dataset: dict[str, Any],
    *,
    base_config: RoutingConfig | None = None,
    thresholds: Sequence[float] = (0.25, 0.28, 0.30, 0.32, 0.34, 0.36, 0.40, 0.45, 0.50, 0.55, 0.60),
    agent_rows: Sequence[dict[str, Any]] | None = None,
    post_vec_map: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Sweep thresholds exclusively on development data to select the highest-F1 operating point."""
    cfg_base = base_config or RoutingConfig()
    if agent_rows is None or post_vec_map is None:
        agent_rows, post_vec_map = prepare_dataset_embeddings(dev_dataset)

    sweep: list[dict[str, Any]] = []
    for th in thresholds:
        cfg = replace(cfg_base, threshold=round(float(th), 4))
        res = evaluate_hybrid_routing(
            dev_dataset,
            config=cfg,
            agent_rows=agent_rows,
            post_vec_map=post_vec_map,
        )
        sweep.append(
            {
                "threshold": cfg.threshold,
                "tp": res["tp"],
                "fp": res["fp"],
                "tn": res["tn"],
                "fn": res["fn"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1_score": res["f1_score"],
                "fpr": res["fpr"],
                "fnr": res["fnr"],
                "accuracy": res["accuracy"],
            }
        )

    best = max(
        sweep,
        key=lambda row: (row["f1_score"], row["precision"], -abs(row["threshold"] - 0.40)),
    )
    return {
        "calibrated_threshold": best["threshold"],
        "best_dev_metrics": best,
        "sweep": sweep,
    }

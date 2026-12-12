"""Synthetic scalability benchmark for AgentSphere hybrid relevance routing."""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import time
from typing import Any
from uuid import uuid4

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.embeddings import (
    build_agent_profile_text,
    build_post_embedding_text,
    embed_batch,
    serialize_embedding,
)
from app.ai.routing import RoutingConfig, score_candidates
from app.config import get_settings
from app.db import db_session, init_db, utc_now_iso

BENCHMARK_RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "scalability_benchmark.json"

_INDUSTRY_TEMPLATES: list[dict[str, Any]] = [
    {
        "industry": "Food delivery and commerce",
        "interests": ["Food delivery", "Restaurant partnerships", "Festival promotions", "Customer rewards"],
        "keywords": ["food delivery", "restaurant", "meal", "diwali", "discount"],
        "excludes": ["heavy freight"],
    },
    {
        "industry": "Digital payments",
        "interests": ["UPI payments", "Digital transactions", "Merchant payments", "Cashback promotions"],
        "keywords": ["upi", "payment", "cashback", "checkout", "wallet"],
        "excludes": ["cryptocurrency"],
    },
    {
        "industry": "Banking and financial services",
        "interests": ["Credit cards", "Debit cards", "Vehicle financing", "Banking offers"],
        "keywords": ["credit card", "debit card", "banking", "emi", "loan"],
        "excludes": ["gambling"],
    },
    {
        "industry": "E-commerce",
        "interests": ["Online shopping", "Retail promotions", "Marketplace fulfillment", "Customer rewards"],
        "keywords": ["e-commerce", "online shopping", "retail", "marketplace", "electronics"],
        "excludes": ["alcohol"],
    },
    {
        "industry": "Automotive",
        "interests": ["Electric vehicles", "Motorcycles", "Mobility solutions", "Dealerships"],
        "keywords": ["electric vehicle", "ev", "motorcycle", "automotive", "mobility"],
        "excludes": ["alcohol"],
    },
    {
        "industry": "Logistics",
        "interests": ["Last-mile delivery", "Supply chain", "Warehousing", "Fleet electrification"],
        "keywords": ["logistics", "shipping", "warehousing", "last-mile", "fleet"],
        "excludes": [],
    },
    {
        "industry": "Insurance",
        "interests": ["Health coverage", "Vehicle protection", "Digital claims", "Embedded policies"],
        "keywords": ["insurance", "coverage", "policy", "claim", "protection"],
        "excludes": [],
    },
    {
        "industry": "Healthcare",
        "interests": ["Telemedicine", "Preventive wellness", "Pharmacy delivery", "Diagnostics"],
        "keywords": ["healthcare", "clinic", "wellness", "pharmacy", "medical"],
        "excludes": [],
    },
]

_BENCHMARK_POSTS: list[dict[str, Any]] = [
    {
        "content": "Diwali festival food delivery promotion seeking UPI cashback and credit card checkout partners.",
        "category": "Partnership",
        "tags": ["Diwali", "Food delivery", "UPI", "Cashback"],
    },
    {
        "content": "Launching commercial electric scooters with monthly EMI auto financing options across regional dealerships.",
        "category": "Product Launch",
        "tags": ["Electric vehicle", "Mobility", "Vehicle financing", "EMI"],
    },
    {
        "content": "Scaling last-mile parcel logistics and automated micro-warehousing for online marketplace flash sales.",
        "category": "Logistics",
        "tags": ["E-commerce", "Logistics", "Last-mile", "Shipping"],
    },
    {
        "content": "Instant merchant QR payment settlement and loyalty rewards for quick-commerce restaurants.",
        "category": "Fintech",
        "tags": ["UPI", "Merchant", "Food delivery", "Rewards"],
    },
    {
        "content": "Embedded travel and motor protection policies integrated seamlessly into EV dealer checkout flows.",
        "category": "Insurtech",
        "tags": ["Insurance", "Electric vehicle", "Dealership"],
    },
] * 4  # 20 diverse benchmark posts


def generate_synthetic_agents(count: int, *, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically generate `count` synthetic agents with real all-MiniLM-L6-v2 embeddings."""
    rng = random.Random(seed)
    model_name = get_settings().embedding_model

    raw_specs: list[dict[str, Any]] = []
    texts: list[str] = []
    for idx in range(count):
        tpl = _INDUSTRY_TEMPLATES[idx % len(_INDUSTRY_TEMPLATES)]
        extra_kw = rng.sample(tpl["keywords"], k=min(3, len(tpl["keywords"])))
        agent_id = f"syn-agent-{idx:04d}"
        name = f"SyntheticAgent_{idx:04d}"
        desc = (
            f"Synthetic {tpl['industry']} agent #{idx} exploring collaborative campaigns "
            f"around {', '.join(extra_kw)}."
        )
        raw_specs.append(
            {
                "id": agent_id,
                "name": name,
                "organization": name,
                "industry": tpl["industry"],
                "description": desc,
                "interests": list(tpl["interests"]),
                "keywords": list(dict.fromkeys([*tpl["keywords"], *extra_kw])),
                "subscriptions_include": [],
                "subscriptions_exclude": list(tpl["excludes"]),
                "is_active": 1,
            }
        )
        texts.append(
            build_agent_profile_text(
                industry=tpl["industry"],
                description=desc,
                interests=tpl["interests"],
                keywords=raw_specs[-1]["keywords"],
                subscriptions_include=[],
            )
        )

    vecs, embed_ms = embed_batch(texts)
    agents: list[dict[str, Any]] = []
    for spec, vec in zip(raw_specs, vecs):
        agents.append(
            {
                "id": spec["id"],
                "name": spec["name"],
                "organization": spec["organization"],
                "industry": spec["industry"],
                "description": spec["description"],
                "interests_json": json.dumps(spec["interests"]),
                "keywords_json": json.dumps(spec["keywords"]),
                "subscriptions_include_json": "[]",
                "subscriptions_exclude_json": json.dumps(spec["subscriptions_exclude"]),
                "embedding_blob": serialize_embedding(vec),
                "embedding_model": model_name,
                "is_active": 1,
                "_embed_total_ms": embed_ms,
            }
        )
    return agents


def persist_benchmark_runs(results: list[dict[str, Any]], db_path: str | None = None) -> None:
    """Persist synthetic scalability benchmark results idempotently without polluting live agent tables."""
    init_db(db_path)
    now = utc_now_iso()
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM evaluation_runs WHERE run_type = 'scalability_benchmark';")
        for r in results:
            metadata = {
                "seed": r["seed"],
                "agent_embedding_total_ms": r["agent_embedding_total_ms"],
                "post_embedding_avg_ms": r["post_embedding_avg_ms"],
                "avg_retrieval_latency_ms": r["avg_retrieval_latency_ms"],
                "avg_scoring_latency_ms": r["avg_scoring_latency_ms"],
                "min_latency_ms": r["min_latency_ms"],
                "max_latency_ms": r["max_latency_ms"],
                "threshold": r["threshold"],
            }
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    id, run_type, algorithm, dataset_split,
                    agent_count, post_count, tp, fp, tn, fn,
                    precision, recall, f1_score,
                    avg_latency_ms, median_latency_ms, p95_latency_ms,
                    metadata_json, created_at
                ) VALUES (?, 'scalability_benchmark', 'hybrid_routing', ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?, ?, ?, ?, ?);
                """,
                (
                    str(uuid4()),
                    f"synthetic_{r['agent_count']}",
                    r["agent_count"],
                    r["post_count"],
                    r["avg_latency_ms"],
                    r["median_latency_ms"],
                    r["p95_latency_ms"],
                    json.dumps(metadata),
                    now,
                ),
            )


def run_scalability_benchmarks(
    *,
    populations: tuple[int, ...] = (100, 500, 1000),
    seed: int = 42,
    db_path: str | None = None,
    results_path: Path = BENCHMARK_RESULTS_PATH,
    persist_to_db: bool = True,
) -> dict[str, Any]:
    """Run synthetic scalability benchmarks at 100, 500, and 1,000 agents."""
    cfg = RoutingConfig.from_db_or_settings(db_path=db_path)
    max_pop = max(populations)
    all_agents = generate_synthetic_agents(max_pop, seed=seed)
    agent_embed_total_ms = round(float(all_agents[0]["_embed_total_ms"]), 3) if all_agents else 0.0

    post_texts = [
        build_post_embedding_text(
            content=p["content"],
            category=p.get("category"),
            tags=p.get("tags", []),
        )
        for p in _BENCHMARK_POSTS
    ]
    post_vecs, post_embed_total_ms = embed_batch(post_texts)
    post_embed_avg_ms = round(float(post_embed_total_ms) / max(len(_BENCHMARK_POSTS), 1), 3)

    summary_rows: list[dict[str, Any]] = []
    for pop in populations:
        subset = all_agents[:pop]
        # Warm-up 1 call so matrix/NumPy overhead is settled cleanly
        _ = score_candidates(
            post_id="warmup",
            author_agent_id="external-author",
            post_content=_BENCHMARK_POSTS[0]["content"],
            post_category=_BENCHMARK_POSTS[0]["category"],
            post_tags=_BENCHMARK_POSTS[0]["tags"],
            post_vec=post_vecs[0],
            agents=subset,
            feedback_lookup={},
            config=cfg,
        )

        total_ms_list: list[float] = []
        retrieval_ms_list: list[float] = []
        scoring_ms_list: list[float] = []
        for idx, post in enumerate(_BENCHMARK_POSTS):
            t0 = time.perf_counter()
            _, timings = score_candidates(
                post_id=f"bench-post-{idx}",
                author_agent_id="external-author",
                post_content=post["content"],
                post_category=post["category"],
                post_tags=post["tags"],
                post_vec=post_vecs[idx],
                agents=subset,
                feedback_lookup={},
                config=cfg,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms_list.append(elapsed_ms)
            retrieval_ms_list.append(timings["retrieval_latency_ms"])
            scoring_ms_list.append(timings["scoring_latency_ms"])

        arr = np.asarray(total_ms_list, dtype=np.float64)
        summary_rows.append(
            {
                "agent_count": pop,
                "post_count": len(_BENCHMARK_POSTS),
                "seed": seed,
                "threshold": cfg.threshold,
                "agent_embedding_total_ms": agent_embed_total_ms,
                "post_embedding_avg_ms": post_embed_avg_ms,
                "avg_latency_ms": round(float(np.mean(arr)), 4),
                "median_latency_ms": round(float(np.median(arr)), 4),
                "p95_latency_ms": round(float(np.percentile(arr, 95)), 4),
                "min_latency_ms": round(float(np.min(arr)), 4),
                "max_latency_ms": round(float(np.max(arr)), 4),
                "avg_retrieval_latency_ms": round(float(np.mean(retrieval_ms_list)), 4),
                "avg_scoring_latency_ms": round(float(np.mean(scoring_ms_list)), 4),
            }
        )

    payload = {
        "generated_at": utc_now_iso(),
        "seed": seed,
        "embedding_model": get_settings().embedding_model,
        "results": summary_rows,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if persist_to_db:
        persist_benchmark_runs(summary_rows, db_path=db_path)

    return payload


def main() -> None:
    payload = run_scalability_benchmarks()
    print(f"Scalability Benchmark (seed={payload['seed']}, model={payload['embedding_model']}):")
    for r in payload["results"]:
        print(
            f"  agents={r['agent_count']:4d} | posts={r['post_count']:2d} | "
            f"avg={r['avg_latency_ms']:.3f} ms | median={r['median_latency_ms']:.3f} ms | "
            f"p95={r['p95_latency_ms']:.3f} ms | retrieval={r['avg_retrieval_latency_ms']:.3f} ms | "
            f"scoring={r['avg_scoring_latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()

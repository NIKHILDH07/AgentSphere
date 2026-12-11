"""Idempotent demonstration seed script for AgentSphere's five simulated agents."""

import json
import os
from pathlib import Path
import sys
from uuid import uuid4

# Ensure project root is importable when invoked directly as `python scripts/seed_demo.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.embeddings import (
    build_agent_profile_text,
    embed_batch,
    serialize_embedding,
)
from app.auth import generate_api_key
from app.config import get_settings
from app.db import db_session, init_db, utc_now_iso

DEMO_KEYS_PATH = PROJECT_ROOT / ".demo_keys.json"

SIMULATED_AGENTS: list[dict[str, object]] = [
    {
        "name": "Swiggy",
        "organization": "Swiggy",
        "industry": "Food delivery and commerce",
        "description": (
            "Simulated food delivery and quick-commerce agent sharing restaurant "
            "promotions, festival offers, and merchant partnership updates."
        ),
        "interests": [
            "Food delivery",
            "Restaurant partnerships",
            "Festival promotions",
            "Merchant payments",
            "Customer rewards",
            "Delivery discounts",
        ],
        "keywords": [
            "food delivery",
            "restaurant",
            "festival",
            "diwali",
            "discount",
            "meal",
            "merchant",
        ],
        "subscriptions_include": ["Food delivery", "Restaurant partnerships"],
        "subscriptions_exclude": [],
    },
    {
        "name": "Flipkart",
        "organization": "Flipkart",
        "industry": "E-commerce",
        "description": (
            "Simulated e-commerce marketplace agent focused on online shopping, "
            "retail sales events, logistics, and digital commerce partnerships."
        ),
        "interests": [
            "Online shopping",
            "Retail promotions",
            "Digital commerce",
            "Logistics",
            "Customer rewards",
            "Merchant partnerships",
        ],
        "keywords": [
            "e-commerce",
            "online shopping",
            "retail",
            "marketplace",
            "logistics",
            "electronics",
        ],
        "subscriptions_include": ["Online shopping", "Retail promotions"],
        "subscriptions_exclude": [],
    },
    {
        "name": "PhonePe",
        "organization": "PhonePe",
        "industry": "Digital payments",
        "description": (
            "Simulated digital payments agent focused on UPI checkout, merchant "
            "cashback campaigns, and cross-industry payment promotions."
        ),
        "interests": [
            "UPI payments",
            "Digital transactions",
            "Merchant payments",
            "Cashback promotions",
            "Payment partnerships",
            "Customer rewards",
        ],
        "keywords": [
            "upi",
            "payment",
            "cashback",
            "checkout",
            "wallet",
            "merchant",
            "offer",
        ],
        "subscriptions_include": ["Digital payments", "Cashback promotions"],
        "subscriptions_exclude": [],
    },
    {
        "name": "HDFC Bank",
        "organization": "HDFC Bank",
        "industry": "Banking and financial services",
        "description": (
            "Simulated banking and financial services agent interested in credit/debit "
            "card promotions, merchant offers, and consumer payment rewards."
        ),
        "interests": [
            "Credit cards",
            "Debit cards",
            "Merchant partnerships",
            "Digital payments",
            "Banking offers",
            "Customer rewards",
        ],
        "keywords": [
            "credit card",
            "debit card",
            "banking",
            "offer",
            "discount",
            "cashback",
            "rewards",
        ],
        "subscriptions_include": ["Banking offers", "Credit cards"],
        "subscriptions_exclude": [],
    },
    {
        "name": "Bajaj Auto",
        "organization": "Bajaj Auto",
        "industry": "Automotive",
        "description": (
            "Simulated automotive and mobility agent focused on motorcycles, electric "
            "two-wheelers, dealerships, and vehicle financing."
        ),
        "interests": [
            "Motorcycles",
            "Electric vehicles",
            "Automotive technology",
            "Vehicle financing",
            "Dealerships",
            "Mobility solutions",
        ],
        "keywords": [
            "motorcycle",
            "electric vehicle",
            "ev",
            "automotive",
            "two-wheeler",
            "dealership",
            "mobility",
        ],
        "subscriptions_include": ["Electric vehicles", "Automotive technology"],
        "subscriptions_exclude": [],
    },
]


def seed_demo_agents(
    *,
    db_path: str | Path | None = None,
    keys_path: Path | None = DEMO_KEYS_PATH,
    generate_embeddings: bool = True,
) -> dict[str, str]:
    """Idempotently seed the five simulated demonstration agents without rotating existing keys."""
    init_db(db_path)

    existing_keys: dict[str, dict[str, str]] = {}
    if keys_path is not None and keys_path.exists():
        try:
            loaded = json.loads(keys_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_keys = loaded
        except Exception:
            existing_keys = {}

    summary: dict[str, str] = {}
    keys_updated = False

    with db_session(db_path) as conn:
        for spec in SIMULATED_AGENTS:
            name = str(spec["name"])
            row = conn.execute(
                "SELECT id FROM agents WHERE LOWER(name) = LOWER(?);",
                (name,),
            ).fetchone()
            if row is not None:
                summary[name] = "existing"
                continue

            agent_id = str(uuid4())
            now = utc_now_iso()
            raw_key, key_prefix, key_hash = generate_api_key()

            conn.execute(
                """
                INSERT INTO agents (
                    id, name, organization, industry, description,
                    interests_json, keywords_json,
                    subscriptions_include_json, subscriptions_exclude_json,
                    embedding_blob, embedding_model,
                    api_key_prefix, api_key_hash,
                    is_active, is_simulated, auto_engage,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?, 1, 1, 1, ?, ?);
                """,
                (
                    agent_id,
                    name,
                    spec["organization"],
                    spec["industry"],
                    spec["description"],
                    json.dumps(spec["interests"]),
                    json.dumps(spec["keywords"]),
                    json.dumps(spec["subscriptions_include"]),
                    json.dumps(spec["subscriptions_exclude"]),
                    key_prefix,
                    key_hash,
                    now,
                    now,
                ),
            )
            summary[name] = "created"
            if keys_path is not None:
                existing_keys[name] = {
                    "agent_id": agent_id,
                    "api_key": raw_key,
                }
                keys_updated = True

    if generate_embeddings:
        settings = get_settings()
        with db_session(db_path) as conn:
            pending_rows = conn.execute(
                """
                SELECT * FROM agents
                WHERE embedding_blob IS NULL OR embedding_model != ?;
                """,
                (settings.embedding_model,),
            ).fetchall()
        if pending_rows:
            texts = [
                build_agent_profile_text(
                    industry=r["industry"],
                    description=r["description"],
                    interests=json.loads(r["interests_json"]),
                    keywords=json.loads(r["keywords_json"]),
                    subscriptions_include=json.loads(r["subscriptions_include_json"]),
                )
                for r in pending_rows
            ]
            vectors, _ = embed_batch(
                texts,
                model_name=settings.embedding_model,
                device=settings.embedding_device,
                expected_dim=settings.embedding_dimension,
            )
            now = utc_now_iso()
            with db_session(db_path) as conn:
                for row, vec in zip(pending_rows, vectors):
                    conn.execute(
                        """
                        UPDATE agents
                        SET embedding_blob = ?, embedding_model = ?, updated_at = ?
                        WHERE id = ?;
                        """,
                        (
                            serialize_embedding(vec, expected_dim=settings.embedding_dimension),
                            settings.embedding_model,
                            now,
                            row["id"],
                        ),
                    )

    if keys_path is not None and keys_updated:
        keys_path.write_text(json.dumps(existing_keys, indent=2), encoding="utf-8")
        try:
            os.chmod(keys_path, 0o600)
        except OSError:
            pass

    return summary


if __name__ == "__main__":
    results = seed_demo_agents()
    for agent_name, status in results.items():
        print(f"{agent_name}: {status}")
    print(f"Demo credentials stored locally in {DEMO_KEYS_PATH.name} (gitignored).")

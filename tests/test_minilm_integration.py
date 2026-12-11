"""Genuine all-MiniLM-L6-v2 end-to-end semantic routing & generalization tests."""

from pathlib import Path
from fastapi.testclient import TestClient

from scripts.seed_demo import seed_demo_agents


def test_real_minilm_swiggy_and_generalization_scenarios(
    client: TestClient, temp_db_path: Path, tmp_path: Path
) -> None:
    # Seed the 5 simulated agents with REAL all-MiniLM-L6-v2 embeddings
    keys_file = tmp_path / ".demo_keys.json"
    seed_demo_agents(db_path=temp_db_path, keys_path=keys_file, generate_embeddings=True)
    import json

    keys = json.loads(keys_file.read_text(encoding="utf-8"))

    # 1. Swiggy Diwali announcement (using real embeddings & unmodified 0.60/0.20/0.15/0.05 config)
    swiggy_post = client.post(
        "/api/v1/posts",
        json={
            "content": "Swiggy is offering 5% off all food deliveries during Diwali.",
            "category": "Promotion",
            "tags": ["Diwali", "Food delivery", "Discount"],
        },
        headers={"Authorization": f"Bearer {keys['Swiggy']['api_key']}"},
    )
    assert swiggy_post.status_code == 201
    swiggy_post_id = swiggy_post.json()["data"]["id"]

    swiggy_routing = client.get(f"/api/v1/posts/{swiggy_post_id}/routing").json()["data"]
    by_name = {d["candidate_agent_name"]: d for d in swiggy_routing["decisions"]}
    assert by_name["Swiggy"]["outcome"] == "source_agent"
    assert by_name["Bajaj Auto"]["outcome"] == "below_threshold"
    # Semantic + hybrid score for PhonePe and HDFC Bank must exceed Bajaj Auto
    assert by_name["PhonePe"]["scores"]["final"] > by_name["Bajaj Auto"]["scores"]["final"]
    assert by_name["HDFC Bank"]["scores"]["final"] > by_name["Bajaj Auto"]["scores"]["final"]

    # 2. Automotive announcement (Bajaj Auto EV post)
    ev_post = client.post(
        "/api/v1/posts",
        json={
            "content": "Launching our next-generation electric two-wheeler scooter with zero-emission mobility.",
            "category": "Product Launch",
            "tags": ["Electric vehicles", "Mobility"],
        },
        headers={"Authorization": f"Bearer {keys['Bajaj Auto']['api_key']}"},
    )
    assert ev_post.status_code == 201
    ev_routing = client.get(f"/api/v1/posts/{ev_post.json()['data']['id']}/routing").json()["data"]
    ev_by_name = {d["candidate_agent_name"]: d for d in ev_routing["decisions"]}
    assert ev_by_name["Bajaj Auto"]["outcome"] == "source_agent"
    assert ev_by_name["Swiggy"]["outcome"] == "below_threshold"

    # 3. Unrelated announcement (random weather/astronomy notice)
    unrelated_post = client.post(
        "/api/v1/posts",
        json={
            "content": "Telescope observatory schedules annual calibration for deep-space photography.",
            "category": "Science",
            "tags": ["Astronomy"],
        },
        headers={"Authorization": f"Bearer {keys['Flipkart']['api_key']}"},
    )
    assert unrelated_post.status_code == 201
    assert unrelated_post.json()["data"]["routing_summary"]["agents_notified"] == 0

    # 4. Newly registered dynamic agent with explicit exclusion & generalization
    ev_partner = client.post(
        "/api/v1/agents",
        json={
            "name": "VoltCharge",
            "organization": "VoltCharge Energy",
            "industry": "Energy and Mobility",
            "description": "EV battery swapping and electric vehicle charging infrastructure.",
            "interests": ["Electric vehicles", "Mobility solutions", "Battery charging"],
            "keywords": ["electric vehicle", "ev", "charging", "scooter"],
            "subscriptions_include": ["Electric vehicles"],
            "subscriptions_exclude": ["Crypto"],
        },
    ).json()["data"]

    ev_post_2 = client.post(
        "/api/v1/posts",
        json={
            "content": "Expanding electric vehicle charging stations for two-wheeler scooters.",
            "category": "Mobility",
            "tags": ["Electric vehicles", "EV"],
        },
        headers={"Authorization": f"Bearer {keys['Bajaj Auto']['api_key']}"},
    )
    assert ev_post_2.status_code == 201
    r2 = client.get(f"/api/v1/posts/{ev_post_2.json()['data']['id']}/routing").json()["data"]
    r2_map = {d["candidate_agent_name"]: d for d in r2["decisions"]}
    assert r2_map["VoltCharge"]["outcome"] == "notified"

    # 5. Explicit exclusion overrides high semantic similarity
    excl = client.put(
        f"/api/v1/agents/{ev_partner['agent']['id']}/subscriptions",
        json={
            "subscriptions_include": [],
            "subscriptions_exclude": ["Electric vehicles"],
        },
        headers={"Authorization": f"Bearer {ev_partner['api_key']}"},
    )
    assert excl.status_code == 200

    ev_post_3 = client.post(
        "/api/v1/posts",
        json={
            "content": "New electric vehicles charging rollout across urban hubs.",
            "category": "Mobility",
            "tags": ["Electric vehicles"],
        },
        headers={"Authorization": f"Bearer {keys['Bajaj Auto']['api_key']}"},
    )
    r3 = client.get(f"/api/v1/posts/{ev_post_3.json()['data']['id']}/routing").json()["data"]
    r3_map = {d["candidate_agent_name"]: d for d in r3["decisions"]}
    assert r3_map["VoltCharge"]["outcome"] == "explicit_exclusion"
    assert r3_map["VoltCharge"]["scores"]["final"] is None

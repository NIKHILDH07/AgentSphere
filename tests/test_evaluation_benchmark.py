"""Automated tests for Task T6: datasets, evaluation, calibration, and synthetic benchmarks."""

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ai import evaluation as eval_mod
from app.ai.embeddings import validate_and_normalize_vector
from app.ai.routing import RoutingConfig
from app.db import db_session, init_db
from scripts import benchmark_routing as bench_mod
from scripts import run_evaluation as eval_runner

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deterministic_batch_embed(texts, **_kwargs):
    """Deterministic unit vectors per unique text so unit tests stay offline and fast."""
    vecs = []
    for txt in texts:
        arr = np.zeros(384, dtype=np.float32)
        lower = txt.lower()
        if any(w in lower for w in ("food", "restaurant", "dining", "upi", "payment", "cashback")):
            arr[0] = 1.0
        if any(w in lower for w in ("credit card", "banking", "emi", "loan")):
            arr[1] = 1.0
        if any(w in lower for w in ("electric", "ev", "motorcycle", "mobility", "scooter")):
            arr[2] = 1.0
        if any(w in lower for w in ("logistics", "shipping", "warehousing", "last-mile")):
            arr[3] = 1.0
        if np.linalg.norm(arr) == 0.0:
            arr[4] = 1.0
        vecs.append(validate_and_normalize_vector(arr))
    return vecs, 0.5


def test_datasets_exist_separated_and_meet_minimum_size() -> None:
    dev = eval_mod.load_evaluation_dataset(
        PROJECT_ROOT / "evaluation" / "datasets" / "development.json"
    )
    held = eval_mod.load_evaluation_dataset(
        PROJECT_ROOT / "evaluation" / "datasets" / "held_out.json"
    )

    dev_post_ids = {p["id"] for p in dev["posts"]}
    held_post_ids = {p["id"] for p in held["posts"]}
    assert dev_post_ids.isdisjoint(held_post_ids)

    dev_contents = {p["content"].strip().lower() for p in dev["posts"]}
    held_contents = {p["content"].strip().lower() for p in held["posts"]}
    assert dev_contents.isdisjoint(held_contents)

    dev_pairs = [pair for p in dev["posts"] for pair in p["pairs"]]
    held_pairs = [pair for p in held["posts"] for pair in p["pairs"]]
    assert len(dev_pairs) >= 30
    assert len(held_pairs) >= 30

    scenarios = {pair["scenario_type"] for pair in held_pairs}
    for required in (
        "direct",
        "cross_industry",
        "paraphrase",
        "misleading_keyword",
        "unrelated",
        "explicit_exclusion",
        "adversarial",
    ):
        assert required in scenarios, f"Missing scenario type '{required}' in held_out dataset"


def test_classification_metrics_math() -> None:
    m = eval_mod.compute_classification_metrics(tp=8, fp=2, tn=18, fn=2)
    assert m["precision"] == 0.8
    assert m["recall"] == 0.8
    assert m["f1_score"] == 0.8
    assert m["fpr"] == 0.1
    assert m["fnr"] == 0.2
    assert m["accuracy"] == pytest.approx(26 / 30, abs=1e-4)

    zero_m = eval_mod.compute_classification_metrics(tp=0, fp=0, tn=5, fn=0)
    assert zero_m["precision"] == 0.0
    assert zero_m["recall"] == 0.0
    assert zero_m["f1_score"] == 0.0


def test_evaluation_calibration_and_db_persistence_mocked(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(eval_mod, "embed_batch", _deterministic_batch_embed)

    db_path = str(client.app_state_db_path) if hasattr(client, "app_state_db_path") else None
    from app.config import get_settings

    target_db = db_path or str(get_settings().resolved_database_path)
    out_json = tmp_path / "eval_report.json"

    report = eval_runner.run_full_evaluation(
        results_path=out_json,
        db_path=target_db,
        apply_calibrated_to_db=False,
    )
    assert out_json.exists()
    assert 0.20 <= report["calibrated_threshold"] <= 0.65
    assert "false_positives" in report["held_out"]["hybrid_calibrated"]
    assert "false_negatives" in report["held_out"]["hybrid_calibrated"]

    # Verify API exposes persisted evaluation runs cleanly
    resp = client.get("/api/v1/evaluation/runs?run_type=relevance_evaluation")
    assert resp.status_code == 200
    runs = resp.json()["data"]
    assert len(runs) == 4
    splits_algos = {(r["dataset_split"], r["algorithm"]) for r in runs}
    assert splits_algos == {
        ("development", "keyword_baseline"),
        ("development", "hybrid_routing"),
        ("held_out", "keyword_baseline"),
        ("held_out", "hybrid_routing"),
    }


def test_synthetic_benchmark_determinism_and_no_live_table_pollution(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(bench_mod, "embed_batch", _deterministic_batch_embed)

    from app.config import get_settings

    target_db = str(get_settings().resolved_database_path)
    init_db(target_db)
    out_bench = tmp_path / "bench.json"

    payload = bench_mod.run_scalability_benchmarks(
        populations=(5, 10),
        seed=42,
        db_path=target_db,
        results_path=out_bench,
        persist_to_db=True,
    )
    assert out_bench.exists()
    assert [r["agent_count"] for r in payload["results"]] == [5, 10]
    assert all(r["avg_latency_ms"] >= 0.0 for r in payload["results"])

    # Synthetic agents must NEVER be inserted into the live agents or posts tables
    with db_session(target_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM agents;").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM posts;").fetchone()[0] == 0
        bench_rows = conn.execute(
            "SELECT COUNT(*) FROM evaluation_runs WHERE run_type = 'scalability_benchmark';"
        ).fetchone()[0]
        assert bench_rows == 2

    # Fixed seed produces identical synthetic agent specs
    a1 = bench_mod.generate_synthetic_agents(5, seed=42)
    a2 = bench_mod.generate_synthetic_agents(5, seed=42)
    assert [x["description"] for x in a1] == [x["description"] for x in a2]

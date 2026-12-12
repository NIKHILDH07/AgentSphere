"""Run offline keyword-baseline vs. hybrid evaluation and dev-set threshold calibration."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.evaluation import (
    calibrate_threshold_on_dev,
    evaluate_hybrid_routing,
    evaluate_keyword_baseline,
    load_evaluation_dataset,
    prepare_dataset_embeddings,
)
from app.ai.routing import RoutingConfig
from app.db import db_session, init_db, utc_now_iso

DEV_DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "development.json"
HELD_OUT_DATASET_PATH = PROJECT_ROOT / "evaluation" / "datasets" / "held_out.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "evaluation_report.json"


def persist_evaluation_runs(runs: list[dict], db_path: str | None = None) -> None:
    """Replace relevance_evaluation rows idempotently with newly measured runs."""
    init_db(db_path)
    now = utc_now_iso()
    with db_session(db_path) as conn:
        conn.execute("DELETE FROM evaluation_runs WHERE run_type = 'relevance_evaluation';")
        for run in runs:
            metadata = {
                "dataset_name": run.get("dataset_name"),
                "pair_count": run.get("pair_count"),
                "fpr": run.get("fpr"),
                "fnr": run.get("fnr"),
                "accuracy": run.get("accuracy"),
                "threshold": run.get("threshold"),
                "weights": run.get("weights"),
                "false_positives": run.get("false_positives", []),
                "false_negatives": run.get("false_negatives", []),
            }
            if "calibration" in run:
                metadata["calibration"] = run["calibration"]
            conn.execute(
                """
                INSERT INTO evaluation_runs (
                    id, run_type, algorithm, dataset_split,
                    agent_count, post_count, tp, fp, tn, fn,
                    precision, recall, f1_score,
                    avg_latency_ms, median_latency_ms, p95_latency_ms,
                    metadata_json, created_at
                ) VALUES (?, 'relevance_evaluation', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(uuid4()),
                    run["algorithm"],
                    run["dataset_split"],
                    run["agent_count"],
                    run["post_count"],
                    run["tp"],
                    run["fp"],
                    run["tn"],
                    run["fn"],
                    run["precision"],
                    run["recall"],
                    run["f1_score"],
                    run["avg_latency_ms"],
                    run["median_latency_ms"],
                    run["p95_latency_ms"],
                    json.dumps(metadata),
                    now,
                ),
            )


def run_full_evaluation(
    *,
    dev_path: Path = DEV_DATASET_PATH,
    held_out_path: Path = HELD_OUT_DATASET_PATH,
    results_path: Path = RESULTS_PATH,
    db_path: str | None = None,
    keyword_threshold: float = 0.25,
    apply_calibrated_to_db: bool = False,
) -> dict:
    """Execute baseline vs. hybrid evaluation and dev-only calibration."""
    dev_ds = load_evaluation_dataset(dev_path)
    held_ds = load_evaluation_dataset(held_out_path)

    dev_agents, dev_posts = prepare_dataset_embeddings(dev_ds)
    held_agents, held_posts = prepare_dataset_embeddings(held_ds)

    base_cfg = RoutingConfig()  # Initial 0.60 default

    # 1. Keyword-only baseline on both splits
    kw_dev = evaluate_keyword_baseline(dev_ds, keyword_threshold=keyword_threshold)
    kw_held = evaluate_keyword_baseline(held_ds, keyword_threshold=keyword_threshold)

    # 2. Uncalibrated hybrid baseline (threshold=0.60) on dev for comparison
    hyb_dev_initial = evaluate_hybrid_routing(
        dev_ds, config=base_cfg, agent_rows=dev_agents, post_vec_map=dev_posts
    )

    # 3. Calibrate threshold strictly on development split
    calibration = calibrate_threshold_on_dev(
        dev_ds, base_config=base_cfg, agent_rows=dev_agents, post_vec_map=dev_posts
    )
    calibrated_threshold = calibration["calibrated_threshold"]
    calibrated_cfg = replace(base_cfg, threshold=calibrated_threshold)

    # 4. Evaluate calibrated hybrid engine on development & unseen held_out
    hyb_dev_cal = evaluate_hybrid_routing(
        dev_ds, config=calibrated_cfg, agent_rows=dev_agents, post_vec_map=dev_posts
    )
    hyb_dev_cal["calibration"] = {
        "calibrated_threshold": calibrated_threshold,
        "initial_threshold": base_cfg.threshold,
        "initial_dev_f1": hyb_dev_initial["f1_score"],
        "sweep": calibration["sweep"],
    }

    hyb_held_initial = evaluate_hybrid_routing(
        held_ds, config=base_cfg, agent_rows=held_agents, post_vec_map=held_posts
    )
    hyb_held_cal = evaluate_hybrid_routing(
        held_ds, config=calibrated_cfg, agent_rows=held_agents, post_vec_map=held_posts
    )
    hyb_held_cal["calibration"] = {
        "calibrated_from_split": "development",
        "calibrated_threshold": calibrated_threshold,
        "initial_threshold_0_60_f1": hyb_held_initial["f1_score"],
        "initial_threshold_0_60_precision": hyb_held_initial["precision"],
        "initial_threshold_0_60_recall": hyb_held_initial["recall"],
    }

    report = {
        "generated_at": utc_now_iso(),
        "initial_default_threshold": base_cfg.threshold,
        "calibrated_threshold": calibrated_threshold,
        "weights": base_cfg.weights_dict(),
        "development": {
            "keyword_baseline": kw_dev,
            "hybrid_initial_0_60": hyb_dev_initial,
            "hybrid_calibrated": hyb_dev_cal,
            "threshold_sweep": calibration["sweep"],
        },
        "held_out": {
            "keyword_baseline": kw_held,
            "hybrid_initial_0_60": hyb_held_initial,
            "hybrid_calibrated": hyb_held_cal,
        },
    }

    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Persist primary comparison runs to SQLite evaluation_runs (held_out + dev)
    persist_evaluation_runs(
        [hyb_held_cal, kw_held, hyb_dev_cal, kw_dev],
        db_path=db_path,
    )

    if apply_calibrated_to_db:
        with db_session(db_path) as conn:
            conn.execute(
                """
                INSERT INTO routing_config (
                    id, semantic_weight, keyword_weight, industry_weight, feedback_weight,
                    relevance_threshold, max_recipients, allow_subscription_override,
                    is_experimental, updated_at
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(id) DO UPDATE SET
                    relevance_threshold = excluded.relevance_threshold,
                    is_experimental = 0,
                    updated_at = excluded.updated_at;
                """,
                (
                    calibrated_cfg.semantic_weight,
                    calibrated_cfg.keyword_weight,
                    calibrated_cfg.industry_weight,
                    calibrated_cfg.feedback_weight,
                    calibrated_threshold,
                    calibrated_cfg.max_recipients,
                    int(calibrated_cfg.allow_subscription_override),
                    utc_now_iso(),
                ),
            )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentSphere relevance evaluation.")
    parser.add_argument("--apply-calibrated", action="store_true", help="Persist calibrated threshold to routing_config.")
    args = parser.parse_args()

    report = run_full_evaluation(apply_calibrated_to_db=args.apply_calibrated)
    cal_t = report["calibrated_threshold"]
    print(f"Calibrated threshold (development split only): {cal_t:.2f}")
    for split in ("development", "held_out"):
        print(f"\n=== {split.upper()} ===")
        for key in ("keyword_baseline", "hybrid_initial_0_60", "hybrid_calibrated"):
            r = report[split][key]
            print(
                f"  {key:20s} | pairs={r['pair_count']} TP={r['tp']} FP={r['fp']} TN={r['tn']} FN={r['fn']} "
                f"| P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1_score']:.4f} "
                f"FPR={r['fpr']:.4f} FNR={r['fnr']:.4f} | avg_lat={r['avg_latency_ms']:.3f} ms"
            )
    print("\nDevelopment Threshold Sweep:")
    for row in report["development"]["threshold_sweep"]:
        print(
            f"  th={row['threshold']:.2f} | TP={row['tp']:2d} FP={row['fp']:2d} TN={row['tn']:2d} FN={row['fn']:2d} "
            f"| P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1_score']:.4f}"
        )


if __name__ == "__main__":
    main()

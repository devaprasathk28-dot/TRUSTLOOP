#!/usr/bin/env python3
"""
TRUSTLOOP Step 3.5.4 Physical Capture Replay Harness
Replays the exact original recorded physical MQTT captures through the
current production decision pipeline and logs full packet-by-packet traces.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.features import FeatureExtractor
from app.hybrid import HybridArbiter
from app.model import ModelManager
from app.network_health import NetworkHealthMonitor
from app.reliability import ReliabilityEngine
from app.temporal import TemporalIntelligenceEngine

ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = ROOT / "evaluation" / "baselines" / "step3_5"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ReplayHarness")


def replay_file(file_name: str, exp_label: str) -> List[Dict[str, Any]]:
    path = BASELINES_DIR / file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing capture file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("records", [])
    logger.info(f"Loaded {len(records)} records from {file_name} ({exp_label})")

    # Instantiate fresh pipeline components for clean evaluation trace
    rule_engine = ReliabilityEngine()
    feat_extractor = FeatureExtractor()
    model_mgr = ModelManager.get_instance()
    temp_engine = TemporalIntelligenceEngine()
    net_monitor = NetworkHealthMonitor()

    arbiter = HybridArbiter(
        reliability_engine=rule_engine,
        feature_extractor=feat_extractor,
        model_manager=model_mgr,
        temporal_engine=temp_engine,
        network_monitor=net_monitor,
    )

    replayed_results = []

    for idx, r in enumerate(records):
        # Extract payload structure as published by ESP32
        payload = {
            "schema_version": 1,
            "node_id": "node-01",
            "seq": r["sequence_number"],
            "uptime_ms": r["uptime_ms"],
            "sensor_count": r.get("sensor_count", 3),
            "sensor_1_c": r["sensor_1_c"],
            "sensor_1_valid": r["sensor_1_valid"],
            "sensor_2_c": r["sensor_2_c"],
            "sensor_2_valid": r["sensor_2_valid"],
            "sensor_3_c": r["sensor_3_c"],
            "sensor_3_valid": r["sensor_3_valid"],
        }

        # Parse timestamp
        ts_str = r.get("timestamp_utc")
        if ts_str:
            ts = datetime.fromisoformat(ts_str).timestamp()
        else:
            ts = idx * 2.0

        # Evaluate through full pipeline
        assess = arbiter.evaluate(payload, received_timestamp=ts)

        # Extract metrics
        diag = assess.diagnostics
        feat = diag.get("features_snapshot", {})
        temp_diag = diag.get("temporal_assessment", {}) or {}
        net_diag = diag.get("network_assessment", {}) or {}
        ml_diag = diag.get("ml_prediction", {}) or {}

        replayed_results.append({
            "seq": payload["seq"],
            "uptime_ms": payload["uptime_ms"],
            "s1": payload["sensor_1_c"],
            "s2": payload["sensor_2_c"],
            "s3": payload["sensor_3_c"],
            "v1": payload["sensor_1_valid"],
            "v2": payload["sensor_2_valid"],
            "v3": payload["sensor_3_valid"],
            "max_pairwise_diff_c": feat.get("max_pairwise_diff_c"),
            "rate_concordance": feat.get("rate_concordance"),
            "rule_decision": assess.rule_decision.value,
            "rule_score": assess.rule_score,
            "ml_predicted_class": ml_diag.get("predicted_class"),
            "ml_confidence": ml_diag.get("confidence"),
            "temporal_status": assess.temporal_status,
            "temporal_change_point": temp_diag.get("concordant_change_point", False),
            "network_status": assess.network_status,
            "final_decision": assess.final_decision.value,
            "arbiter_reason": assess.arbiter_reason,
        })

    return replayed_results


if __name__ == "__main__":
    joint_res = replay_file("experiment_joint.json", "Joint Thermal Shift")
    single_res = replay_file("experiment_single.json", "Single-Probe Warming")
    disc_res = replay_file("experiment_disconnect_recovery.json", "Disconnect & Recovery")

    out_path = BASELINES_DIR / "replay_audit_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "replay_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "joint_heating_replay": joint_res,
            "single_probe_replay": single_res,
            "disconnect_recovery_replay": disc_res,
        }, f, indent=2)

    print(f"\nAll 3 replays complete. Saved full audit JSON to: {out_path}")

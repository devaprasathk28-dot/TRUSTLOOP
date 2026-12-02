#!/usr/bin/env python3
"""
TRUSTLOOP Step 3.5.2 Physical Experiment Runner
Captures live telemetry from the physical ESP32 on MQTT topic trustloop/node-01/raw,
evaluates each packet through the production ReliabilityEngine and HybridArbiter,
records decisions, deltas, and sensor states, and persists to SQLite and JSON artifacts.
"""

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.reliability import ReliabilityEngine, Decision
from app.hybrid import HybridArbiter
import paho.mqtt.client as mqtt

# Load .env for credentials
ENV_PATH = ROOT / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

MQTT_HOST = os.getenv("TRUSTLOOP_MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("TRUSTLOOP_MQTT_PORT", "1883"))
MQTT_USER = os.getenv("TRUSTLOOP_MQTT_USER", "trustloop")
MQTT_PASSWORD = os.getenv("TRUSTLOOP_MQTT_PASSWORD", "")
DB_PATH = ROOT / "data" / "trustloop.db"
OUTPUT_DIR = ROOT / "evaluation" / "baselines" / "step3_5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ExperimentRunner")


class PhysicalExperimentRunner:
    def __init__(self, experiment_type: str, duration_sec: int = 60, min_packets: int = 20):
        self.experiment_type = experiment_type
        self.duration_sec = duration_sec
        self.min_packets = min_packets
        self.captured_records = []
        self.rel_engine = ReliabilityEngine()
        self.hybrid_arbiter = HybridArbiter()
        self.running = False

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            now_iso = datetime.now(timezone.utc).isoformat()
            now_ts = time.time()

            # Evaluate with ReliabilityEngine
            rule_assessment = self.rel_engine.evaluate(payload, received_timestamp=now_ts)

            # Evaluate with HybridArbiter
            hybrid_res = self.hybrid_arbiter.evaluate(
                payload,
                received_timestamp=now_ts,
                rule_assessment=rule_assessment,
            )

            # Extract fields
            seq = payload.get("seq")
            uptime = payload.get("uptime_ms")
            s1 = payload.get("sensor_1_c")
            s2 = payload.get("sensor_2_c")
            s3 = payload.get("sensor_3_c")
            v1 = payload.get("sensor_1_valid", False)
            v2 = payload.get("sensor_2_valid", False)
            v3 = payload.get("sensor_3_valid", False)
            count = payload.get("sensor_count", 0)

            # Pairwise deltas
            valid_temps = []
            if v1 and s1 is not None: valid_temps.append(s1)
            if v2 and s2 is not None: valid_temps.append(s2)
            if v3 and s3 is not None: valid_temps.append(s3)

            max_delta = 0.0
            if len(valid_temps) >= 2:
                max_delta = max(valid_temps) - min(valid_temps)

            record = {
                "timestamp_utc": now_iso,
                "sequence_number": seq,
                "uptime_ms": uptime,
                "sensor_count": count,
                "sensor_1_c": s1, "sensor_1_valid": v1,
                "sensor_2_c": s2, "sensor_2_valid": v2,
                "sensor_3_c": s3, "sensor_3_valid": v3,
                "max_pairwise_delta_c": round(max_delta, 3),
                "rule_decision": rule_assessment.decision.value,
                "rule_score": rule_assessment.reliability_score,
                "hybrid_decision": hybrid_res.final_decision.value,
                "hybrid_confidence": round(hybrid_res.ml_confidence or 1.0, 3),
                "temporal_status": hybrid_res.temporal_status,
                "network_status": hybrid_res.network_status,
                "primary_reason": hybrid_res.arbiter_reason,
            }

            self.captured_records.append(record)

            # Log formatted line
            s_str = f"S1:{s1 if v1 else 'ERR'} S2:{s2 if v2 else 'ERR'} S3:{s3 if v3 else 'ERR'}"
            conf = hybrid_res.ml_confidence or 1.0
            logger.info(
                f"[{self.experiment_type.upper()}] SEQ:{seq:4d} | {s_str} | "
                f"Δmax:{max_delta:4.2f}°C | Dec:{hybrid_res.final_decision.value} (Conf:{conf:.2f})"
            )

            # Persist to database
            self.persist_to_db(payload, now_iso, rule_assessment, hybrid_res)

        except Exception as e:
            logger.error(f"Error processing packet: {e}", exc_info=True)

    def persist_to_db(self, payload, received_at, rule_assessment, hybrid_res):
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO sensor_messages (
                    received_at, topic, node_id, sequence_number, uptime_ms,
                    sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                    sensor_3_c, sensor_3_valid, validation_status, validation_reason, raw_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                received_at,
                "trustloop/node-01/raw",
                payload.get("node_id", "node-01"),
                payload.get("seq"),
                payload.get("uptime_ms"),
                payload.get("sensor_1_c"),
                int(payload.get("sensor_1_valid", False)),
                payload.get("sensor_2_c"),
                int(payload.get("sensor_2_valid", False)),
                payload.get("sensor_3_c"),
                int(payload.get("sensor_3_valid", False)),
                "VALID",
                f"Experiment: {self.experiment_type}",
                json.dumps(payload),
            ))
            msg_id = cur.lastrowid

            diag = rule_assessment.to_dict()
            diag["hybrid"] = hybrid_res.to_dict()

            cur.execute("""
                INSERT INTO reliability_assessments (
                    message_id, received_at, node_id, decision,
                    reliability_score, primary_reason, reasons, diagnostics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                msg_id,
                received_at,
                payload.get("node_id", "node-01"),
                hybrid_res.final_decision.value,
                rule_assessment.reliability_score,
                hybrid_res.arbiter_reason,
                json.dumps(rule_assessment.reasons),
                json.dumps(diag),
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Failed to persist to SQLite: {e}")

    def run(self):
        client = mqtt.Client(client_id=f"exp_runner_{self.experiment_type}", protocol=mqtt.MQTTv311)
        if MQTT_USER:
            client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
        client.on_message = self.on_message

        logger.info(f"Connecting to MQTT broker at {MQTT_HOST}:{MQTT_PORT}...")
        client.connect(MQTT_HOST, MQTT_PORT, 60)
        client.subscribe("trustloop/node-01/raw")
        client.loop_start()

        start_time = time.time()
        logger.info(f"=== Starting Experiment: {self.experiment_type} (Duration: {self.duration_sec}s) ===")

        try:
            while time.time() - start_time < self.duration_sec:
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("Experiment interrupted by user.")
        finally:
            client.loop_stop()
            client.disconnect()

        logger.info(f"Experiment finished. Captured {len(self.captured_records)} packets.")

        # Save artifact
        out_path = OUTPUT_DIR / f"experiment_{self.experiment_type}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "experiment_type": self.experiment_type,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": round(time.time() - start_time, 2),
                "total_packets": len(self.captured_records),
                "records": self.captured_records,
            }, f, indent=2)
        logger.info(f"Results saved to: {out_path}")
        return self.captured_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run physical TRUSTLOOP experiments")
    parser.add_argument("--mode", choices=["joint", "single", "disconnect", "baseline"], required=True,
                        help="Experiment mode: joint, single, disconnect, or baseline")
    parser.add_argument("--duration", type=int, default=60, help="Duration to capture in seconds")
    args = parser.parse_args()

    runner = PhysicalExperimentRunner(experiment_type=args.mode, duration_sec=args.duration)
    runner.run()

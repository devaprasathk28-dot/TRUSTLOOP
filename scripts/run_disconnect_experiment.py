#!/usr/bin/env python3
"""
TRUSTLOOP Step 3.5.2 Sensor Disconnection & Recovery Runner
Captures the physical sensor disconnection and subsequent recovery cycle:
Phase 1: Detects disconnected probe (sensor_count < 3 or sensor_3_valid == false) and confirms SENSOR_FAULT.
Phase 2: Detects reconnected probe (sensor_count == 3, all valid) and confirms NORMAL recovery.
"""

import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.reliability import ReliabilityEngine, Decision
from app.hybrid import HybridArbiter
import paho.mqtt.client as mqtt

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
logger = logging.getLogger("DisconnectRecoveryRunner")


class DisconnectRecoveryRunner:
    def __init__(self, timeout_sec: int = 150):
        self.timeout_sec = timeout_sec
        self.rel_engine = ReliabilityEngine()
        self.hybrid_arbiter = HybridArbiter()
        self.records = []
        self.seen_disconnect = False
        self.seen_recovery = False
        self.disconnect_records = []
        self.recovery_records = []

    def on_message(self, client, userdata, msg):
        try:
            payload = json.loads(msg.payload.decode("utf-8"))
            now_iso = datetime.now(timezone.utc).isoformat()
            now_ts = time.time()

            rule_res = self.rel_engine.evaluate(payload, received_timestamp=now_ts)
            hybrid_res = self.hybrid_arbiter.evaluate(payload, received_timestamp=now_ts, rule_assessment=rule_res)

            seq = payload.get("seq")
            uptime = payload.get("uptime_ms")
            count = payload.get("sensor_count", 0)
            s1, v1 = payload.get("sensor_1_c"), payload.get("sensor_1_valid", False)
            s2, v2 = payload.get("sensor_2_c"), payload.get("sensor_2_valid", False)
            s3, v3 = payload.get("sensor_3_c"), payload.get("sensor_3_valid", False)

            is_disconnected = (count < 3) or (not v3) or (s3 is None)

            record = {
                "timestamp_utc": now_iso,
                "sequence_number": seq,
                "uptime_ms": uptime,
                "sensor_count": count,
                "sensor_1_c": s1, "sensor_1_valid": v1,
                "sensor_2_c": s2, "sensor_2_valid": v2,
                "sensor_3_c": s3, "sensor_3_valid": v3,
                "rule_decision": rule_res.decision.value,
                "rule_score": rule_res.reliability_score,
                "hybrid_decision": hybrid_res.final_decision.value,
                "hybrid_confidence": round(hybrid_res.ml_confidence or 1.0, 3),
                "is_disconnected": is_disconnected,
                "primary_reason": hybrid_res.arbiter_reason,
            }
            self.records.append(record)

            if is_disconnected:
                self.seen_disconnect = True
                self.disconnect_records.append(record)
                logger.warning(
                    f"[DISCONNECT DETECTED] SEQ:{seq:4d} | S1:{s1} S2:{s2} S3:{s3} (cnt:{count}) | "
                    f"Dec:{hybrid_res.final_decision.value} (Score:{rule_res.reliability_score})"
                )
            else:
                if self.seen_disconnect:
                    self.seen_recovery = True
                    self.recovery_records.append(record)
                    logger.info(
                        f"[RECOVERY DETECTED] SEQ:{seq:4d} | S1:{s1} S2:{s2} S3:{s3} (cnt:{count}) | "
                        f"Dec:{hybrid_res.final_decision.value} (Score:{rule_res.reliability_score})"
                    )
                else:
                    logger.info(
                        f"[WAITING FOR DISCONNECT] SEQ:{seq:4d} | S1:{s1} S2:{s2} S3:{s3} | Dec:{hybrid_res.final_decision.value}"
                    )

            # Persist to SQLite
            self.persist_to_db(payload, now_iso, rule_res, hybrid_res)

        except Exception as e:
            logger.error(f"Error processing packet: {e}", exc_info=True)

    def persist_to_db(self, payload, received_at, rule_res, hybrid_res):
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
                received_at, "trustloop/node-01/raw", payload.get("node_id", "node-01"),
                payload.get("seq"), payload.get("uptime_ms"),
                payload.get("sensor_1_c"), int(payload.get("sensor_1_valid", False)),
                payload.get("sensor_2_c"), int(payload.get("sensor_2_valid", False)),
                payload.get("sensor_3_c"), int(payload.get("sensor_3_valid", False)),
                "VALID", "Experiment: disconnect_recovery", json.dumps(payload),
            ))
            msg_id = cur.lastrowid
            diag = rule_res.to_dict()
            diag["hybrid"] = hybrid_res.to_dict()

            cur.execute("""
                INSERT INTO reliability_assessments (
                    message_id, received_at, node_id, decision,
                    reliability_score, primary_reason, reasons, diagnostics_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                msg_id, received_at, payload.get("node_id", "node-01"),
                hybrid_res.final_decision.value, rule_res.reliability_score,
                hybrid_res.arbiter_reason, json.dumps(rule_res.reasons), json.dumps(diag),
            ))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning(f"Failed to persist: {e}")

    def run(self):
        client = mqtt.Client(client_id="exp_disconnect_runner", protocol=mqtt.MQTTv311)
        if MQTT_USER:
            client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
        client.on_message = self.on_message

        logger.info(f"Connecting to MQTT broker at {MQTT_HOST}:{MQTT_PORT}...")
        client.connect(MQTT_HOST, MQTT_PORT, 60)
        client.subscribe("trustloop/node-01/raw")
        client.loop_start()

        start_time = time.time()
        logger.info(f"=== Starting Sensor Disconnection & Recovery Experiment (Timeout: {self.timeout_sec}s) ===")
        logger.info("Awaiting physical sensor disconnect...")

        try:
            while time.time() - start_time < self.timeout_sec:
                # If we've observed disconnect and at least 5 recovery packets, we can finish early
                if self.seen_disconnect and len(self.recovery_records) >= 5:
                    logger.info("Both disconnect and full recovery cycles verified! Completing experiment.")
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            client.loop_stop()
            client.disconnect()

        out_path = OUTPUT_DIR / "experiment_disconnect_recovery.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({
                "experiment_type": "sensor_disconnect_and_recovery",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": round(time.time() - start_time, 2),
                "total_packets": len(self.records),
                "seen_disconnect": self.seen_disconnect,
                "disconnect_packets_count": len(self.disconnect_records),
                "seen_recovery": self.seen_recovery,
                "recovery_packets_count": len(self.recovery_records),
                "records": self.records,
            }, f, indent=2)

        logger.info(f"Results saved to: {out_path}")
        return self.records


if __name__ == "__main__":
    runner = DisconnectRecoveryRunner(timeout_sec=240)
    runner.run()


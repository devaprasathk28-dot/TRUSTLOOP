
import json
import logging
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import paho.mqtt.client as mqtt

import sys

# TRUSTLOOP paths
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
DB_PATH = DATA_DIR / "trustloop.db"

DATA_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# Load .env file if present
ENV_PATH = ROOT / ".env"
if ENV_PATH.exists():
    try:
        with open(ENV_PATH, "r", encoding="utf-8") as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _v = _line.split("=", 1)
                    os.environ.setdefault(_k.strip(), _v.strip())
    except Exception:
        pass

# MQTT settings: local laptop broker
MQTT_HOST = os.getenv("TRUSTLOOP_MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.getenv("TRUSTLOOP_MQTT_PORT", "1883"))
MQTT_USER = os.getenv("TRUSTLOOP_MQTT_USER", "trustloop")
MQTT_PASSWORD = os.getenv("TRUSTLOOP_MQTT_PASSWORD", "")
MQTT_TOPIC = "trustloop/+/raw"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(LOG_DIR / "gateway.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("trustloop.gateway")

# Reliability assessment engine
try:
    from app.reliability import Decision, DiagnosticCheck, ReliabilityAssessment, ReliabilityEngine
except ModuleNotFoundError:
    from reliability import Decision, DiagnosticCheck, ReliabilityAssessment, ReliabilityEngine

reliability_engine = ReliabilityEngine()
try:
    from app.hybrid import HybridArbiter
    hybrid_arbiter = HybridArbiter(reliability_engine=reliability_engine)
except Exception as _e:
    logger.warning("Could not initialize HybridArbiter in gateway: %s", _e)
    hybrid_arbiter = None


def initialise_database():
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        # Preserve original sensor_messages table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sensor_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                received_at TEXT NOT NULL,
                topic TEXT NOT NULL,
                node_id TEXT,
                sequence_number INTEGER,
                uptime_ms INTEGER,
                sensor_1_c REAL,
                sensor_1_valid INTEGER,
                sensor_2_c REAL,
                sensor_2_valid INTEGER,
                sensor_3_c REAL,
                sensor_3_valid INTEGER,
                validation_status TEXT NOT NULL,
                validation_reason TEXT NOT NULL,
                raw_payload TEXT NOT NULL
            )
        """)
        # Companion table for explainable reliability assessment
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reliability_assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER,
                received_at TEXT NOT NULL,
                node_id TEXT,
                decision TEXT NOT NULL,
                reliability_score REAL NOT NULL,
                primary_reason TEXT NOT NULL,
                reasons TEXT NOT NULL,
                diagnostics_json TEXT NOT NULL,
                FOREIGN KEY(message_id) REFERENCES sensor_messages(id)
            )
        """)

        # Backward-compatible migration: add sensor 3 fields when absent.
        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(sensor_messages)")
        }
        for column_name, column_type in (
            ("sensor_3_c", "REAL"),
            ("sensor_3_valid", "INTEGER"),
        ):
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE sensor_messages ADD COLUMN {column_name} {column_type}"
                )

        conn.commit()
    finally:
        conn.close()


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def validate_payload(payload):
    """Return a status and reasons; never silently trust incoming values."""
    if not isinstance(payload, dict):
        return "INVALID", "JSON root must be an object"

    required = [
        "node_id", "seq", "uptime_ms",
        "sensor_1_c", "sensor_1_valid",
        "sensor_2_c", "sensor_2_valid",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        return "INVALID", "Missing fields: " + ", ".join(missing)

    if not isinstance(payload["node_id"], str) or not payload["node_id"].strip():
        return "INVALID", "node_id must be a non-empty string"

    for key in ("seq", "uptime_ms"):
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return "INVALID", f"{key} must be a non-negative integer"

    reasons = []

    for i in (1, 2):
        temperature = payload[f"sensor_{i}_c"]
        valid_flag = payload[f"sensor_{i}_valid"]

        if not isinstance(valid_flag, bool):
            return "INVALID", f"sensor_{i}_valid must be boolean"

        if valid_flag:
            if not finite_number(temperature):
                return "INVALID", f"sensor_{i}_c must be a finite number"
            if not (-55 <= temperature <= 125):
                reasons.append(f"sensor_{i} temperature outside DS18B20 range")
        else:
            if temperature is not None and not finite_number(temperature):
                return "INVALID", f"sensor_{i}_c must be a finite number or null"
            reasons.append(f"sensor_{i} reports invalid reading")

    if "sensor_3_c" in payload or "sensor_3_valid" in payload:
        temp_3 = payload.get("sensor_3_c")
        valid_3 = payload.get("sensor_3_valid")
        if valid_3 is not None and not isinstance(valid_3, bool):
            return "INVALID", "sensor_3_valid must be boolean"
        if temp_3 is not None and not finite_number(temp_3):
            return "INVALID", "sensor_3_c must be a finite number"
        if valid_3 and temp_3 is not None and not (-55 <= temp_3 <= 125):
            reasons.append("sensor_3 temperature outside DS18B20 range")
        if valid_3 is False:
            reasons.append("sensor_3 reports invalid reading")

    if reasons:
        return "WARNING", "; ".join(reasons)

    return "VALID", "Required fields and basic temperature checks passed"


def store_message(
    topic,
    raw_payload,
    payload,
    status,
    reason,
    received_timestamp: Optional[float] = None,
):
    if received_timestamp is not None:
        received_at = datetime.fromtimestamp(received_timestamp, tz=timezone.utc).isoformat()
    else:
        received_at = datetime.now(timezone.utc).isoformat()

    def number_or_none(key):
        value = payload.get(key)
        return value if finite_number(value) else None

    def flag_or_none(key):
        value = payload.get(key)
        return int(value) if isinstance(value, bool) else None

    diagnostics_dict = None
    if status == "INVALID" and "malformed" in reason.lower():
        assessment = ReliabilityAssessment(
            decision=Decision.UNCERTAIN,
            reliability_score=0.0,
            calibrated_probability=None,
            primary_reason=reason,
            reasons=[reason],
            checks=[
                DiagnosticCheck(
                    name="json_syntax",
                    passed=False,
                    penalty=100.0,
                    reason=reason,
                )
            ],
            metrics={},
            timestamp=received_at,
        )
        diagnostics_dict = assessment.to_dict()
    else:
        assessment = reliability_engine.evaluate(payload, received_timestamp=received_timestamp)
        diagnostics_dict = assessment.to_dict()
        if hybrid_arbiter is not None:
            try:
                hybrid_res = hybrid_arbiter.evaluate(
                    payload,
                    received_timestamp=received_timestamp,
                    rule_assessment=assessment,
                )
                diagnostics_dict["hybrid"] = hybrid_res.to_dict()
            except Exception as _h_err:
                logger.debug("Hybrid evaluation skipped: %s", _h_err)

    conn = sqlite3.connect(DB_PATH)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO sensor_messages (
                received_at, topic, node_id, sequence_number, uptime_ms,
                sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                sensor_3_c, sensor_3_valid,
                validation_status, validation_reason, raw_payload
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            received_at,
            topic,
            payload.get("node_id"),
            payload.get("seq"),
            payload.get("uptime_ms"),
            number_or_none("sensor_1_c"),
            flag_or_none("sensor_1_valid"),
            number_or_none("sensor_2_c"),
            flag_or_none("sensor_2_valid"),
            number_or_none("sensor_3_c"),
            flag_or_none("sensor_3_valid"),
            status,
            reason,
            raw_payload,
        ))
        message_id = cursor.lastrowid

        cursor.execute("""
            INSERT INTO reliability_assessments (
                message_id, received_at, node_id, decision,
                reliability_score, primary_reason, reasons, diagnostics_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            message_id,
            received_at,
            payload.get("node_id"),
            assessment.decision.value,
            assessment.reliability_score,
            assessment.primary_reason,
            json.dumps(assessment.reasons),
            json.dumps(diagnostics_dict),
        ))
        conn.commit()
    finally:
        conn.close()

    logger.info(
        "status=%s decision=%s score=%.1f node=%s seq=%s sensor1=%s sensor2=%s reason=%s | %s",
        status,
        assessment.decision.value,
        assessment.reliability_score,
        payload.get("node_id"),
        payload.get("seq"),
        payload.get("sensor_1_c"),
        payload.get("sensor_2_c"),
        reason,
        assessment.primary_reason,
    )
    return message_id, assessment


def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code.is_failure:
        logger.error("MQTT connection failed: %s", reason_code)
        return

    logger.info("Connected to MQTT broker at %s:%s", MQTT_HOST, MQTT_PORT)
    client.subscribe(MQTT_TOPIC, qos=0)
    logger.info("Subscribed to %s", MQTT_TOPIC)


def ingest_raw(
    raw_payload: str,
    topic: str = "trustloop/node-01/raw",
    received_timestamp: Optional[float] = None,
):
    """Ingest a raw string payload through JSON parsing, validation, reliability, and database persistence."""
    try:
        payload = json.loads(raw_payload)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed JSON received on %s: %s", topic, exc)
        return store_message(
            topic, raw_payload, {},
            "INVALID", f"Malformed JSON: {exc.msg}",
            received_timestamp=received_timestamp,
        )

    status, reason = validate_payload(payload)
    return store_message(topic, raw_payload, payload, status, reason, received_timestamp=received_timestamp)


def ingest_payload(
    payload: dict,
    topic: str | None = None,
    received_timestamp: Optional[float] = None,
):
    """Ingest a structured payload directly through the validation, reliability, and database pipeline.

    Reuses the existing pipeline and reliability engine without requiring Mosquitto or network I/O.
    """
    if topic is None:
        node_id = payload.get("node_id", "sim-node-01")
        topic = f"trustloop/{node_id}/raw"
    raw_payload = json.dumps(payload)
    status, reason = validate_payload(payload)
    return store_message(topic, raw_payload, payload, status, reason, received_timestamp=received_timestamp)


def on_message(client, userdata, message):
    raw_payload = message.payload.decode("utf-8", errors="replace")
    ingest_raw(raw_payload, message.topic)



def main():
    initialise_database()

    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=os.getenv("TRUSTLOOP_MQTT_CLIENT_ID", f"trustloop-python-gateway-{os.getpid()}"),
    )
    if MQTT_USER and MQTT_PASSWORD:
        client.username_pw_set(MQTT_USER, MQTT_PASSWORD)
    elif MQTT_USER:
        client.username_pw_set(MQTT_USER)
    client.on_connect = on_connect
    client.on_message = on_message
    client.reconnect_delay_set(min_delay=1, max_delay=30)

    logger.info("Starting TRUSTLOOP gateway")
    logger.info("Database: %s", DB_PATH)

    try:
        client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
        client.loop_forever()
    except KeyboardInterrupt:
        logger.info("Gateway stopped by user")
    except Exception:
        logger.exception("Gateway stopped because of an error")
        raise
    finally:
        client.disconnect()


if __name__ == "__main__":
    main()

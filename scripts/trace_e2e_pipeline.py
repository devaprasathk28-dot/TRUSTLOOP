import json
import time
from datetime import datetime, timezone
from pathlib import Path
import paho.mqtt.client as mqtt
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys_path_added = False
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gateway import ingest_raw
from app.api import app

# 1. Load credentials
ENV_PATH = ROOT / ".env"
creds = {}
if ENV_PATH.exists():
    with open(ENV_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                creds[k.strip()] = v.strip()

host = creds.get("TRUSTLOOP_MQTT_HOST", "127.0.0.1")
port = int(creds.get("TRUSTLOOP_MQTT_PORT", "1883"))
user = creds.get("TRUSTLOOP_MQTT_USER", "trustloop")
password = creds.get("TRUSTLOOP_MQTT_PASSWORD", "")

print("=== TRUSTLOOP END-TO-END PIPELINE TRACE ===")
print(f"Connecting to MQTT broker at {host}:{port} as user='{user}'...")

# Distinct controlled telemetry payload
test_seq = 99901
test_payload = {
    "schema_version": 1,
    "node_id": "node-01",
    "seq": test_seq,
    "uptime_ms": 15000000,
    "sensor_count": 3,
    "sensor_1_c": 28.50,
    "sensor_1_valid": True,
    "sensor_2_c": 28.56,
    "sensor_2_valid": True,
    "sensor_3_c": 28.50,
    "sensor_3_valid": True,
    "is_simulated": False
}
raw_str = json.dumps(test_payload)
test_topic = "trustloop/node-01/raw"

received_records = []

# Gateway subscriber
def on_gateway_connect(client, userdata, flags, rc, properties=None):
    client.subscribe(test_topic)

def on_gateway_message(client, userdata, msg):
    payload_str = msg.payload.decode("utf-8")
    # Execute full gateway pipeline
    mid, assess = ingest_raw(payload_str, topic=msg.topic)
    received_records.append((mid, assess))

gw_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="trustloop-gw-trace")
if user and password:
    gw_client.username_pw_set(user, password)
gw_client.on_connect = on_gateway_connect
gw_client.on_message = on_gateway_message

gw_client.connect(host, port, 10)
gw_client.loop_start()
time.sleep(1)

# Publisher
pub_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="trustloop-pub-trace")
if user and password:
    pub_client.username_pw_set(user, password)
pub_client.connect(host, port, 10)

print(f"Publishing fresh packet to {test_topic} with seq={test_seq}...")
pub_client.publish(test_topic, raw_str, qos=0)
time.sleep(2)

gw_client.loop_stop()
pub_client.disconnect()
gw_client.disconnect()

if not received_records:
    print("FAILED: No message ingested by gateway.")
    sys.exit(1)

new_msg_id, new_assessment = received_records[0]
print(f"\n[1. MQTT & Ingestion]: Packet successfully received and ingested.")
print(f"  Message ID: {new_msg_id}")
print(f"  Assessment Decision: {new_assessment.decision.value}")
print(f"  Score: {new_assessment.reliability_score}")
print(f"  Primary Reason: {new_assessment.primary_reason}")

# 2. Database verification
import sqlite3
conn = sqlite3.connect(ROOT / "data" / "trustloop.db")
conn.row_factory = sqlite3.Row
msg_row = conn.execute("SELECT * FROM sensor_messages WHERE id = ?", (new_msg_id,)).fetchone()
assess_row = conn.execute("SELECT * FROM reliability_assessments WHERE message_id = ?", (new_msg_id,)).fetchone()
conn.close()

print(f"\n[2. Database Persistence]:")
print(f"  sensor_messages row #{msg_row['id']}: node={msg_row['node_id']}, seq={msg_row['sequence_number']}, s1={msg_row['sensor_1_c']}, s2={msg_row['sensor_2_c']}, s3={msg_row['sensor_3_c']}")
print(f"  reliability_assessments row #{assess_row['id']}: decision={assess_row['decision']}, score={assess_row['reliability_score']}")

diag = json.loads(assess_row["diagnostics_json"])
hybrid = diag.get("hybrid", {})
print(f"\n[3. Hybrid AI/ML Arbiter Diagnostics in DB]:")
print(f"  Hybrid Decision: {hybrid.get('final_decision')}")
print(f"  Rule Decision: {hybrid.get('rule_decision')}")
print(f"  ML Predicted Class: {hybrid.get('ml_decision')}")
print(f"  ML Calibrated Confidence: {hybrid.get('ml_confidence')}")
print(f"  ML Latency: {hybrid.get('ml_latency_ms')} ms")
print(f"  Model Version: {hybrid.get('model_version')}")
print(f"  Arbiter Reason: {hybrid.get('arbiter_reason')}")

# 4. API verification
client = TestClient(app)
api_res = client.get("/api/reliability/assessments?limit=1")
latest_api_item = api_res.json()[0]

print(f"\n[4. API Response Verification]:")
print(f"  HTTP Status: {api_res.status_code}")
print(f"  Served Assessment ID: {latest_api_item['id']} (Matches DB: {latest_api_item['id'] == assess_row['id']})")
print(f"  Served Hybrid Decision: {latest_api_item.get('hybrid_decision')}")
print(f"  Served ML Prediction: {latest_api_item.get('ml_predicted_class')} ({latest_api_item.get('ml_confidence')})")
print(f"  Served Arbiter Reason: {latest_api_item.get('arbiter_reason')}")

print("\n=== PIPELINE TRACE COMPLETE: SUCCESS ===")

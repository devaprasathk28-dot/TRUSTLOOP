import os
import sys
import time
from pathlib import Path
import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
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

print(f"Connecting to Mosquitto at {host}:{port} with user='{user}'...")

messages = []
connected = False
connect_rc = None

def on_connect(client, userdata, flags, reason_code, properties=None):
    global connected, connect_rc
    connect_rc = reason_code
    if not reason_code.is_failure:
        connected = True
        print(f"Connected successfully! (reason_code={reason_code})")
        client.subscribe("trustloop/#")
        print("Subscribed to trustloop/#")
    else:
        print(f"Connection failed: {reason_code}")

def on_message(client, userdata, message):
    payload = message.payload.decode("utf-8", errors="replace")
    print(f"[{time.strftime('%X')}] Received on {message.topic}: {payload}")
    messages.append((message.topic, payload))

client = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id="trustloop-readiness-probe"
)
if user and password:
    client.username_pw_set(user, password)

client.on_connect = on_connect
client.on_message = on_message

try:
    client.connect(host, port, keepalive=10)
    client.loop_start()
    print("Listening for 10 seconds to monitor live incoming hardware telemetry...")
    time.sleep(10)
    client.loop_stop()
except Exception as exc:
    print(f"MQTT connection error: {exc}")

print(f"\n--- Observation Summary ---")
print(f"Broker connection: {'SUCCESS' if connected else 'FAILED'}")
print(f"Messages captured during 10s observation: {len(messages)}")
if messages:
    for topic, p in messages:
        print(f"  Topic: {topic} | Length: {len(p)} bytes")
else:
    print("  Zero messages received from ESP32 on trustloop/# during the observation period.")

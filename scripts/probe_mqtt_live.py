import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
venv_site = ROOT / ".venv" / "Lib" / "site-packages"
if venv_site.exists() and str(venv_site) not in sys.path:
    sys.path.insert(0, str(venv_site))

import time
import json
import paho.mqtt.client as mqtt

received_messages = []

def on_connect(client, userdata, flags, rc, properties=None):
    print(f"Connected to MQTT broker with result code {rc}")
    client.subscribe("trustloop/#")
    print("Subscribed to trustloop/#. Listening for live messages...")

def on_message(client, userdata, msg):
    payload_str = msg.payload.decode('utf-8', errors='replace')
    received_messages.append({
        "topic": msg.topic,
        "payload": payload_str,
        "received_at": time.time(),
    })
    print(f"\n[LIVE PACKET RECEIVED] Topic: {msg.topic}")
    print(f"Payload: {payload_str}")

def probe_live_hardware(listen_duration_s=8):
    # Read credentials from .env if present
    env_user = "trustloop"
    env_pw = ""
    env_file = ROOT / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("TRUSTLOOP_MQTT_USER="):
                    env_user = line.split("=", 1)[1].strip()
                elif line.startswith("TRUSTLOOP_MQTT_PASSWORD="):
                    env_pw = line.split("=", 1)[1].strip()

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="trustloop_step3_2_probe")
    if env_user and env_pw:
        client.username_pw_set(env_user, env_pw)
    elif env_user:
        client.username_pw_set(env_user)
    client.on_connect = on_connect
    client.on_message = on_message
    
    try:
        client.connect("127.0.0.1", 1883, 60)
    except Exception as e:
        print(f"MQTT Broker connection failed: {e}")
        return False, []

    client.loop_start()
    start_t = time.time()
    while time.time() - start_t < listen_duration_s:
        time.sleep(0.5)
    client.loop_stop()
    client.disconnect()
    
    print(f"\nProbe complete after {listen_duration_s}s. Total messages captured: {len(received_messages)}")
    return True, received_messages

if __name__ == "__main__":
    probe_live_hardware(8)

import json
import os
import time
from pathlib import Path
import paho.mqtt.client as mqtt

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
if ENV_PATH.exists():
    with open(ENV_PATH, "r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode('utf-8'))
        s1 = data.get('sensor_1_c')
        s2 = data.get('sensor_2_c')
        s3 = data.get('sensor_3_c')
        v1 = data.get('sensor_1_valid')
        v2 = data.get('sensor_2_valid')
        v3 = data.get('sensor_3_valid')
        cnt = data.get('sensor_count')
        seq = data.get('seq')
        up = data.get('uptime_ms')
        print(f"SEQ: {seq:5d} | UP: {up:7d}ms | S1: {s1} ({v1}) | S2: {s2} ({v2}) | S3: {s3} ({v3}) | CNT: {cnt}")
    except Exception as e:
        print("Parse error:", e)

client = mqtt.Client(client_id="diag_reader", protocol=mqtt.MQTTv311)
mqtt_user = os.getenv("TRUSTLOOP_MQTT_USER", "trustloop")
mqtt_password = os.getenv("TRUSTLOOP_MQTT_PASSWORD", "")
if mqtt_user and mqtt_password:
    client.username_pw_set(mqtt_user, mqtt_password)
elif mqtt_user:
    client.username_pw_set(mqtt_user)
client.on_message = on_message
client.connect(os.getenv("TRUSTLOOP_MQTT_HOST", "127.0.0.1"), int(os.getenv("TRUSTLOOP_MQTT_PORT", "1883")), 60)
client.subscribe("trustloop/node-01/raw")
client.loop_start()
time.sleep(5)
client.loop_stop()


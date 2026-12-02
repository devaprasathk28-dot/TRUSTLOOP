import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.gateway import ingest_raw

payloads = [
    {"schema_version":1,"node_id":"node-01","seq":81,"uptime_ms":184891,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":82,"uptime_ms":186893,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":83,"uptime_ms":188895,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":84,"uptime_ms":190898,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":85,"uptime_ms":192901,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":86,"uptime_ms":194903,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":87,"uptime_ms":196905,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":88,"uptime_ms":198908,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":89,"uptime_ms":200911,"sensor_count":1,"sensor_1_c":32.31,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":90,"uptime_ms":202914,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":91,"uptime_ms":204916,"sensor_count":1,"sensor_1_c":32.31,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":92,"uptime_ms":206918,"sensor_count":1,"sensor_1_c":32.31,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":93,"uptime_ms":208920,"sensor_count":1,"sensor_1_c":32.31,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":94,"uptime_ms":210923,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":95,"uptime_ms":212926,"sensor_count":1,"sensor_1_c":32.38,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":96,"uptime_ms":214928,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":97,"uptime_ms":216930,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":98,"uptime_ms":218933,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":99,"uptime_ms":220936,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":100,"uptime_ms":222938,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":101,"uptime_ms":224941,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":102,"uptime_ms":226943,"sensor_count":1,"sensor_1_c":32.50,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
    {"schema_version":1,"node_id":"node-01","seq":103,"uptime_ms":228945,"sensor_count":1,"sensor_1_c":32.44,"sensor_1_valid":True,"sensor_2_c":None,"sensor_2_valid":False,"sensor_3_c":None,"sensor_3_valid":False},
]

for p in payloads:
    raw = json.dumps(p)
    msg_id, assess = ingest_raw(raw, topic="trustloop/node-01/raw")
    print(f"Ingested seq {p['seq']}: ID={msg_id}, decision={assess.decision.value}, sensor1={p['sensor_1_c']}")
print("Done ingesting stream.")

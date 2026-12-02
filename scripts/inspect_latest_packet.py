import sqlite3
import json
from pathlib import Path

def print_latest_physical():
    conn = sqlite3.connect("data/trustloop.db")
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("""
        SELECT id, received_at, topic, node_id, sequence_number, uptime_ms,
               sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid, sensor_3_c, sensor_3_valid,
               validation_status, validation_reason, raw_payload
        FROM sensor_messages
        WHERE node_id = 'node-01'
        ORDER BY id DESC LIMIT 1
    """)
    row = c.fetchone()
    if row:
        d = dict(row)
        print("=== LATEST PHYSICAL PACKET IN SQLITE ===")
        print(json.dumps(d, indent=2))
    conn.close()

if __name__ == '__main__':
    print_latest_physical()


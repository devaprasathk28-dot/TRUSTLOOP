import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tempfile, sqlite3
from unittest.mock import patch
from datetime import datetime, timezone, timedelta
from app.gateway import initialise_database
from app.api import get_devices, get_overview, SQL_PHYSICAL_WHERE
from app.simulate import SensorSimulator, SimulatorScenario

with tempfile.TemporaryDirectory() as tmp_dir:
    test_db = Path(tmp_dir) / 'test.db'
    with patch('app.api.DB_PATH', test_db), patch('app.gateway.DB_PATH', test_db):
        initialise_database()
        old_time = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        conn = sqlite3.connect(test_db)
        conn.execute("""
            INSERT INTO sensor_messages (
                received_at, topic, node_id, sequence_number, uptime_ms,
                sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                validation_status, validation_reason, raw_payload
            ) VALUES (?, 'trustloop/node-01/raw', 'node-01', 1, 1000, 24.0, 1, 24.1, 1, 'VALID', 'ok', '{"node_id":"node-01"}')
        """, (old_time,))
        conn.commit()
        conn.close()

        sim = SensorSimulator(node_id='node-01')
        sim.step(SimulatorScenario.NORMAL)

        conn = sqlite3.connect(test_db)
        conn.row_factory = sqlite3.Row
        rows = conn.execute('SELECT id, node_id, received_at, raw_payload FROM sensor_messages').fetchall()
        for r in rows:
            print('Row:', dict(r))
        phys_rows = conn.execute(f'SELECT id, node_id, received_at, raw_payload FROM sensor_messages WHERE {SQL_PHYSICAL_WHERE}').fetchall()
        for r in phys_rows:
            print('Phys row:', dict(r))
        conn.close()

        overview = get_overview()
        print('overview.online_devices:', overview.online_devices)

import sqlite3
from pathlib import Path

def reconcile_counts():
    for db_path in [Path('data/trustloop.db'), Path('data/trustloop.db.bak_before_cleanup')]:
        if not db_path.exists():
            continue
        conn = sqlite3.connect(str(db_path))
        c = conn.cursor()
        print(f"\n=== Database: {db_path.name} ===")
        queries = [
            ("Total rows in sensor_messages", "SELECT count(*) FROM sensor_messages"),
            ("Max id in sensor_messages", "SELECT max(id) FROM sensor_messages"),
            ("Valid validation_status", "SELECT count(*) FROM sensor_messages WHERE validation_status = 'VALID'"),
            ("VALID on node-01", "SELECT count(*) FROM sensor_messages WHERE node_id = 'node-01' AND validation_status = 'VALID'"),
            ("VALID where not sim/eval", "SELECT count(*) FROM sensor_messages WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%' AND validation_status = 'VALID'"),
            ("Where topic like 'trustloop/%'", "SELECT count(*) FROM sensor_messages WHERE topic LIKE 'trustloop/%'"),
            ("Where topic = 'trustloop/node-01/raw'", "SELECT count(*) FROM sensor_messages WHERE topic = 'trustloop/node-01/raw'"),
            ("Non-null node_id count", "SELECT count(*) FROM sensor_messages WHERE node_id IS NOT NULL"),
            ("Unique sequence numbers on node-01", "SELECT count(DISTINCT sequence_number) FROM sensor_messages WHERE node_id = 'node-01'"),
        ]
        for desc, q in queries:
            try:
                c.execute(q)
                print(f"  {desc:35s}: {c.fetchone()[0]}")
            except Exception as e:
                print(f"  {desc:35s}: Error ({e})")
        conn.close()

if __name__ == '__main__':
    reconcile_counts()

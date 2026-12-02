import sqlite3
from pathlib import Path

DB_PATH = Path("data/trustloop.db")

def clean_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # 1. Count records to clean
    cursor.execute("SELECT COUNT(*) FROM sensor_messages WHERE received_at < '2000' OR node_id = 'eval-node-01'")
    msg_count = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM reliability_assessments WHERE received_at < '2000' OR node_id = 'eval-node-01'")
    assess_count = cursor.fetchone()[0]
    
    print(f"Cleaning {msg_count} evaluation messages and {assess_count} evaluation assessments...")
    
    cursor.execute("DELETE FROM sensor_messages WHERE received_at < '2000' OR node_id = 'eval-node-01'")
    cursor.execute("DELETE FROM reliability_assessments WHERE received_at < '2000' OR node_id = 'eval-node-01'")
    
    conn.commit()
    
    cursor.execute("SELECT COUNT(*) FROM sensor_messages")
    total_msgs = cursor.fetchone()[0]
    
    cursor.execute("SELECT node_id, MAX(received_at) FROM sensor_messages GROUP BY node_id")
    nodes = cursor.fetchall()
    
    print(f"Remaining valid records: {total_msgs}")
    print("Latest per node:")
    for n, t in nodes:
        print(f"  {n}: {t}")
        
    conn.close()

if __name__ == "__main__":
    clean_database()

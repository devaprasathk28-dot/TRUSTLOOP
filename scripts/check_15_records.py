import sqlite3

def check_15():
    conn = sqlite3.connect('data/trustloop.db')
    c = conn.cursor()
    c.execute("""
        SELECT id, received_at, node_id, sequence_number, uptime_ms, validation_status, validation_reason
        FROM sensor_messages
        WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%'
        ORDER BY id DESC LIMIT 30
    """)
    rows = c.fetchall()
    print(f"Total matching recent rows shown: {len(rows)}")
    for r in rows:
        print(r)

    # Check total count
    c.execute("SELECT count(*) FROM sensor_messages WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%'")
    tot = c.fetchone()[0]
    print(f"Current total matching SQL_PHYSICAL_WHERE: {tot}")
    
    # Check node breakdown
    c.execute("SELECT node_id, count(*) FROM sensor_messages WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%' GROUP BY node_id")
    print(f"Node grouping: {c.fetchall()}")
    
    conn.close()

if __name__ == '__main__':
    check_15()


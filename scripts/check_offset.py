import sqlite3

def check_offset():
    conn = sqlite3.connect('data/trustloop.db')
    c = conn.cursor()
    c.execute("""
        SELECT id, received_at, node_id, sequence_number, uptime_ms, validation_status
        FROM sensor_messages
        WHERE node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%' AND node_id NOT LIKE '%eval%'
        ORDER BY id ASC LIMIT 25 OFFSET 23190
    """)
    rows = c.fetchall()
    print("=== ROWS AT OFFSET 23190 to 23209 ===")
    for idx, r in enumerate(rows, start=23191):
        print(f"[{idx}] id={r[0]}, received_at={r[1]}, node={r[2]}, seq={r[3]}, status={r[5]}")
    conn.close()

if __name__ == '__main__':
    check_offset()


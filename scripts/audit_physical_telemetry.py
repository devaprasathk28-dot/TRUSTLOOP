import sqlite3
import json
from datetime import datetime

conn = sqlite3.connect('data/trustloop.db')
cur = conn.cursor()

# Query all physical records from node-01
cur.execute("""
    SELECT id, sequence_number, uptime_ms, received_at,
           sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid, sensor_3_c, sensor_3_valid,
           raw_payload
    FROM sensor_messages
    WHERE node_id = 'node-01' AND id >= 44085
    ORDER BY id ASC
""")
rows = cur.fetchall()

print(f"Total physical rows found: {len(rows)}")

# Group into sessions based on sequence resets or uptime resets
sessions = []
current_session = []

for r in rows:
    msg_id, seq, up_ms, recv_at, s1, v1, s2, v2, s3, v3, raw = r
    if not current_session:
        current_session.append(r)
    else:
        prev_r = current_session[-1]
        prev_seq = prev_r[1]
        prev_up = prev_r[2]
        
        # Check if reboot occurred (seq drops or uptime drops significantly)
        is_reboot = (seq < prev_seq) or (up_ms < prev_up)
        # Check if large gap occurred (e.g. gateway stopped and restarted hours later)
        time_gap_s = (datetime.fromisoformat(recv_at) - datetime.fromisoformat(prev_r[3])).total_seconds()
        
        if is_reboot or time_gap_s > 60.0:
            sessions.append(current_session)
            current_session = [r]
        else:
            current_session.append(r)

if current_session:
    sessions.append(current_session)

print(f"\nIdentified {len(sessions)} distinct physical streaming sessions:")

for idx, sess in enumerate(sessions, 1):
    first = sess[0]
    last = sess[-1]
    pkt_count = len(sess)
    seq_start = first[1]
    seq_end = last[1]
    up_start = first[2]
    up_end = last[2]
    dur_s = (up_end - up_start) / 1000.0
    
    # Check sequence continuity
    seqs = [r[1] for r in sess]
    missing_seqs = 0
    dup_seqs = 0
    intervals = []
    
    for i in range(1, len(sess)):
        prev_seq = sess[i-1][1]
        curr_seq = sess[i][1]
        diff = curr_seq - prev_seq
        if diff > 1:
            missing_seqs += (diff - 1)
        elif diff == 0:
            dup_seqs += 1
            
        dt = (sess[i][2] - sess[i-1][2]) / 1000.0
        intervals.append(dt)
        
    max_interval = max(intervals) if intervals else 0.0
    mean_interval = sum(intervals) / len(intervals) if intervals else 0.0
    
    # Sensor validity rates
    s1_valid = sum(1 for r in sess if r[5] == 1) / pkt_count
    s2_valid = sum(1 for r in sess if r[7] == 1) / pkt_count
    s3_valid = sum(1 for r in sess if r[9] == 1) / pkt_count
    
    print(f"\n--- Session {idx} ---")
    print(f"Packets Captured: {pkt_count}")
    print(f"Start ID: {first[0]} | End ID: {last[0]}")
    print(f"Sequence Range: {seq_start} -> {seq_end}")
    print(f"Uptime Range: {up_start:,} ms -> {up_end:,} ms ({dur_s:.2f} s / {dur_s/60.0:.2f} min)")
    print(f"Missing Sequences in session: {missing_seqs}")
    print(f"Duplicate Sequences: {dup_seqs}")
    print(f"Mean Interval: {mean_interval:.3f} s | Max Interval: {max_interval:.3f} s")
    print(f"Sensor Validity: S1={s1_valid*100:.1f}%, S2={s2_valid*100:.1f}%, S3={s3_valid*100:.1f}%")


"""TRUSTLOOP Historical Physical Telemetry Audit (Phase 4.1.1).

Audits all records in SQLite table sensor_messages where node_id = 'node-01'
prior to 2026-11-01 to determine data provenance, schema consistency,
sensor channel counts (2-sensor vs 3-sensor), continuous run lengths,
and true non-overlapping 30-step sequence window availability.
"""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np

DB_PATH = Path("data/trustloop.db")

def audit_historical():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Query all historical records for node-01 prior to 2026-11-01
    cursor.execute("""
        SELECT id, sequence_number, received_at, uptime_ms, 
               sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid, sensor_3_c, sensor_3_valid,
               validation_status, validation_reason
        FROM sensor_messages 
        WHERE node_id = 'node-01' AND date(received_at) < '2026-11-01'
        ORDER BY id ASC
    """)
    cols = ['id', 'seq', 'received_at', 'uptime_ms', 's1_c', 's1_v', 's2_c', 's2_v', 's3_c', 's3_v', 'val_status', 'val_reason']
    rows = cursor.fetchall()
    print(f"Total historical node-01 records: {len(rows)}")

    df = pd.DataFrame(rows, columns=cols)
    df['dt_s'] = pd.to_datetime(df['received_at']).diff().dt.total_seconds()
    df['d_seq'] = df['seq'].diff()
    df['d_uptime_s'] = df['uptime_ms'].diff() / 1000.0

    # Date distribution
    df['date'] = pd.to_datetime(df['received_at']).dt.date
    date_counts = df['date'].value_counts().sort_index()
    print("\n--- Date Breakdown ---")
    for d, c in date_counts.items():
        print(f"  {d}: {c} records")

    # Sensor channel schema audit
    print("\n--- Sensor Presence & Validity ---")
    print(f"  sensor_1_c non-null: {df['s1_c'].notna().sum()} ({df['s1_c'].notna().mean()*100:.1f}%), valid=1: {(df['s1_v'] == 1).sum()}")
    print(f"  sensor_2_c non-null: {df['s2_c'].notna().sum()} ({df['s2_c'].notna().mean()*100:.1f}%), valid=1: {(df['s2_v'] == 1).sum()}")
    print(f"  sensor_3_c non-null: {df['s3_c'].notna().sum()} ({df['s3_c'].notna().mean()*100:.1f}%), valid=1: {(df['s3_v'] == 1).sum()}")

    # Check when sensor_3 was added!
    s3_present = df[df['s3_c'].notna()]
    if len(s3_present) > 0:
        first_s3_date = s3_present['received_at'].min()
        last_s3_date = s3_present['received_at'].max()
        print(f"\n  Sensor 3 first appeared at: {first_s3_date} (id={s3_present['id'].min()})")
        print(f"  Sensor 3 last appeared at:  {last_s3_date} (id={s3_present['id'].max()})")
        print(f"  Total records WITH Sensor 3: {len(s3_present)}")
        print(f"  Total records WITHOUT Sensor 3 (2-sensor mode): {len(df) - len(s3_present)}")

    # Detect continuous streaming runs (continuous if dt <= 6s, d_seq >= 1, d_uptime >= 0)
    session_breaks = (df['dt_s'] > 6.0) | (df['d_seq'] <= 0) | (df['d_uptime_s'] < 0) | (df['dt_s'].isna())
    df['session_id'] = session_breaks.cumsum()

    sessions = df.groupby('session_id').agg(
        count=('id', 'count'),
        min_time=('received_at', 'min'),
        max_time=('received_at', 'max'),
        min_seq=('seq', 'min'),
        max_seq=('seq', 'max'),
        has_s3=('s3_c', lambda x: x.notna().sum() > 0),
        s3_valid_pct=('s3_v', lambda x: (x == 1).mean()),
        s1_mean=('s1_c', 'mean'),
        s2_mean=('s2_c', 'mean')
    ).reset_index()

    print(f"\n--- Continuous Streaming Sessions Audit ---")
    print(f"Total sessions identified: {len(sessions)}")
    
    # Analyze window capacity for W=30 steps
    # A session of length L provides L // 30 non-overlapping windows, or max(0, L - 30 + 1) sliding windows
    sessions['non_overlap_30'] = sessions['count'] // 30
    sessions['sliding_30'] = sessions['count'].apply(lambda l: max(0, l - 30 + 1))

    total_non_overlap = sessions['non_overlap_30'].sum()
    total_sliding = sessions['sliding_30'].sum()
    print(f"Total Non-Overlapping W=30 Windows across ALL historical sessions: {total_non_overlap}")
    print(f"Total Sliding W=30 Windows: {total_sliding}")

    # Breakdown by 3-sensor vs 2-sensor sessions
    s3_sessions = sessions[sessions['has_s3']]
    s2_sessions = sessions[~sessions['has_s3']]

    print(f"\n3-Sensor Sessions: {len(s3_sessions)} sessions, {s3_sessions['count'].sum()} pkts, {s3_sessions['non_overlap_30'].sum()} non-overlap W=30 windows")
    print(f"2-Sensor Sessions: {len(s2_sessions)} sessions, {s2_sessions['count'].sum()} pkts, {s2_sessions['non_overlap_30'].sum()} non-overlap W=30 windows")

    print("\n--- Top 10 Longest Historical Continuous Runs ---")
    top10 = sessions.sort_values(by='count', ascending=False).head(10)
    for _, r in top10.iterrows():
        s_type = "3-sensor" if r['has_s3'] else "2-sensor"
        print(f"  Session {int(r['session_id'])} ({s_type}): {r['count']} pkts ({r['non_overlap_30']} non-overlap W=30) | {r['min_time']} to {r['max_time']} | Seqs {r['min_seq']}..{r['max_seq']} | Temps: S1~{r['s1_mean']:.1f}C, S2~{r['s2_mean']:.1f}C")

    # Check for duplicate records (identical sequence and uptime)
    dups = df.duplicated(subset=['seq', 'uptime_ms'], keep=False)
    print(f"\n--- Duplicate Telemetry Check ---")
    print(f"Duplicate (seq, uptime_ms) records: {dups.sum()}")

    # Check for 85.0C records in historical data
    por_s1 = (df['s1_c'] == 85.0).sum()
    por_s2 = (df['s2_c'] == 85.0).sum()
    por_s3 = (df['s3_c'] == 85.0).sum()
    print(f"\n--- 85.0C Occurrence in Historical Data ---")
    print(f"  s1_c == 85.0C: {por_s1} records")
    print(f"  s2_c == 85.0C: {por_s2} records")
    print(f"  s3_c == 85.0C: {por_s3} records")

    # Check for -127.0C records in historical data
    disc_s1 = (df['s1_c'] == -127.0).sum()
    disc_s2 = (df['s2_c'] == -127.0).sum()
    disc_s3 = (df['s3_c'] == -127.0).sum()
    print(f"\n--- -127.0C Disconnects in Historical Data ---")
    print(f"  s1_c == -127.0C: {disc_s1} records")
    print(f"  s2_c == -127.0C: {disc_s2} records")
    print(f"  s3_c == -127.0C: {disc_s3} records")

if __name__ == "__main__":
    audit_historical()


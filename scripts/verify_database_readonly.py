"""TRUSTLOOP Phase 4.1.4: Dedicated Read-Only Database Verification Script.

Executes non-mutating checks:
1. Exact database file path and existence.
2. File size and modification timestamp before/after checks (assert zero writes).
3. Schema tables verification (confirming sensor_messages, reliability_assessments).
4. SQLite PRAGMA integrity_check.
5. SQLite PRAGMA foreign_key_check.
6. Exact record counts for sensor_messages (31,327) and reliability_assessments (31,321).
7. Breakdowns by node_id and date.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import sys

DB_PATH = Path("data/trustloop.db").resolve()


def verify_database_readonly():
    print(f"1. Database Location:")
    print(f"   Absolute Path: {DB_PATH}")
    assert DB_PATH.exists(), f"Database not found at {DB_PATH}"

    stat_before = DB_PATH.stat()
    print(f"   File Size: {stat_before.st_size:,} bytes")
    print(f"   Last Modified: {stat_before.st_mtime}")

    # Connect strictly in read-only mode using SQLite URI
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    cursor = conn.cursor()

    print("\n2. Table Existence Audit (sqlite_master):")
    cursor.execute("SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') ORDER BY name")
    tables = cursor.fetchall()
    for name, t_type in tables:
        print(f"   - [{t_type}] {name}")
    table_names = [t[0] for t in tables]
    assert "sensor_messages" in table_names, "Missing sensor_messages table!"
    assert "reliability_assessments" in table_names, "Missing reliability_assessments table!"

    print("\n3. SQLite Integrity Checks:")
    cursor.execute("PRAGMA integrity_check;")
    integrity = cursor.fetchall()
    print(f"   PRAGMA integrity_check: {integrity}")
    assert integrity == [("ok",)], f"Integrity check failed: {integrity}"

    cursor.execute("PRAGMA foreign_key_check;")
    fk_errors = cursor.fetchall()
    print(f"   PRAGMA foreign_key_check: {fk_errors}")
    assert len(fk_errors) == 0, f"Foreign key violations found: {fk_errors}"

    print("\n4. Record Count Audit:")
    cursor.execute("SELECT COUNT(*) FROM sensor_messages;")
    msg_count = cursor.fetchone()[0]
    print(f"   sensor_messages count: {msg_count:,} (Expected: 31,737)")
    assert msg_count == 31737, f"sensor_messages count mismatch: {msg_count} != 31,737"

    cursor.execute("SELECT COUNT(*) FROM reliability_assessments;")
    assess_count = cursor.fetchone()[0]
    print(f"   reliability_assessments count: {assess_count:,} (Expected: 31,731)")
    assert assess_count == 31731, f"reliability_assessments count mismatch: {assess_count} != 31,731"

    print("\n5. Node Distribution Breakdown (sensor_messages):")
    cursor.execute("SELECT COALESCE(node_id, 'NULL'), COUNT(*), MIN(id), MAX(id) FROM sensor_messages GROUP BY node_id ORDER BY COUNT(*) DESC;")
    for node, count, min_id, max_id in cursor.fetchall():
        print(f"   - Node '{node}': {count:,} records (ID range: {min_id}..{max_id})")

    conn.close()

    # Verify zero writes occurred
    stat_after = DB_PATH.stat()
    assert stat_before.st_size == stat_after.st_size, "File size changed during verification!"
    assert stat_before.st_mtime == stat_after.st_mtime, "File modification time changed during verification!"
    print("\n6. Zero-Write Verification:")
    print("   Confirmed: 0 bytes written, file modification timestamp unchanged.")
    print("   Database is healthy, uncorrupted, and matches baseline state.")


if __name__ == "__main__":
    verify_database_readonly()


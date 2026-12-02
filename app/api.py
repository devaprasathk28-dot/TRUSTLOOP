"""TRUSTLOOP Control Center Backend API.

FastAPI service providing structured, read-only operational telemetry,
device tracking, explainable reliability assessments, and system status
from the SQLite database.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.model import ModelManager

# Ensure repository root is on sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "trustloop.db"

# Freshness window (seconds): A node is considered online only if seen within this window
ONLINE_THRESHOLD_SECONDS = int(os.getenv("TRUSTLOOP_ONLINE_THRESHOLD_S", "60"))

# Robust SQL clauses for discriminating between physical hardware and simulated records
SQL_PHYSICAL_WHERE = """
    (
        (node_id NOT LIKE '%sim%' AND node_id NOT LIKE '%demo%')
        AND (
            json_valid(raw_payload) = 0
            OR json_extract(raw_payload, '$.is_simulated') IS NOT 1
        )
        AND raw_payload NOT LIKE '%"is_simulated": true%'
        AND raw_payload NOT LIKE '%"is_simulated":true%'
    )
"""

SQL_SIMULATED_WHERE = """
    (
        node_id LIKE '%sim%'
        OR node_id LIKE '%demo%'
        OR (json_valid(raw_payload) = 1 AND json_extract(raw_payload, '$.is_simulated') = 1)
        OR raw_payload LIKE '%"is_simulated": true%'
        OR raw_payload LIKE '%"is_simulated":true%'
    )
"""


def is_simulated_payload(raw_payload: Optional[str], node_id: Optional[str] = None) -> bool:
    """Robust helper to check whether a payload/node represents simulated telemetry."""
    if node_id and ("sim" in node_id.lower() or "demo" in node_id.lower()):
        return True
    if not raw_payload:
        return False
    try:
        data = json.loads(raw_payload)
        if isinstance(data, dict) and data.get("is_simulated"):
            return True
    except Exception:
        pass
    low = raw_payload.lower()
    return '"is_simulated": true' in low or '"is_simulated":true' in low or '"is_simulated": 1' in low


app = FastAPI(
    title="TRUSTLOOP Control Center API",
    description="Operational telemetry and sensor reliability diagnostics API",
    version="1.0.0",
)

# Narrow CORS for local frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_db_connection() -> sqlite3.Connection:
    """Open read-only SQLite connection with row factory."""
    if not DB_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail="Database file not found. Ensure gateway has initialized the database.",
        )
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# -------------------------------------------------------------
# Pydantic Response Models
# -------------------------------------------------------------
class HealthStatus(BaseModel):
    status: str
    database_connected: bool
    total_messages: int
    total_assessments: int
    timestamp: str


class OverviewSummary(BaseModel):
    gateway_status: str
    total_devices: int
    online_devices: int
    offline_devices: int
    total_telemetry_records: int
    assessments_breakdown: Dict[str, int]
    avg_reliability_score: float
    last_received_at: Optional[str]
    freshness_seconds: Optional[float]
    is_live_data: bool
    ingestion_errors_count: int = 0
    sensor_faults_count: int = 0
    latest_incident: Optional[Dict[str, Any]] = None
    simulated_records_count: int = 0
    physical_records_count: int = 0
    model_status: Optional[str] = "LOADED"
    model_version: Optional[str] = None
    model_f1_score: Optional[float] = None


class DeviceSummary(BaseModel):
    node_id: str
    is_online: bool
    last_seen_at: Optional[str]
    seconds_since_seen: Optional[float]
    latest_seq: Optional[int]
    latest_uptime_ms: Optional[int]
    sensor_1_c: Optional[float]
    sensor_1_valid: Optional[bool]
    sensor_2_c: Optional[float]
    sensor_2_valid: Optional[bool]
    sensor_3_c: Optional[float] = None
    sensor_3_valid: Optional[bool] = None
    temp_diff_c: Optional[float]
    latest_decision: Optional[str]
    latest_reliability_score: Optional[float]
    total_messages: int
    is_simulated: bool = False



class TelemetryPoint(BaseModel):
    id: int
    received_at: str
    node_id: Optional[str]
    sequence_number: Optional[int]
    uptime_ms: Optional[int]
    sensor_1_c: Optional[float]
    sensor_1_valid: Optional[bool]
    sensor_2_c: Optional[float]
    sensor_2_valid: Optional[bool]
    sensor_3_c: Optional[float] = None
    sensor_3_valid: Optional[bool] = None
    temp_diff_c: Optional[float]
    is_valid_reading: bool
    validation_status: Optional[str] = "VALID"
    validation_reason: Optional[str] = None
    is_simulated: bool = False
    is_packet_gap_prior: bool = False


class DiagnosticCheckDetail(BaseModel):
    name: str
    passed: bool
    penalty: float
    reason: str
    metrics: Dict[str, Any] = Field(default_factory=dict)


class AssessmentItem(BaseModel):
    id: int
    message_id: Optional[int]
    received_at: str
    node_id: Optional[str]
    decision: str
    reliability_score: float
    score_type: str = "rule_based_heuristic"
    primary_reason: str
    reasons: List[str]
    diagnostics: Dict[str, Any]
    sensor_1_c: Optional[float] = None
    sensor_2_c: Optional[float] = None
    sensor_3_c: Optional[float] = None
    seq: Optional[int] = None
    validation_status: Optional[str] = None
    validation_reason: Optional[str] = None
    is_ingestion_fault: bool = False
    is_simulated: bool = False
    # Hybrid AI/ML Fields (Optional, backward-compatible)
    hybrid_decision: Optional[str] = None
    rule_decision: Optional[str] = None
    ml_predicted_class: Optional[str] = None
    ml_confidence: Optional[float] = None
    ml_is_calibrated: Optional[bool] = None
    ml_model_version: Optional[str] = None
    ml_latency_ms: Optional[float] = None
    arbiter_reason: Optional[str] = None


class EventHistoryItem(BaseModel):
    id: int
    received_at: str
    topic: str
    node_id: Optional[str]
    sequence_number: Optional[int]
    uptime_ms: Optional[int]
    sensor_1_c: Optional[float]
    sensor_2_c: Optional[float]
    validation_status: str
    validation_reason: str
    decision: Optional[str]
    reliability_score: Optional[float]
    primary_reason: Optional[str]
    raw_payload: str
    is_simulated: bool = False


class SystemStatus(BaseModel):
    api_version: str
    python_version: str
    database_path: str
    database_size_bytes: int
    mqtt_host: str
    mqtt_port: int
    mqtt_topic: str
    online_threshold_seconds: int
    broker_reachable: bool = False
    broker_latency_ms: Optional[float] = None
    broker_probed_at: Optional[str] = None
    gateway_status: str = "idle"
    last_message_received_at: Optional[str] = None
    total_messages_count: int = 0
    total_assessments_count: int = 0


class SimulatorStartRequest(BaseModel):
    scenario: str = "normal"
    interval_s: float = 2.0
    count: Optional[int] = None
    node_id: Optional[str] = None


class SimulatorStepRequest(BaseModel):
    scenario: Optional[str] = None
    node_id: Optional[str] = None


class SimulatorStatus(BaseModel):
    running: bool
    scenario: str
    node_id: str
    interval_s: float
    step_count: int
    seq: int
    uptime_ms: int
    last_message_id: Optional[int] = None
    last_payload: Optional[Dict[str, Any]] = None
    last_assessment: Optional[Dict[str, Any]] = None


# -------------------------------------------------------------
# Endpoints
# -------------------------------------------------------------
@app.get("/api/health", response_model=HealthStatus)
def get_health():
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        conn = get_db_connection()
        try:
            msg_count = conn.execute("SELECT COUNT(*) FROM sensor_messages").fetchone()[0]
            assess_count = conn.execute("SELECT COUNT(*) FROM reliability_assessments").fetchone()[0]
            return HealthStatus(
                status="healthy",
                database_connected=True,
                total_messages=msg_count,
                total_assessments=assess_count,
                timestamp=now_iso,
            )
        finally:
            conn.close()
    except Exception as exc:
        return HealthStatus(
            status="degraded",
            database_connected=False,
            total_messages=0,
            total_assessments=0,
            timestamp=now_iso,
        )


@app.get("/api/overview", response_model=OverviewSummary)
def get_overview():
    conn = get_db_connection()
    now_utc = datetime.now(timezone.utc)
    try:
        # Total counts
        msg_count = conn.execute("SELECT COUNT(*) FROM sensor_messages").fetchone()[0]

        # Latest received timestamp
        latest_row = conn.execute(
            "SELECT received_at FROM sensor_messages ORDER BY id DESC LIMIT 1"
        ).fetchone()

        last_received_at = latest_row["received_at"] if latest_row else None
        freshness_seconds = None
        if last_received_at:
            try:
                last_dt = datetime.fromisoformat(last_received_at)
                freshness_seconds = max(0.0, (now_utc - last_dt).total_seconds())
            except ValueError:
                pass

        # Physical hardware freshness (excludes simulated telemetry)
        physical_row = conn.execute(f"""
            SELECT received_at FROM sensor_messages
            WHERE {SQL_PHYSICAL_WHERE}
            ORDER BY id DESC LIMIT 1
        """).fetchone()

        physical_freshness_seconds = None
        if physical_row and physical_row["received_at"]:
            try:
                p_dt = datetime.fromisoformat(physical_row["received_at"])
                physical_freshness_seconds = max(0.0, (now_utc - p_dt).total_seconds())
            except ValueError:
                pass

        # Devices count & physical vs simulated freshness
        device_rows = conn.execute("""
            SELECT node_id, MAX(received_at) as last_seen
            FROM sensor_messages
            WHERE node_id IS NOT NULL AND node_id != ''
            GROUP BY node_id
        """).fetchall()

        total_devices = len(device_rows)
        online_devices = 0
        for dev in device_rows:
            nid = dev["node_id"]
            last_phys = conn.execute(f"""
                SELECT received_at FROM sensor_messages
                WHERE node_id = ? AND {SQL_PHYSICAL_WHERE}
                ORDER BY id DESC LIMIT 1
            """, (nid,)).fetchone()
            phys_seen = last_phys["received_at"] if last_phys else None
            is_sim_dev = bool("sim" in nid.lower() or "demo" in nid.lower() or phys_seen is None)
            if not is_sim_dev and phys_seen:
                try:
                    dt = datetime.fromisoformat(phys_seen)
                    if (now_utc - dt).total_seconds() <= ONLINE_THRESHOLD_SECONDS:
                        online_devices += 1
                except ValueError:
                    pass

        offline_devices = total_devices - online_devices

        # Record counts split
        sim_records = conn.execute(f"""
            SELECT COUNT(*) FROM sensor_messages WHERE {SQL_SIMULATED_WHERE}
        """).fetchone()[0]
        phys_records = max(0, msg_count - sim_records)

        # Reliability decision breakdown
        breakdown = {"NORMAL": 0, "REAL EVENT": 0, "SENSOR FAULT": 0, "UNCERTAIN": 0}
        dec_rows = conn.execute("""
            SELECT decision, COUNT(*) as count
            FROM reliability_assessments
            GROUP BY decision
        """).fetchall()

        for r in dec_rows:
            dec = r["decision"]
            if dec in breakdown:
                breakdown[dec] = r["count"]
            else:
                breakdown[dec] = r["count"]

        # Average reliability score
        avg_score_row = conn.execute(
            "SELECT AVG(reliability_score) FROM reliability_assessments"
        ).fetchone()
        avg_score = round(avg_score_row[0], 1) if avg_score_row and avg_score_row[0] is not None else 100.0

        gateway_status = "active" if freshness_seconds is not None and freshness_seconds < 120 else "idle"

        # Separate ingestion errors from physical sensor faults
        ingestion_errs = conn.execute(
            "SELECT COUNT(*) FROM sensor_messages WHERE validation_status = 'INVALID'"
        ).fetchone()[0]

        sensor_faults = conn.execute(
            "SELECT COUNT(*) FROM reliability_assessments WHERE decision = 'SENSOR FAULT'"
        ).fetchone()[0]

        # Latest non-normal incident
        latest_inc_row = conn.execute("""
            SELECT ra.id, ra.message_id, ra.received_at, ra.node_id, ra.decision,
                   ra.reliability_score, ra.primary_reason, sm.validation_status, sm.validation_reason
            FROM reliability_assessments ra
            LEFT JOIN sensor_messages sm ON ra.message_id = sm.id
            WHERE ra.decision != 'NORMAL' OR sm.validation_status != 'VALID'
            ORDER BY ra.id DESC LIMIT 1
        """).fetchone()

        latest_incident = None
        if latest_inc_row:
            inc_reason = latest_inc_row["primary_reason"]
            if (
                latest_inc_row["validation_status"] == "INVALID"
                and latest_inc_row["validation_reason"]
                and "malformed" in latest_inc_row["validation_reason"].lower()
            ):
                inc_reason = latest_inc_row["validation_reason"]

            latest_incident = {
                "id": latest_inc_row["id"],
                "message_id": latest_inc_row["message_id"],
                "received_at": latest_inc_row["received_at"],
                "node_id": latest_inc_row["node_id"] or "UNKNOWN",
                "decision": latest_inc_row["decision"],
                "score": latest_inc_row["reliability_score"],
                "reason": inc_reason,
                "is_ingestion_fault": latest_inc_row["validation_status"] == "INVALID" or not latest_inc_row["node_id"],
            }

        # is_live_data indicates whether active physical telemetry is streaming within freshness window
        is_live_data = (
            physical_freshness_seconds is not None
            and physical_freshness_seconds <= ONLINE_THRESHOLD_SECONDS
        )

        # Model health & version summary
        model_meta = ModelManager.get_instance().get_status()
        model_status = model_meta.get("status", "UNAVAILABLE")
        model_version = model_meta.get("model_version")
        test_metrics = model_meta.get("test_metrics") or {}
        model_f1 = test_metrics.get("f1_macro")

        return OverviewSummary(
            gateway_status=gateway_status,
            total_devices=total_devices,
            online_devices=online_devices,
            offline_devices=offline_devices,
            total_telemetry_records=msg_count,
            assessments_breakdown=breakdown,
            avg_reliability_score=avg_score,
            last_received_at=last_received_at,
            freshness_seconds=round(freshness_seconds, 1) if freshness_seconds is not None else None,
            is_live_data=is_live_data,
            ingestion_errors_count=ingestion_errs,
            sensor_faults_count=sensor_faults,
            latest_incident=latest_incident,
            simulated_records_count=sim_records,
            physical_records_count=phys_records,
            model_status=model_status,
            model_version=model_version,
            model_f1_score=model_f1,
        )
    finally:
        conn.close()


@app.get("/api/devices", response_model=List[DeviceSummary])
def get_devices():
    conn = get_db_connection()
    now_utc = datetime.now(timezone.utc)
    try:
        # Get list of unique nodes
        nodes = conn.execute("""
            SELECT DISTINCT node_id
            FROM sensor_messages
            WHERE node_id IS NOT NULL AND node_id != ''
            ORDER BY node_id ASC
        """).fetchall()

        devices = []
        for n in nodes:
            node_id = n["node_id"]

            # Latest message
            latest_msg = conn.execute("""
                SELECT id, received_at, sequence_number, uptime_ms,
                       sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                       sensor_3_c, sensor_3_valid, raw_payload
                FROM sensor_messages
                WHERE node_id = ?
                ORDER BY id DESC
                LIMIT 1
            """, (node_id,)).fetchone()

            # Message count
            msg_count = conn.execute(
                "SELECT COUNT(*) FROM sensor_messages WHERE node_id = ?",
                (node_id,),
            ).fetchone()[0]

            # Latest assessment
            latest_assess = conn.execute("""
                SELECT decision, reliability_score
                FROM reliability_assessments
                WHERE node_id = ?
                ORDER BY id DESC
                LIMIT 1
            """, (node_id,)).fetchone()

            raw_payload = latest_msg["raw_payload"] if latest_msg and "raw_payload" in latest_msg.keys() else ""
            # Query for latest physical (non-simulated) telemetry from this device
            last_phys = conn.execute(f"""
                SELECT received_at FROM sensor_messages
                WHERE node_id = ? AND {SQL_PHYSICAL_WHERE}
                ORDER BY id DESC LIMIT 1
            """, (node_id,)).fetchone()
            phys_seen = last_phys["received_at"] if last_phys else None

            # Node is simulated if name indicates simulation or it has never produced physical telemetry
            is_sim = bool("sim" in node_id.lower() or "demo" in node_id.lower() or phys_seen is None)

            last_seen = latest_msg["received_at"] if latest_msg else None
            sec_since = None
            is_online = False

            if is_sim:
                if last_seen:
                    try:
                        dt = datetime.fromisoformat(last_seen)
                        sec_since = max(0.0, (now_utc - dt).total_seconds())
                        is_online = sec_since <= ONLINE_THRESHOLD_SECONDS
                    except ValueError:
                        pass
            else:
                # Real physical hardware strictly requires physical telemetry to be online
                if phys_seen:
                    try:
                        dt = datetime.fromisoformat(phys_seen)
                        sec_since = max(0.0, (now_utc - dt).total_seconds())
                        is_online = sec_since <= ONLINE_THRESHOLD_SECONDS
                    except ValueError:
                        pass

            s1 = latest_msg["sensor_1_c"] if latest_msg else None
            s2 = latest_msg["sensor_2_c"] if latest_msg else None
            s3 = latest_msg["sensor_3_c"] if latest_msg and "sensor_3_c" in latest_msg.keys() else None
            s3_val = bool(latest_msg["sensor_3_valid"]) if latest_msg and "sensor_3_valid" in latest_msg.keys() and latest_msg["sensor_3_valid"] is not None else None
            diff = abs(s1 - s2) if s1 is not None and s2 is not None else None

            devices.append(
                DeviceSummary(
                    node_id=node_id,
                    is_online=is_online,
                    last_seen_at=last_seen,
                    seconds_since_seen=round(sec_since, 1) if sec_since is not None else None,
                    latest_seq=latest_msg["sequence_number"] if latest_msg else None,
                    latest_uptime_ms=latest_msg["uptime_ms"] if latest_msg else None,
                    sensor_1_c=s1,
                    sensor_1_valid=bool(latest_msg["sensor_1_valid"]) if latest_msg and latest_msg["sensor_1_valid"] is not None else None,
                    sensor_2_c=s2,
                    sensor_2_valid=bool(latest_msg["sensor_2_valid"]) if latest_msg and latest_msg["sensor_2_valid"] is not None else None,
                    sensor_3_c=s3,
                    sensor_3_valid=s3_val,
                    temp_diff_c=round(diff, 3) if diff is not None else None,
                    latest_decision=latest_assess["decision"] if latest_assess else None,
                    latest_reliability_score=latest_assess["reliability_score"] if latest_assess else None,
                    total_messages=msg_count,
                    is_simulated=is_sim,
                )
            )

        return devices
    finally:
        conn.close()



@app.get("/api/devices/{node_id}", response_model=DeviceSummary)
def get_device_detail(node_id: str):
    devices = get_devices()
    for d in devices:
        if d.node_id == node_id:
            return d
    raise HTTPException(status_code=404, detail=f"Device '{node_id}' not found")


@app.get("/api/telemetry", response_model=List[TelemetryPoint])
def get_telemetry(
    node_id: Optional[str] = Query(None, description="Filter by node ID"),
    source: Optional[str] = Query(None, description="Optional filter: 'physical', 'simulated', or None for all"),
    limit: int = Query(100, ge=1, le=1000, description="Max points to return"),
):
    conn = get_db_connection()
    try:
        query = """
            SELECT id, received_at, node_id, sequence_number, uptime_ms,
                   sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                   sensor_3_c, sensor_3_valid,
                   validation_status, validation_reason, raw_payload
            FROM sensor_messages
            WHERE 1=1
        """
        params = []
        if node_id and isinstance(node_id, str):
            query += " AND node_id = ?"
            params.append(node_id)
        if source == "physical":
            query += f" AND {SQL_PHYSICAL_WHERE}"
        elif source == "simulated":
            query += f" AND {SQL_SIMULATED_WHERE}"

        limit_val = limit if isinstance(limit, int) else 100
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit_val)

        rows = conn.execute(query, params).fetchall()

        points = []
        prev_seq = None
        prev_time = None

        for r in reversed(rows):  # Return in chronological order
            s1 = r["sensor_1_c"]
            s2 = r["sensor_2_c"]
            s3 = r["sensor_3_c"] if "sensor_3_c" in r.keys() else None
            s3_val = bool(r["sensor_3_valid"]) if "sensor_3_valid" in r.keys() and r["sensor_3_valid"] is not None else None
            diff = abs(s1 - s2) if s1 is not None and s2 is not None else None
            is_valid = r["validation_status"] in ("VALID", "WARNING")
            curr_seq = r["sequence_number"]
            curr_time = r["received_at"]

            # Explicit gap detection across missing sequence or time interval
            is_gap = False
            if prev_seq is not None and curr_seq is not None and curr_seq > prev_seq + 1:
                is_gap = True
            elif prev_time is not None and curr_time is not None:
                try:
                    dt_prev = datetime.fromisoformat(prev_time)
                    dt_curr = datetime.fromisoformat(curr_time)
                    if (dt_curr - dt_prev).total_seconds() > 15.0:
                        is_gap = True
                except Exception:
                    pass

            prev_seq = curr_seq
            prev_time = curr_time

            nid = r["node_id"]
            is_sim = is_simulated_payload(r["raw_payload"], nid)

            points.append(
                TelemetryPoint(
                    id=r["id"],
                    received_at=r["received_at"],
                    node_id=nid,
                    sequence_number=curr_seq,
                    uptime_ms=r["uptime_ms"],
                    sensor_1_c=s1,
                    sensor_1_valid=bool(r["sensor_1_valid"]) if r["sensor_1_valid"] is not None else None,
                    sensor_2_c=s2,
                    sensor_2_valid=bool(r["sensor_2_valid"]) if r["sensor_2_valid"] is not None else None,
                    sensor_3_c=s3,
                    sensor_3_valid=s3_val,
                    temp_diff_c=round(diff, 3) if diff is not None else None,
                    is_valid_reading=is_valid,
                    validation_status=r["validation_status"],
                    validation_reason=r["validation_reason"],
                    is_simulated=is_sim,
                    is_packet_gap_prior=is_gap,
                )
            )

        return points
    finally:
        conn.close()


@app.get("/api/reliability/assessments", response_model=List[AssessmentItem])
def get_assessments(
    node_id: Optional[str] = Query(None, description="Filter by node ID"),
    source: Optional[str] = Query(None, description="Filter: 'physical', 'simulated', or None for all"),
    decision: Optional[str] = Query(None, description="Filter by decision"),
    limit: int = Query(50, ge=1, le=200, description="Pagination limit"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
):
    conn = get_db_connection()
    try:
        query = """
            SELECT ra.id, ra.message_id, ra.received_at, ra.node_id,
                   ra.decision, ra.reliability_score, ra.primary_reason,
                   ra.reasons, ra.diagnostics_json,
                   sm.sensor_1_c, sm.sensor_2_c, sm.sensor_3_c, sm.sequence_number,
                   sm.validation_status, sm.validation_reason, sm.raw_payload
            FROM reliability_assessments ra
            LEFT JOIN sensor_messages sm ON ra.message_id = sm.id
            WHERE 1=1
        """
        params = []
        if node_id and isinstance(node_id, str):
            query += " AND ra.node_id = ?"
            params.append(node_id)
        if decision and isinstance(decision, str):
            query += " AND ra.decision = ?"
            params.append(decision.upper())
        if source == "physical":
            query += f" AND ({SQL_PHYSICAL_WHERE.replace('raw_payload', 'sm.raw_payload').replace('node_id', 'sm.node_id')})"
        elif source == "simulated":
            query += f" AND ({SQL_SIMULATED_WHERE.replace('raw_payload', 'sm.raw_payload').replace('node_id', 'sm.node_id')})"

        limit_val = limit if isinstance(limit, int) else 50
        offset_val = offset if isinstance(offset, int) else 0
        query += " ORDER BY ra.id DESC LIMIT ? OFFSET ?"
        params.extend([limit_val, offset_val])

        rows = conn.execute(query, params).fetchall()

        assessments = []
        for r in rows:
            try:
                reasons = json.loads(r["reasons"]) if r["reasons"] else []
            except Exception:
                reasons = [r["reasons"]] if r["reasons"] else []

            try:
                diagnostics = json.loads(r["diagnostics_json"]) if r["diagnostics_json"] else {}
            except Exception:
                diagnostics = {}

            nid = r["node_id"]
            val_status = r["validation_status"]
            val_reason = r["validation_reason"] or ""
            prim_reason = r["primary_reason"] or ""
            is_malformed = bool(
                val_status == "INVALID"
                and ("malformed" in val_reason.lower() or "malformed" in prim_reason.lower())
            )

            # Ensure malformed JSON displays the parsing error as the primary diagnostic,
            # and clean reasons/checks so node_id_validity is not shown for pre-validation syntax errors
            if is_malformed:
                diag_msg = val_reason if "malformed" in val_reason.lower() else prim_reason
                prim_reason = diag_msg
                reasons = [diag_msg]
                diagnostics = {
                    "score": 0.0,
                    "decision": "UNCERTAIN",
                    "checks": [
                        {
                            "name": "json_syntax",
                            "passed": False,
                            "penalty": 100.0,
                            "reason": diag_msg,
                            "metrics": {},
                        }
                    ],
                    "metrics": {},
                }

            is_ingestion = bool(
                val_status == "INVALID"
                or not nid
                or "node_id" in prim_reason.lower()
                or "malformed" in prim_reason.lower()
            )
            is_sim = is_simulated_payload(r["raw_payload"], nid)

            hyb = diagnostics.get("hybrid", {}) if isinstance(diagnostics, dict) else {}
            hybrid_dec = hyb.get("final_decision") or r["decision"]
            rule_dec = hyb.get("rule_decision") or r["decision"]
            ml_pred_class = hyb.get("ml_decision")
            ml_conf = hyb.get("ml_confidence")
            ml_cal = hyb.get("ml_is_calibrated")
            ml_ver = hyb.get("model_version")
            ml_lat = hyb.get("ml_latency_ms")
            arb_reason = hyb.get("arbiter_reason")

            assessments.append(
                AssessmentItem(
                    id=r["id"],
                    message_id=r["message_id"],
                    received_at=r["received_at"],
                    node_id=nid,
                    decision=r["decision"],
                    reliability_score=r["reliability_score"],
                    score_type="rule_based_heuristic",
                    primary_reason=prim_reason,
                    reasons=reasons,
                    diagnostics=diagnostics,
                    sensor_1_c=r["sensor_1_c"],
                    sensor_2_c=r["sensor_2_c"],
                    sensor_3_c=r["sensor_3_c"] if "sensor_3_c" in r.keys() else None,
                    seq=r["sequence_number"],
                    validation_status=val_status,
                    validation_reason=val_reason,
                    is_ingestion_fault=is_ingestion,
                    is_simulated=is_sim,
                    hybrid_decision=hybrid_dec,
                    rule_decision=rule_dec,
                    ml_predicted_class=ml_pred_class,
                    ml_confidence=ml_conf,
                    ml_is_calibrated=ml_cal,
                    ml_model_version=ml_ver,
                    ml_latency_ms=ml_lat,
                    arbiter_reason=arb_reason,
                )
            )

        return assessments
    finally:
        conn.close()


@app.get("/api/events", response_model=List[EventHistoryItem])
def get_events(
    node_id: Optional[str] = Query(None, description="Filter by node ID"),
    source: Optional[str] = Query(None, description="Filter: 'physical', 'simulated', or None for all"),
    validation_status: Optional[str] = Query(None, description="VALID, WARNING, or INVALID"),
    decision: Optional[str] = Query(None, description="Reliability decision filter"),
    search: Optional[str] = Query(None, description="Search reasons and payloads"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    conn = get_db_connection()
    try:
        query = """
            SELECT sm.id, sm.received_at, sm.topic, sm.node_id,
                   sm.sequence_number, sm.uptime_ms,
                   sm.sensor_1_c, sm.sensor_2_c,
                   sm.validation_status, sm.validation_reason,
                   sm.raw_payload,
                   ra.decision, ra.reliability_score, ra.primary_reason
            FROM sensor_messages sm
            LEFT JOIN reliability_assessments ra ON sm.id = ra.message_id
            WHERE 1=1
        """
        params = []
        if node_id and isinstance(node_id, str):
            query += " AND sm.node_id = ?"
            params.append(node_id)
        if validation_status and isinstance(validation_status, str):
            query += " AND sm.validation_status = ?"
            params.append(validation_status.upper())
        if decision and isinstance(decision, str):
            query += " AND ra.decision = ?"
            params.append(decision.upper())
        if source == "physical":
            query += f" AND ({SQL_PHYSICAL_WHERE.replace('raw_payload', 'sm.raw_payload').replace('node_id', 'sm.node_id')})"
        elif source == "simulated":
            query += f" AND ({SQL_SIMULATED_WHERE.replace('raw_payload', 'sm.raw_payload').replace('node_id', 'sm.node_id')})"
        if search and isinstance(search, str):
            query += " AND (sm.validation_reason LIKE ? OR sm.raw_payload LIKE ? OR ra.primary_reason LIKE ?)"
            term = f"%{search}%"
            params.extend([term, term, term])

        limit_val = limit if isinstance(limit, int) else 50
        offset_val = offset if isinstance(offset, int) else 0
        query += " ORDER BY sm.id DESC LIMIT ? OFFSET ?"
        params.extend([limit_val, offset_val])

        rows = conn.execute(query, params).fetchall()

        events = []
        for r in rows:
            val_status = r["validation_status"]
            val_reason = r["validation_reason"]
            primary_reason = r["primary_reason"]

            # For malformed JSON, ensure the JSON parsing error is the primary diagnostic
            if val_status == "INVALID" and val_reason and "malformed" in val_reason.lower():
                primary_reason = val_reason

            is_sim = is_simulated_payload(r["raw_payload"], r["node_id"])

            events.append(
                EventHistoryItem(
                    id=r["id"],
                    received_at=r["received_at"],
                    topic=r["topic"],
                    node_id=r["node_id"],
                    sequence_number=r["sequence_number"],
                    uptime_ms=r["uptime_ms"],
                    sensor_1_c=r["sensor_1_c"],
                    sensor_2_c=r["sensor_2_c"],
                    validation_status=val_status,
                    validation_reason=val_reason,
                    decision=r["decision"],
                    reliability_score=r["reliability_score"],
                    primary_reason=primary_reason,
                    raw_payload=r["raw_payload"],
                    is_simulated=is_sim,
                )
            )

        return events
    finally:
        conn.close()


@app.get("/api/system/status", response_model=SystemStatus)
def get_system_status():
    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0
    mqtt_host = os.getenv("TRUSTLOOP_MQTT_HOST", "127.0.0.1")
    mqtt_port = int(os.getenv("TRUSTLOOP_MQTT_PORT", "1883"))

    # Active broker socket probe
    broker_reachable = False
    broker_latency_ms = None
    try:
        t0 = time.perf_counter()
        with socket.create_connection((mqtt_host, mqtt_port), timeout=1.0):
            broker_latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            broker_reachable = True
    except (socket.timeout, ConnectionRefusedError, OSError):
        broker_reachable = False

    # Ingestion activity
    total_msgs = 0
    total_assessments = 0
    last_msg_at = None
    gateway_status = "idle"
    try:
        conn = get_db_connection()
        try:
            total_msgs = conn.execute("SELECT COUNT(*) FROM sensor_messages").fetchone()[0]
            total_assessments = conn.execute("SELECT COUNT(*) FROM reliability_assessments").fetchone()[0]
            latest_row = conn.execute("SELECT received_at FROM sensor_messages ORDER BY id DESC LIMIT 1").fetchone()
            if latest_row:
                last_msg_at = latest_row[0]
                dt = datetime.fromisoformat(last_msg_at)
                sec_since = (datetime.now(timezone.utc) - dt).total_seconds()
                if sec_since < 120:
                    gateway_status = "active"
        finally:
            conn.close()
    except Exception:
        pass

    return SystemStatus(
        api_version="1.0.0",
        python_version=sys.version.split()[0],
        database_path="data/trustloop.db",
        database_size_bytes=db_size,
        mqtt_host=mqtt_host,
        mqtt_port=mqtt_port,
        mqtt_topic="trustloop/+/raw",
        online_threshold_seconds=ONLINE_THRESHOLD_SECONDS,
        broker_reachable=broker_reachable,
        broker_latency_ms=broker_latency_ms,
        broker_probed_at=datetime.now(timezone.utc).isoformat(),
        gateway_status=gateway_status,
        last_message_received_at=last_msg_at,
        total_messages_count=total_msgs,
        total_assessments_count=total_assessments,
    )


# -------------------------------------------------------------
# Simulator Control Endpoints
# -------------------------------------------------------------
@app.get("/api/simulator/status", response_model=SimulatorStatus)
def get_simulator_status():
    from app.simulate import simulator
    return simulator.get_status()


@app.post("/api/simulator/start", response_model=SimulatorStatus)
def start_simulator(req: Optional[SimulatorStartRequest] = None):
    from app.simulate import simulator
    scenario = req.scenario if req and req.scenario else "normal"
    interval_s = req.interval_s if req and req.interval_s else 2.0
    count = req.count if req else None
    if req and req.node_id:
        simulator.node_id = req.node_id
    try:
        status = simulator.start(scenario=scenario, interval_s=interval_s, count=count)
        return status
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/simulator/stop", response_model=SimulatorStatus)
def stop_simulator():
    from app.simulate import simulator
    return simulator.stop()


@app.post("/api/simulator/step")
def step_simulator(req: Optional[SimulatorStepRequest] = None):
    from app.simulate import simulator
    if req and req.node_id:
        simulator.node_id = req.node_id
    scenario = req.scenario if req else None
    try:
        msg_id, assessment = simulator.step(scenario=scenario)
        return {
            "message_id": msg_id,
            "payload": simulator.last_payload,
            "assessment": assessment.to_dict(),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/simulator/reset", response_model=SimulatorStatus)
def reset_simulator():
    from app.simulate import simulator
    simulator.reset()
    return simulator.get_status()


@app.get("/api/model/status")
def get_model_status():
    """Return model runtime status, version, and training metrics."""
    status = ModelManager.get_instance().get_status()
    try:
        from app.anomaly import AnomalyDetector
        status["anomaly_detector"] = AnomalyDetector.get_instance().get_status()
    except Exception:
        status["anomaly_detector"] = {"status": "UNAVAILABLE"}
    try:
        from app.temporal import TemporalIntelligenceEngine
        status["temporal_engine"] = {"status": "ACTIVE", "tracked_nodes": len(TemporalIntelligenceEngine.get_instance().nodes)}
    except Exception:
        status["temporal_engine"] = {"status": "UNAVAILABLE"}
    try:
        from app.network_health import NetworkHealthMonitor
        status["network_health_monitor"] = {"status": "ACTIVE", "tracked_nodes": len(NetworkHealthMonitor.get_instance().nodes)}
    except Exception:
        status["network_health_monitor"] = {"status": "UNAVAILABLE"}
    return status


@app.get("/api/temporal/status")
def get_temporal_status():
    """Return status of Temporal Intelligence Engine."""
    try:
        from app.temporal import TemporalIntelligenceEngine
        engine = TemporalIntelligenceEngine.get_instance()
        return {
            "status": "ACTIVE",
            "capabilities": ["EWMA", "CUSUM", "ChangePoint", "SpikeRecovery", "RollingVarianceFlatline"],
            "tracked_nodes_count": len(engine.nodes),
        }
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)}


@app.get("/api/network/status")
def get_network_health_status():
    """Return status of Network Health Monitor."""
    try:
        from app.network_health import NetworkHealthMonitor
        mon = NetworkHealthMonitor.get_instance()
        return {
            "status": "ACTIVE",
            "capabilities": ["SequenceGaps", "BurstLoss", "StaleTelemetry", "ReconnectionHandling", "WindowedDropRate"],
            "tracked_nodes_count": len(mon.nodes),
        }
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)}


@app.get("/api/model/anomaly/status")
def get_anomaly_model_status():
    """Return unsupervised anomaly detection model status, threshold, and metrics."""
    try:
        from app.anomaly import AnomalyDetector
        return AnomalyDetector.get_instance().get_status()
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc), "algorithm": "IsolationForest"}


@app.get("/api/model/anomaly/evaluation")
def get_anomaly_evaluation():
    """Return unsupervised anomaly benchmark report."""
    report_path = ROOT / "evaluation" / "baselines" / "anomaly_v1_0_0" / "anomaly_report.json"
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to read anomaly benchmark: {exc}")
    eval_root = ROOT / "evaluation" / "anomaly_benchmark_report.json"
    if eval_root.exists():
        try:
            with open(eval_root, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    raise HTTPException(status_code=404, detail="Anomaly evaluation report not found. Run app/evaluate_anomaly.py first.")


@app.get("/api/model/evaluation")
def get_model_evaluation():
    """Return comparative held-out benchmark report."""
    report_path = ROOT / "evaluation" / "hybrid_benchmark_report.json"
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            pass
    meta = ModelManager.get_instance().metadata
    if meta and "test_metrics" in meta:
        return meta
    return {"status": "NO_EVALUATION_REPORT", "message": "Benchmark report not yet generated"}


@app.get("/api/model/baseline")
def get_model_baseline():
    """Return versioned, leakage-free AI/ML baseline evaluation report."""
    baseline_dir = ROOT / "evaluation" / "baselines"
    v1_report = baseline_dir / "baseline_v1_0_0" / "baseline_report.json"
    if v1_report.exists():
        try:
            with open(v1_report, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to read baseline report: {exc}")

    # Fallback to any existing baseline report in baselines directory
    if baseline_dir.exists():
        candidates = sorted(baseline_dir.glob("*/baseline_report.json"), reverse=True)
        if candidates:
            try:
                with open(candidates[0], "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Failed to read baseline report: {exc}")

    raise HTTPException(status_code=404, detail="Baseline evaluation report not found. Run app/baseline_eval.py first.")


# Mount compiled frontend static bundle if available
from fastapi.staticfiles import StaticFiles

FRONTEND_DIST = ROOT / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")


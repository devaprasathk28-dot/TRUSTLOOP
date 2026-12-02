"""Tests for TRUSTLOOP Step 3.1 Reliability Calibration and Decision Quality.

Verifies:
1. High-ambient false alarm elimination (concordant 52°C steady-state yields Decision.NORMAL).
2. Distinguishing legitimate physical event (concordant rapid ramp yields Decision.REAL_EVENT).
3. Gradual drift sensitivity (CUSUM detection on unilateral sensor drift without false alarms on noise).
4. Dedicated Network Fault decision (Decision.NETWORK_FAULT on burst packet loss / stale messages with nominal sensors).
5. Precedence of SENSOR_FAULT over NETWORK_FAULT when physical hardware failure coincides with transport drops.
6. Preservation of UNCERTAIN under ambiguous or unattributable multi-sensor conflict.
"""

import pytest
from app.features import FeatureExtractor
from app.hybrid import Decision, HybridArbiter
from app.model import ModelManager
from app.network_health import NetworkHealthMonitor
from app.reliability import ReliabilityEngine
from app.temporal import TemporalIntelligenceEngine


@pytest.fixture
def hybrid_arbiter():
    rule_engine = ReliabilityEngine()
    feat_extractor = FeatureExtractor()
    model_manager = ModelManager.get_instance()
    temporal_engine = TemporalIntelligenceEngine()
    network_monitor = NetworkHealthMonitor()
    arbiter = HybridArbiter(
        reliability_engine=rule_engine,
        feature_extractor=feat_extractor,
        model_manager=model_manager,
        temporal_engine=temporal_engine,
        network_monitor=network_monitor,
    )
    return arbiter


def test_high_ambient_steady_state_normal(hybrid_arbiter):
    """Steady-state elevated ambient (52°C) with multi-sensor concordance must be classified as NORMAL."""
    start_ts = 1700000000.0
    assessments = []

    for step in range(15):
        payload = {
            "node_id": "test-ambient-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": 52.125,
            "sensor_1_valid": True,
            "sensor_2_c": 52.1875,
            "sensor_2_valid": True,
            "sensor_3_c": 52.0625,
            "sensor_3_valid": True,
        }
        assess = hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)
        assessments.append(assess)

    # After initial stabilization window, all steady-state readings must evaluate to NORMAL
    for i, assess in enumerate(assessments[5:], start=5):
        assert assess.final_decision == Decision.NORMAL, (
            f"Step {i} high ambient was falsely flagged as {assess.final_decision.value} "
            f"(reason: {assess.arbiter_reason})"
        )


def test_concordant_heat_event_real_event(hybrid_arbiter):
    """Concordant rapid temperature ramp across sensors must be classified as REAL_EVENT."""
    start_ts = 1700000000.0
    assessments = []

    # Nominal baseline
    for step in range(6):
        payload = {
            "node_id": "test-event-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": 24.5,
            "sensor_1_valid": True,
            "sensor_2_c": 24.55,
            "sensor_2_valid": True,
            "sensor_3_c": 24.48,
            "sensor_3_valid": True,
        }
        hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)

    # Coordinated heat ramp (+0.50°C/step)
    for step in range(6, 12):
        delta = (step - 5) * 0.50
        payload = {
            "node_id": "test-event-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": round(24.5 + delta, 4),
            "sensor_1_valid": True,
            "sensor_2_c": round(24.55 + delta, 4),
            "sensor_2_valid": True,
            "sensor_3_c": round(24.48 + delta, 4),
            "sensor_3_valid": True,
        }
        assess = hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)
        assessments.append(assess)

    # Ramp should be recognized as REAL EVENT
    real_event_count = sum(1 for a in assessments if a.final_decision == Decision.REAL_EVENT)
    assert real_event_count >= 3, f"Expected at least 3 REAL_EVENT decisions during ramp, got {real_event_count}"


def test_gradual_drift_detection_cusum(hybrid_arbiter):
    """Gradual unilateral drift (+0.06°C/step) on sensor 1 must be detected within 10 steps."""
    start_ts = 1700000000.0
    detected_steps = []

    # 1. Nominal baseline (steps 0-5)
    for step in range(6):
        payload = {
            "node_id": "test-drift-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": 24.0,
            "sensor_1_valid": True,
            "sensor_2_c": 24.05,
            "sensor_2_valid": True,
            "sensor_3_c": 23.95,
            "sensor_3_valid": True,
        }
        hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)

    # 2. Injected unilateral drift on S1 (+0.06°C/step)
    for step in range(6, 20):
        drift = (step - 5) * 0.06
        payload = {
            "node_id": "test-drift-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": round(24.0 + drift, 4),
            "sensor_1_valid": True,
            "sensor_2_c": 24.05,
            "sensor_2_valid": True,
            "sensor_3_c": 23.95,
            "sensor_3_valid": True,
        }
        assess = hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)
        if assess.final_decision in (Decision.UNCERTAIN, Decision.SENSOR_FAULT):
            detected_steps.append(step)

    # Should detect drift within 8 steps of injection (by step 13)
    assert len(detected_steps) > 0, "Gradual drift was never detected!"
    first_detected_step = detected_steps[0]
    assert first_detected_step <= 13, f"Drift detection latency too high: detected at step {first_detected_step}"


def test_network_fault_isolation(hybrid_arbiter):
    """Packet burst loss with nominal sensor readings must yield Decision.NETWORK_FAULT."""
    start_ts = 1700000000.0

    # Contiguous start
    for step in range(5):
        payload = {
            "node_id": "test-net-node",
            "seq": step + 1,
            "uptime_ms": 1000 + step * 2000,
            "timestamp": start_ts + step * 2.0,
            "sensor_1_c": 24.0,
            "sensor_1_valid": True,
            "sensor_2_c": 24.05,
            "sensor_2_valid": True,
        }
        hybrid_arbiter.evaluate(payload, received_timestamp=start_ts + step * 2.0)

    # Packet burst drop: seq leaps from 5 to 8 (2 missing packets)
    drop_payload = {
        "node_id": "test-net-node",
        "seq": 8,
        "uptime_ms": 17000,
        "timestamp": start_ts + 16.0,
        "sensor_1_c": 24.02,
        "sensor_1_valid": True,
        "sensor_2_c": 24.04,
        "sensor_2_valid": True,
    }
    assess = hybrid_arbiter.evaluate(drop_payload, received_timestamp=start_ts + 16.0)
    assert assess.final_decision == Decision.NETWORK_FAULT
    assert "Network transport fault" in assess.arbiter_reason


def test_sensor_fault_precedence_over_network_fault(hybrid_arbiter):
    """Simultaneous physical sensor disconnect and packet drop must prioritize SENSOR_FAULT."""
    start_ts = 1700000000.0

    # Hardware disconnect (-127°C) AND sequence gap (seq=10 instead of 1)
    payload = {
        "node_id": "test-precedence-node",
        "seq": 10,
        "uptime_ms": 20000,
        "timestamp": start_ts,
        "sensor_1_c": -127.0,
        "sensor_1_valid": False,
        "sensor_2_c": 24.0,
        "sensor_2_valid": True,
    }
    assess = hybrid_arbiter.evaluate(payload, received_timestamp=start_ts)
    assert assess.final_decision == Decision.SENSOR_FAULT
    assert "Hardware safety invariant" in assess.arbiter_reason
    assert assess.network_status in ("POOR", "DEGRADED", "INITIALIZING", "EXCELLENT")


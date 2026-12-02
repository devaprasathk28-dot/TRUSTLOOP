"""Unit and regression tests for TRUSTLOOP Temporal Intelligence Engine (app.temporal).

Validates:
1. EWMA baseline smoothing and tracking error calculation.
2. CUSUM persistent unilateral drift detection (pre-threshold accumulation).
3. Rolling sample variance collapse and flatline detection at benign plausible temperatures.
4. Multi-sensor concordant change-point detection (real event) vs unilateral spike.
5. Intermittent spike persistence and recovery tracking.
6. Seamless support for 2-sensor and 3-sensor payloads.
7. Node isolation and reset handling.
"""

import math
import numpy as np
import pytest

from app.temporal import (
    NodeTemporalState,
    SensorTemporalMetrics,
    SensorTemporalTracker,
    TemporalAssessment,
    TemporalIntelligenceEngine,
)


def test_sensor_tracker_ewma_smoothing():
    """Verify EWMA smoothly tracks steady state and attenuates measurement noise."""
    tracker = SensorTemporalTracker("sensor_1", ewma_alpha=0.20)
    # Feed 10 samples around 24.0°C with small zero-mean noise
    temps = [24.05, 23.95, 24.02, 23.98, 24.01, 23.99, 24.03, 23.97, 24.00, 24.00]
    metrics = None
    for i, t in enumerate(temps):
        metrics = tracker.update(t, timestamp=1000.0 + i * 2.0)

    assert metrics is not None
    assert metrics.current_temp == 24.00
    assert metrics.ewma_temp is not None
    assert abs(metrics.ewma_temp - 24.0) < 0.05
    assert abs(metrics.ewma_residual) < 0.05


def test_cusum_detects_unilateral_drift_before_gross_threshold():
    """CUSUM must accumulate small sustained unilateral shifts (>0.15°C) and trigger alarm."""
    tracker = SensorTemporalTracker("sensor_1", cusum_k=0.50, cusum_h=4.0)
    peer_baseline = 24.0

    # Nominal period: 10 steps at 24.0°C -> CUSUM remains 0
    for i in range(10):
        m = tracker.update(24.0, timestamp=1000.0 + i * 2.0, peer_consensus_temp=peer_baseline)
        assert m.cusum_alarm is False
        assert m.cusum_high == 0.0

    # Drift period: temperature slowly rises by 0.08°C per step (0.8°C total, below 2.0°C gross limit)
    alarm_triggered = False
    alarm_step = -1
    for i in range(10, 25):
        t_drift = 24.0 + (i - 9) * 0.08
        m = tracker.update(t_drift, timestamp=1000.0 + i * 2.0, peer_consensus_temp=peer_baseline)
        if m.cusum_alarm:
            alarm_triggered = True
            alarm_step = i
            break

    assert alarm_triggered is True
    # CUSUM detects the sustained shift before gross 2.0°C threshold (which would need 25 steps)
    assert alarm_step < 20


def test_rolling_variance_flatline_detection():
    """Rolling variance drops to 0.0 on frozen digital sensor, confirming flatline."""
    tracker = SensorTemporalTracker("sensor_2", variance_window=8, flatline_min_steps=6)

    # 1. Active noisy operation: variance is non-zero
    for i in range(10):
        # DS18B20 12-bit quantization noise toggling between 24.5000 and 24.5625
        t_val = 24.50 if (i % 2 == 0) else 24.5625
        m = tracker.update(t_val, timestamp=1000.0 + i * 2.0)
        assert m.flatline_detected is False

    # 2. Sensor freezes at constant 24.5000°C (benign plausible temperature)
    flatline_flagged = False
    for i in range(10, 22):
        m = tracker.update(24.50, timestamp=1000.0 + i * 2.0)
        if m.flatline_detected:
            flatline_flagged = True
            break

    assert flatline_flagged is True
    assert m.rolling_variance == 0.0
    assert m.flatline_steps >= 6


def test_intermittent_spike_and_recovery_tracking():
    """Single acute jump that recovers next step is tracked as recovered spike."""
    tracker = SensorTemporalTracker("sensor_1", spike_rate_threshold_c_s=0.35)

    # Nominal baseline: 24.0°C
    for i in range(5):
        tracker.update(24.0, timestamp=1000.0 + i * 2.0)

    # Acute spike to 27.0°C (rate = 3.0°C / 2s = 1.5°C/s >= 0.35)
    m_spike = tracker.update(27.0, timestamp=1010.0)
    assert m_spike.recent_spikes_count == 1
    assert m_spike.last_spike_recovered is False

    # Next step returns to baseline 24.0°C
    m_rec = tracker.update(24.0, timestamp=1012.0)
    assert m_rec.last_spike_recovered is True
    assert m_rec.recent_spikes_count == 1


def test_node_temporal_state_concordant_change_point():
    """Concordant multi-sensor temperature shift flags concordant change point."""
    node_state = NodeTemporalState("test_node")

    # Baseline nominal operation: 8 steps at 24.0°C
    for i in range(8):
        payload = {
            "node_id": "test_node",
            "seq": i,
            "sensor_1_c": 24.0,
            "sensor_1_valid": True,
            "sensor_2_c": 24.05,
            "sensor_2_valid": True,
            "sensor_3_c": 24.02,
            "sensor_3_valid": True,
            "timestamp": 1000.0 + i * 2.0,
        }
        res = node_state.evaluate(payload, received_timestamp=1000.0 + i * 2.0)
        assert res.concordant_change_point is False

    # Real thermal heater step: all 3 sensors rise together by +2.5°C
    for i in range(8, 12):
        payload = {
            "node_id": "test_node",
            "seq": i,
            "sensor_1_c": 26.5,
            "sensor_1_valid": True,
            "sensor_2_c": 26.55,
            "sensor_2_valid": True,
            "sensor_3_c": 26.52,
            "sensor_3_valid": True,
            "timestamp": 1000.0 + i * 2.0,
        }
        res = node_state.evaluate(payload, received_timestamp=1000.0 + i * 2.0)

    assert res.concordant_change_point is True
    assert any("concordant" in r.lower() for r in res.reasons)


def test_node_temporal_state_two_sensor_mode():
    """Temporal engine handles 2-sensor payloads without sensor_3 seamlessly."""
    node_state = NodeTemporalState("two_sensor_node")
    for i in range(10):
        payload = {
            "node_id": "two_sensor_node",
            "seq": i,
            "sensor_1_c": 23.5,
            "sensor_1_valid": True,
            "sensor_2_c": 23.55,
            "sensor_2_valid": True,
            "timestamp": 1000.0 + i * 2.0,
        }
        res = node_state.evaluate(payload, received_timestamp=1000.0 + i * 2.0)

    assert res.node_id == "two_sensor_node"
    assert res.sensors["sensor_1"].current_temp == 23.5
    assert res.sensors["sensor_2"].current_temp == 23.55
    assert res.sensors["sensor_3"].current_temp is None


def test_temporal_engine_singleton_and_isolation():
    """Engine maintains isolated state across multiple node IDs."""
    engine = TemporalIntelligenceEngine.get_instance()
    engine.reset_all()

    p_a = {"node_id": "node_A", "seq": 1, "sensor_1_c": 22.0, "sensor_1_valid": True, "sensor_2_c": 22.1, "sensor_2_valid": True, "timestamp": 100.0}
    p_b = {"node_id": "node_B", "seq": 1, "sensor_1_c": 35.0, "sensor_1_valid": True, "sensor_2_c": 35.1, "sensor_2_valid": True, "timestamp": 100.0}

    res_a = engine.evaluate(p_a)
    res_b = engine.evaluate(p_b)

    assert res_a.sensors["sensor_1"].current_temp == 22.0
    assert res_b.sensors["sensor_1"].current_temp == 35.0
    assert len(engine.nodes) == 2


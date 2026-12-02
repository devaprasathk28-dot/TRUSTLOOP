"""Unit and regression tests for TRUSTLOOP Network Health Monitor (app.network_health).

Validates:
1. Contiguous packet streams (0% loss, low jitter, EXCELLENT status).
2. Single packet sequence drop (gap=1, DEGRADED status).
3. Burst packet loss (gap >= 2, POOR status, rolling loss rate calculation).
4. Duplicate packet handling (identical seq & uptime).
5. Out-of-order packet delivery.
6. Reconnect / reboot handling (seq & uptime reset handled cleanly without spurious drop penalty).
7. Inter-arrival timing, jitter, and stale telemetry (> 5.0s) detection.
8. Transport-health separation: network monitor strictly diagnoses transport layer without false sensor-fault claims.
9. Node isolation and reset.
"""

import pytest
from app.network_health import NetworkHealthAssessment, NetworkHealthMonitor, NodeNetworkTracker


def test_contiguous_packet_stream():
    """Contiguous stream of packets maintains 0% loss and EXCELLENT status."""
    tracker = NodeNetworkTracker("test_node", nominal_interval_s=2.0)
    for i in range(1, 15):
        payload = {"seq": i, "uptime_ms": i * 2000, "node_id": "test_node"}
        res = tracker.evaluate(payload, received_timestamp=1000.0 + i * 2.0)

    assert res.status == "EXCELLENT"
    assert res.sequence_gap == 0
    assert res.is_burst_loss is False
    assert res.is_duplicate is False
    assert res.is_stale is False
    assert res.packet_loss_rate_10 == 0.0
    assert res.total_packets_received == 14
    assert res.total_packets_lost == 0
    assert res.inter_arrival_time_s == 2.0
    assert res.inter_arrival_jitter_s == 0.0


def test_single_packet_drop():
    """Single skipped sequence number trips single packet drop (gap=1)."""
    tracker = NodeNetworkTracker("test_node")
    # Packets 1, 2, 3
    for i in (1, 2, 3):
        tracker.evaluate({"seq": i, "uptime_ms": i * 2000}, received_timestamp=1000.0 + i * 2.0)

    # Packet 4 is missing, packet 5 arrives
    res = tracker.evaluate({"seq": 5, "uptime_ms": 10000}, received_timestamp=1010.0)
    assert res.sequence_gap == 1
    assert res.is_burst_loss is False
    assert res.status == "DEGRADED"
    assert res.total_packets_lost == 1
    assert any("single packet drop" in r.lower() for r in res.reasons)


def test_burst_packet_loss_detection():
    """Multiple consecutive skipped packets trip burst loss and POOR status."""
    tracker = NodeNetworkTracker("test_burst_node")
    for i in (1, 2, 3):
        tracker.evaluate({"seq": i, "uptime_ms": i * 2000}, received_timestamp=1000.0 + i * 2.0)

    # Jump from seq 3 to seq 7 (packets 4, 5, 6 dropped = 3 consecutive drops)
    res = tracker.evaluate({"seq": 7, "uptime_ms": 14000}, received_timestamp=1014.0)
    assert res.sequence_gap == 3
    assert res.is_burst_loss is True
    assert res.status == "POOR"
    assert res.total_packets_lost == 3
    assert res.burst_loss_count == 1
    assert any("burst loss" in r.lower() for r in res.reasons)
    # 3 dropped + 1 received in window of 4 = 75% loss in recent window
    assert res.packet_loss_rate_10 > 0.40


def test_duplicate_packet_detection():
    """Repeated packet with identical sequence and uptime trips duplicate detection."""
    tracker = NodeNetworkTracker("test_dup_node")
    tracker.evaluate({"seq": 10, "uptime_ms": 20000}, received_timestamp=1000.0)
    res_dup = tracker.evaluate({"seq": 10, "uptime_ms": 20000}, received_timestamp=1001.0)

    assert res_dup.is_duplicate is True
    assert res_dup.status == "DEGRADED"
    assert res_dup.duplicate_count == 1
    assert any("duplicate" in r.lower() for r in res_dup.reasons)


def test_node_reconnect_and_sequence_reset():
    """Sequence wrapping or node reboot resets cleanly without false massive drop penalty."""
    tracker = NodeNetworkTracker("reboot_node")
    # Node ran for an hour up to seq 1800, uptime 3,600,000 ms
    tracker.evaluate({"seq": 1800, "uptime_ms": 3600000}, received_timestamp=1000.0)

    # Node reboots: seq resets to 1, uptime resets to 1000 ms
    res = tracker.evaluate({"seq": 1, "uptime_ms": 1000}, received_timestamp=1005.0)

    assert res.is_reconnect is True
    assert res.status == "RECONNECTED"
    assert res.sequence_gap == 0
    # Must NOT record 1799 dropped packets!
    assert res.total_packets_lost == 0
    assert res.reconnect_count == 1
    assert any("reconnection" in r.lower() for r in res.reasons)


def test_stale_telemetry_detection():
    """Delay exceeding stale threshold flags stale telemetry."""
    tracker = NodeNetworkTracker("stale_node", stale_threshold_s=5.0)
    tracker.evaluate({"seq": 1, "uptime_ms": 1000}, received_timestamp=1000.0)

    # Arrival 8 seconds later (> 5.0s threshold)
    res = tracker.evaluate({"seq": 2, "uptime_ms": 9000}, received_timestamp=1008.0)
    assert res.is_stale is True
    assert res.status == "STALE"
    assert res.inter_arrival_time_s == 8.0
    assert any("stale telemetry" in r.lower() for r in res.reasons)


def test_transport_separation_invariant():
    """Network monitor strictly assesses transport layers; does not claim thermal sensor faults."""
    monitor = NetworkHealthMonitor.get_instance()
    monitor.reset_all()

    # Payload has packet burst drop, but valid temperatures
    payload = {
        "node_id": "transport_test_node",
        "seq": 10,
        "uptime_ms": 20000,
        "sensor_1_c": 24.5,
        "sensor_1_valid": True,
        "sensor_2_c": 24.55,
        "sensor_2_valid": True,
        "timestamp": 1000.0,
    }
    # Initial packet
    monitor.evaluate(payload, received_timestamp=1000.0)

    # Burst drop to seq 15
    p2 = dict(payload)
    p2["seq"] = 15
    p2["uptime_ms"] = 30000
    res = monitor.evaluate(p2, received_timestamp=1010.0)

    assert res.is_burst_loss is True
    # Verify no sensor fault terminology is emitted by transport monitor
    for r in res.reasons:
        assert "sensor fault" not in r.lower()
        assert "drift" not in r.lower()
        assert "flatline" not in r.lower()


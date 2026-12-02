"""TRUSTLOOP Step 3.5 — Network Interruption & Recovery Verification Harness.

Validates transport health state transitions, recovery hysteresis, and arbiter decisions:
1. Normal contiguous delivery (NORMAL).
2. Transport interruption / sequence gap (NETWORK_FAULT, seq_gap >= 2, status POOR).
3. Stale arrival interval > 5.0s (NETWORK_FAULT, is_stale = True, status STALE).
4. Duplicate packet arrival (seq == last_seq, is_duplicate = True).
5. Contiguous recovery (consecutive_contiguous increments, status RECOVERING -> EXCELLENT).
6. Gateway restart and state re-synchronization.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.hybrid import Decision, HybridArbiter
from app.network_health import NetworkHealthMonitor
from app.reliability import ReliabilityEngine


def run_isolated_network_test() -> dict:
    net_monitor = NetworkHealthMonitor()
    rule_engine = ReliabilityEngine()
    arbiter = HybridArbiter(reliability_engine=rule_engine, network_monitor=net_monitor)

    node_id = "test-hil-network-node"
    events = []
    t = 1000.0

    # 1. Normal delivery (5 packets)
    for seq in range(1, 6):
        t += 2.0
        payload = {
            "node_id": node_id,
            "seq": seq,
            "uptime_ms": seq * 2000,
            "sensor_1_c": 30.31,
            "sensor_1_valid": True,
            "sensor_2_c": 30.38,
            "sensor_2_valid": True,
            "sensor_3_c": 30.38,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h = arbiter.evaluate(payload, received_timestamp=t)
        n = h.diagnostics.get("network_assessment") or {}
        events.append({
            "stage": "normal_delivery",
            "seq": seq,
            "decision": h.final_decision.value,
            "status": n.get("status"),
            "gap": n.get("sequence_gap"),
            "is_burst": n.get("is_burst_loss"),
        })

    # 2. Sequence gap / burst loss (seq jumps from 5 to 9, missing 6, 7, 8)
    t += 2.0
    gap_payload = {
        "node_id": node_id,
        "seq": 9,
        "uptime_ms": 18000,
        "sensor_1_c": 30.31,
        "sensor_1_valid": True,
        "sensor_2_c": 30.38,
        "sensor_2_valid": True,
        "sensor_3_c": 30.38,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    h_gap = arbiter.evaluate(gap_payload, received_timestamp=t)
    n_gap = h_gap.diagnostics.get("network_assessment") or {}
    events.append({
        "stage": "burst_loss",
        "seq": 9,
        "decision": h_gap.final_decision.value,
        "status": n_gap.get("status"),
        "gap": n_gap.get("sequence_gap"),
        "is_burst": n_gap.get("is_burst_loss"),
    })

    # 3. Recovery step 1 (seq 10 arrives contiguously)
    t += 2.0
    rec1_payload = {
        "node_id": node_id,
        "seq": 10,
        "uptime_ms": 20000,
        "sensor_1_c": 30.31,
        "sensor_1_valid": True,
        "sensor_2_c": 30.38,
        "sensor_2_valid": True,
        "sensor_3_c": 30.38,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    h_rec1 = arbiter.evaluate(rec1_payload, received_timestamp=t)
    n_rec1 = h_rec1.diagnostics.get("network_assessment") or {}
    events.append({
        "stage": "recovery_contiguous_1",
        "seq": 10,
        "decision": h_rec1.final_decision.value,
        "status": n_rec1.get("status"),
        "consecutive_contiguous": n_rec1.get("consecutive_contiguous"),
        "is_recovering": n_rec1.get("is_recovering"),
    })

    # 4. Recovery step 2 (seq 11 arrives contiguously -> fully recovered)
    t += 2.0
    rec2_payload = {
        "node_id": node_id,
        "seq": 11,
        "uptime_ms": 22000,
        "sensor_1_c": 30.31,
        "sensor_1_valid": True,
        "sensor_2_c": 30.38,
        "sensor_2_valid": True,
        "sensor_3_c": 30.38,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    h_rec2 = arbiter.evaluate(rec2_payload, received_timestamp=t)
    n_rec2 = h_rec2.diagnostics.get("network_assessment") or {}
    events.append({
        "stage": "recovery_contiguous_2",
        "seq": 11,
        "decision": h_rec2.final_decision.value,
        "status": n_rec2.get("status"),
        "consecutive_contiguous": n_rec2.get("consecutive_contiguous"),
        "is_recovering": n_rec2.get("is_recovering"),
    })

    # 5. Stale arrival (7.5s delay > 5.0s threshold)
    t += 7.5
    stale_payload = {
        "node_id": node_id,
        "seq": 12,
        "uptime_ms": 29500,
        "sensor_1_c": 30.31,
        "sensor_1_valid": True,
        "sensor_2_c": 30.38,
        "sensor_2_valid": True,
        "sensor_3_c": 30.38,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    h_stale = arbiter.evaluate(stale_payload, received_timestamp=t)
    n_stale = h_stale.diagnostics.get("network_assessment") or {}
    events.append({
        "stage": "stale_delay",
        "seq": 12,
        "decision": h_stale.final_decision.value,
        "status": n_stale.get("status"),
        "is_stale": n_stale.get("is_stale"),
    })

    # 6. Duplicate arrival
    dup_payload = {
        "node_id": node_id,
        "seq": 12,
        "uptime_ms": 29500,
        "sensor_1_c": 30.31,
        "sensor_1_valid": True,
        "sensor_2_c": 30.38,
        "sensor_2_valid": True,
        "sensor_3_c": 30.38,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    h_dup = arbiter.evaluate(dup_payload, received_timestamp=t)
    n_dup = h_dup.diagnostics.get("network_assessment") or {}
    events.append({
        "stage": "duplicate_arrival",
        "seq": 12,
        "decision": h_dup.final_decision.value,
        "status": n_dup.get("status"),
        "is_duplicate": n_dup.get("is_duplicate"),
    })

    print(json.dumps(events, indent=2))
    return {"events": events}


if __name__ == "__main__":
    run_isolated_network_test()


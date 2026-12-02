"""TRUSTLOOP Network Health Monitor.

Provides dedicated transport-layer health monitoring completely decoupled from
thermal sensor-fault diagnosis:
1. Sequence Tracking:
   - Sequence gaps (single drops vs burst drops).
   - Duplicate messages (identical sequence and uptime).
   - Out-of-order deliveries.
2. Reconnection & Reboot Handling:
   - Detects node restart when sequence resets along with uptime reset.
   - Cleans sequence expectations without treating reboots as massive packet loss.
3. Missing-Sample Rates over Configurable Windows:
   - Tracks rolling packet delivery ratio and loss rates over 10-, 30-, and 60-sample windows.
4. Inter-Arrival Time & Jitter & Stale Telemetry:
   - Measures arrival interval, interval standard deviation (jitter), and flags stale messages.
5. Transport Diagnosis:
   - Categorizes transport health into EXCELLENT, DEGRADED, POOR, STALE, RECONNECTED.
   - Reuses actual gateway sequence and timestamp semantics.
   - Never assumes missing packets can be reconstructed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import logging
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("trustloop.network")

DEFAULT_NOMINAL_INTERVAL_S = 2.0
DEFAULT_STALE_THRESHOLD_S = 5.0


@dataclass
class NetworkHealthAssessment:
    """Standardized assessment of MQTT transport and network telemetry health."""

    node_id: str
    status: str  # "EXCELLENT", "DEGRADED", "POOR", "STALE", "RECONNECTED", "INITIALIZING"
    sequence_number: Optional[int]
    expected_sequence_number: Optional[int]
    sequence_gap: int  # Number of missing packets before this message (0 = contiguous)
    is_burst_loss: bool  # True if sequence_gap >= 2
    is_duplicate: bool
    is_out_of_order: bool
    is_reconnect: bool
    is_stale: bool
    inter_arrival_time_s: Optional[float]
    inter_arrival_jitter_s: Optional[float]
    rolling_mean_interval_s: Optional[float]
    rolling_std_interval_s: Optional[float]
    packet_loss_rate_10: float
    packet_loss_rate_30: float
    packet_loss_rate_60: float
    total_packets_received: int
    total_packets_lost: int
    burst_loss_count: int
    duplicate_count: int
    out_of_order_count: int
    reconnect_count: int
    reasons: List[str]
    diagnostics: Dict[str, Any]
    consecutive_contiguous: int = 0
    is_recovering: bool = False
    recovery_duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NodeNetworkTracker:
    """Tracks network health statistics for a specific node stream."""

    def __init__(
        self,
        node_id: str,
        nominal_interval_s: float = DEFAULT_NOMINAL_INTERVAL_S,
        stale_threshold_s: float = DEFAULT_STALE_THRESHOLD_S,
    ):
        self.node_id = node_id
        self.nominal_interval_s = nominal_interval_s
        self.stale_threshold_s = stale_threshold_s

        # Sequence state
        self.last_seq: Optional[int] = None
        self.last_uptime_ms: Optional[int] = None
        self.last_received_ts: Optional[float] = None

        # Cumulative counters
        self.total_received: int = 0
        self.total_lost: int = 0
        self.reconnect_count: int = 0
        self.duplicate_count: int = 0
        self.out_of_order_count: int = 0
        self.burst_loss_count: int = 0

        # Step 3.3 Recovery & Transient Tracking
        self.consecutive_contiguous: int = 0
        self.recovery_threshold: int = 2
        self.last_drop_ts: Optional[float] = None
        self.recovery_duration_s: float = 0.0

        # Rolling windows: delivery outcomes (1 = received, 0 = lost)
        self.delivery_history: Deque[int] = deque(maxlen=60)
        # Rolling arrival intervals (seconds)
        self.interval_history: Deque[float] = deque(maxlen=30)

    def evaluate(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
    ) -> NetworkHealthAssessment:
        seq = payload.get("seq")
        uptime_ms = payload.get("uptime_ms")
        ts = received_timestamp or payload.get("timestamp") or 0.0

        is_reconnect = False
        is_duplicate = False
        is_out_of_order = False
        is_burst_loss = False
        seq_gap = 0
        expected_seq: Optional[int] = None
        inter_arrival_s: Optional[float] = None
        jitter_s: Optional[float] = None
        is_stale = False
        reasons: List[str] = []

        # -------------------------------------------------------------
        # 1. Inter-arrival timing analysis
        # -------------------------------------------------------------
        if self.last_received_ts is not None and ts > self.last_received_ts:
            inter_arrival_s = ts - self.last_received_ts
            jitter_s = abs(inter_arrival_s - self.nominal_interval_s)
            self.interval_history.append(inter_arrival_s)

            if inter_arrival_s > self.stale_threshold_s:
                is_stale = True
                reasons.append(
                    f"Stale telemetry: arrival interval ({inter_arrival_s:.2f}s) exceeded threshold ({self.stale_threshold_s:.2f}s)"
                )
        elif self.last_received_ts is not None and ts <= self.last_received_ts:
            # Monotonicity check
            inter_arrival_s = 0.0
            jitter_s = self.nominal_interval_s

        # -------------------------------------------------------------
        # 2. Sequence Analysis
        # -------------------------------------------------------------
        if isinstance(seq, int) and seq >= 0:
            if self.last_seq is None:
                # First packet from this node
                expected_seq = seq
                self.delivery_history.append(1)
                self.total_received += 1
            else:
                expected_seq = self.last_seq + 1

                # Check for Reconnect / Reboot:
                # Sequence went backwards AND uptime either dropped or is under 5000ms
                if seq < self.last_seq:
                    if (self.last_uptime_ms is not None and uptime_ms is not None and uptime_ms < self.last_uptime_ms) or (uptime_ms is not None and uptime_ms < 5000):
                        is_reconnect = True
                        self.reconnect_count += 1
                        self.consecutive_contiguous = 0
                        reasons.append(
                            f"Node reconnection detected (seq reset {self.last_seq} -> {seq}, uptime reset {self.last_uptime_ms} -> {uptime_ms}ms)"
                        )
                        # Reset sequence expectation
                        self.delivery_history.append(1)
                        self.total_received += 1
                    else:
                        is_out_of_order = True
                        self.out_of_order_count += 1
                        self.consecutive_contiguous = 0
                        reasons.append(f"Out-of-order packet: expected seq {expected_seq}, received {seq}")
                elif seq == self.last_seq:
                    # Duplicate or repeated sequence counter check
                    self.consecutive_contiguous = 0
                    if self.last_uptime_ms == uptime_ms:
                        is_duplicate = True
                        self.duplicate_count += 1
                        reasons.append(f"Duplicate packet received (seq {seq}, uptime {uptime_ms}ms)")
                    else:
                        # Stalled/repeated sequence counter with advanced uptime
                        is_duplicate = True
                        self.duplicate_count += 1
                        reasons.append(f"Sequence counter repeated ({seq}) with advanced uptime ({uptime_ms}ms)")
                elif seq > expected_seq:
                    # Packet drop detected
                    seq_gap = seq - expected_seq
                    self.total_lost += seq_gap
                    self.consecutive_contiguous = 0
                    self.last_drop_ts = ts
                    if seq_gap >= 2:
                        is_burst_loss = True
                        self.burst_loss_count += 1
                        reasons.append(f"Packet burst loss detected: {seq_gap} consecutive packets lost (expected {expected_seq}, got {seq})")
                    else:
                        reasons.append(f"Single packet drop detected: seq {expected_seq} missing")

                    # Record dropped slots in delivery history
                    for _ in range(min(seq_gap, 30)):
                        self.delivery_history.append(0)
                    self.delivery_history.append(1)
                    self.total_received += 1
                else:
                    # Contiguous delivery (seq == expected_seq)
                    if not is_stale:
                        self.consecutive_contiguous += 1
                        if self.last_drop_ts is not None:
                            self.recovery_duration_s = max(0.0, ts - self.last_drop_ts)
                    self.delivery_history.append(1)
                    self.total_received += 1

            self.last_seq = seq
            self.last_uptime_ms = uptime_ms
        else:
            reasons.append("Missing or invalid integer sequence number")

        self.last_received_ts = ts

        # -------------------------------------------------------------
        # 3. Rolling Window Loss Rates
        # -------------------------------------------------------------
        def compute_loss_rate(window_size: int) -> float:
            if not self.delivery_history:
                return 0.0
            recent = list(self.delivery_history)[-window_size:]
            total = len(recent)
            lost = total - sum(recent)
            return round(lost / total, 4)

        loss_10 = compute_loss_rate(10)
        loss_30 = compute_loss_rate(30)
        loss_60 = compute_loss_rate(60)

        # -------------------------------------------------------------
        # 4. Interval Statistics
        # -------------------------------------------------------------
        if len(self.interval_history) >= 2:
            n_inv = len(self.interval_history)
            mean_inv = sum(self.interval_history) / n_inv
            var_inv = sum((x - mean_inv) ** 2 for x in self.interval_history) / (n_inv - 1)
            std_inv = math.sqrt(var_inv)
        else:
            mean_inv = inter_arrival_s
            std_inv = None

        # -------------------------------------------------------------
        # 5. Overall Transport Status Determination (Priority Ordered)
        # -------------------------------------------------------------
        is_recovering = False
        if is_reconnect:
            status = "RECONNECTED"
        elif is_burst_loss:
            status = "POOR"
        elif is_stale:
            status = "STALE"
        elif seq_gap > 0:
            status = "DEGRADED"
        elif is_duplicate or is_out_of_order:
            status = "DEGRADED"
        elif self.consecutive_contiguous < self.recovery_threshold and self.last_drop_ts is not None:
            status = "RECOVERING"
            is_recovering = True
            reasons.append(
                f"Network transport recovering ({self.consecutive_contiguous}/{self.recovery_threshold} consecutive contiguous packets)"
            )
        elif self.total_received < 3:
            status = "INITIALIZING"
        elif len(self.delivery_history) >= 10 and loss_10 >= 0.35 and self.consecutive_contiguous < 5:
            status = "DEGRADED"
        else:
            status = "EXCELLENT"

        diagnostics: Dict[str, Any] = {
            "duplicate_count": self.duplicate_count,
            "out_of_order_count": self.out_of_order_count,
            "burst_loss_count": self.burst_loss_count,
            "reconnect_count": self.reconnect_count,
            "delivery_window_samples": len(self.delivery_history),
            "consecutive_contiguous": self.consecutive_contiguous,
            "is_recovering": is_recovering,
            "recovery_duration_s": round(self.recovery_duration_s, 3),
        }

        return NetworkHealthAssessment(
            node_id=self.node_id,
            status=status,
            sequence_number=seq,
            expected_sequence_number=expected_seq,
            sequence_gap=seq_gap,
            is_burst_loss=is_burst_loss,
            is_duplicate=is_duplicate,
            is_out_of_order=is_out_of_order,
            is_reconnect=is_reconnect,
            is_stale=is_stale,
            inter_arrival_time_s=round(inter_arrival_s, 3) if inter_arrival_s is not None else None,
            inter_arrival_jitter_s=round(jitter_s, 3) if jitter_s is not None else None,
            rolling_mean_interval_s=round(mean_inv, 3) if mean_inv is not None else None,
            rolling_std_interval_s=round(std_inv, 3) if std_inv is not None else None,
            packet_loss_rate_10=loss_10,
            packet_loss_rate_30=loss_30,
            packet_loss_rate_60=loss_60,
            total_packets_received=self.total_received,
            total_packets_lost=self.total_lost,
            burst_loss_count=self.burst_loss_count,
            duplicate_count=self.duplicate_count,
            out_of_order_count=self.out_of_order_count,
            reconnect_count=self.reconnect_count,
            reasons=reasons,
            diagnostics=diagnostics,
            consecutive_contiguous=self.consecutive_contiguous,
            is_recovering=is_recovering,
            recovery_duration_s=round(self.recovery_duration_s, 3),
        )

    def reset(self) -> None:
        self.last_seq = None
        self.last_uptime_ms = None
        self.last_received_ts = None
        self.total_received = 0
        self.total_lost = 0
        self.reconnect_count = 0
        self.duplicate_count = 0
        self.out_of_order_count = 0
        self.burst_loss_count = 0
        self.delivery_history.clear()
        self.interval_history.clear()


class NetworkHealthMonitor:
    """Singleton monitor managing network health state across all nodes."""

    _instance: Optional[NetworkHealthMonitor] = None

    def __init__(
        self,
        nominal_interval_s: float = DEFAULT_NOMINAL_INTERVAL_S,
        stale_threshold_s: float = DEFAULT_STALE_THRESHOLD_S,
    ):
        self.nominal_interval_s = nominal_interval_s
        self.stale_threshold_s = stale_threshold_s
        self.nodes: Dict[str, NodeNetworkTracker] = {}

    @classmethod
    def get_instance(cls) -> NetworkHealthMonitor:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def evaluate(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
    ) -> NetworkHealthAssessment:
        node_id = str(payload.get("node_id") or "default_node")
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeNetworkTracker(
                node_id,
                nominal_interval_s=self.nominal_interval_s,
                stale_threshold_s=self.stale_threshold_s,
            )
        return self.nodes[node_id].evaluate(payload, received_timestamp=received_timestamp)

    def reset_node(self, node_id: str) -> None:
        if node_id in self.nodes:
            self.nodes[node_id].reset()

    def reset_all(self) -> None:
        self.nodes.clear()

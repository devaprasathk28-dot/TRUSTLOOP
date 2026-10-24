"""TRUSTLOOP Reliability Engine.

This module provides explainable reliability checks and diagnostic evaluation
for dual-sensor IoT telemetry nodes (e.g., ESP32 with dual DS18B20 sensors).

Rule-Based Score vs. Calibrated Probability:
--------------------------------------------
- `reliability_score` is a deterministic engineering index (0.0 to 100.0)
  derived from weighted penalty deductions for violated physical and sensor rules.
- It is NOT a calibrated probability. Calibrated probabilities require empirical
  validation against labeled historical fault datasets (e.g. via Platt scaling
  or isotonic regression) to reflect a true frequentist or Bayesian likelihood.
  In this engine, `calibrated_probability` is explicitly None to avoid misleading
  operators.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Deque, Dict, List, Optional


class Decision(str, Enum):
    """Categorical assessment of the reading.

    Decisions follow strict evidence criteria:
    - REAL_EVENT: Corroborated physical change (e.g. dual sensors jump together concordantly).
    - SENSOR_FAULT: Strong evidence of sensor/hardware failure.
    - UNCERTAIN: Ambiguous evidence, single sensor jump with no backup, missing context,
                 or telemetry interruptions.
    - NORMAL: Reading is within all expected physical and operational thresholds.
    """

    NORMAL = "NORMAL"
    REAL_EVENT = "REAL EVENT"
    SENSOR_FAULT = "SENSOR FAULT"
    UNCERTAIN = "UNCERTAIN"


# DS18B20 Hardware and Physical Constants
DS18B20_MIN_TEMP_C = -55.0
DS18B20_MAX_TEMP_C = 125.0
DS18B20_DISCONNECT_C = -127.0
DS18B20_POWER_ON_RESET_C = 85.0

# Engineering Defaults
DEFAULT_MAX_AGREEMENT_DIFF_C = 2.0  # Max acceptable difference between dual sensors (C)
DEFAULT_MAX_RATE_OF_CHANGE_C_PER_S = 1.5  # Max plausible rate of change in normal air/ambient (C/s)
DEFAULT_FLATLINE_WINDOW_SIZE = 10  # Minimum samples to evaluate flatline
DEFAULT_MIN_FLATLINE_DURATION_S = 15.0  # Minimum elapsed seconds before declaring a flatline
DEFAULT_EXPECTED_INTERVAL_S = 2.0  # Expected telemetry period (seconds)
DEFAULT_STALE_INTERVAL_FACTOR = 3.0  # Gaps > 3x expected interval flagged as stale


@dataclass
class DiagnosticCheck:
    """Result of an individual explainable rule check."""

    name: str
    passed: bool
    penalty: float
    reason: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReliabilityAssessment:
    """Complete evaluation report for a telemetry record."""

    decision: Decision
    reliability_score: float  # 0.0 to 100.0 heuristic rule score
    calibrated_probability: Optional[float]  # Always None (explained in docstring)
    primary_reason: str
    reasons: List[str]
    checks: List[DiagnosticCheck]
    metrics: Dict[str, Any]
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision.value,
            "reliability_score": round(self.reliability_score, 2),
            "calibrated_probability": self.calibrated_probability,
            "primary_reason": self.primary_reason,
            "reasons": self.reasons,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "penalty": c.penalty,
                    "reason": c.reason,
                    "metrics": c.metrics,
                }
                for c in self.checks
            ],
            "metrics": self.metrics,
            "timestamp": self.timestamp,
        }


@dataclass
class TelemetrySample:
    """Historical sample stored in sliding window."""

    seq: Optional[int]
    uptime_ms: Optional[int]
    timestamp: float
    s1: Optional[float]
    s2: Optional[float]


class NodeState:
    """Tracks historical telemetry state and sliding window for a single node."""

    def __init__(self, window_size: int = DEFAULT_FLATLINE_WINDOW_SIZE):
        self.window_size = window_size
        self.history: Deque[TelemetrySample] = deque(maxlen=window_size)
        self.last_seq: Optional[int] = None
        self.last_uptime_ms: Optional[int] = None
        self.last_timestamp: Optional[float] = None

    def reset_history(self) -> None:
        """Clear historical samples upon reboot or sequence restart."""
        self.history.clear()

    def update(
        self,
        seq: Optional[int],
        uptime_ms: Optional[int],
        timestamp: float,
        s1: Optional[float],
        s2: Optional[float],
    ) -> None:
        self.history.append(
            TelemetrySample(
                seq=seq,
                uptime_ms=uptime_ms,
                timestamp=timestamp,
                s1=s1,
                s2=s2,
            )
        )
        if seq is not None:
            self.last_seq = seq
        if uptime_ms is not None:
            self.last_uptime_ms = uptime_ms
        self.last_timestamp = timestamp


class ReliabilityEngine:
    """Deterministic, explainable sensor reliability evaluation engine.

    Evaluates:
    1. Schema validity and payload integrity.
    2. DS18B20 physical range and contextual fault values (-127C, +85C).
    3. Dual sensor agreement / divergence.
    4. Telemetry continuity: packet gaps and node reboots.
    5. Staleness: elapsed time since prior transmission.
    6. Flatline: sensor output frozen while sibling moves, vs. natural thermal stability.
    7. Rate of change: sudden spikes, distinguishing REAL_EVENT from SENSOR_FAULT.
    """

    def __init__(
        self,
        max_agreement_diff_c: float = DEFAULT_MAX_AGREEMENT_DIFF_C,
        max_rate_of_change_c_per_s: float = DEFAULT_MAX_RATE_OF_CHANGE_C_PER_S,
        flatline_window_size: int = DEFAULT_FLATLINE_WINDOW_SIZE,
        min_flatline_duration_s: float = DEFAULT_MIN_FLATLINE_DURATION_S,
        expected_interval_s: float = DEFAULT_EXPECTED_INTERVAL_S,
    ):
        self.max_agreement_diff_c = max_agreement_diff_c
        self.max_rate_of_change_c_per_s = max_rate_of_change_c_per_s
        self.flatline_window_size = flatline_window_size
        self.min_flatline_duration_s = min_flatline_duration_s
        self.expected_interval_s = expected_interval_s
        self.nodes: Dict[str, NodeState] = {}

    def _get_node_state(self, node_id: str) -> NodeState:
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeState(window_size=self.flatline_window_size)
        return self.nodes[node_id]

    @staticmethod
    def _is_finite_number(value: Any) -> bool:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )

    def evaluate(
        self,
        payload: Any,
        received_timestamp: Optional[float] = None,
    ) -> ReliabilityAssessment:
        """Evaluate an incoming payload and return an explainable assessment."""
        if received_timestamp is None:
            received_timestamp = datetime.now(timezone.utc).timestamp()

        checks: List[DiagnosticCheck] = []
        reasons: List[str] = []
        metrics: Dict[str, Any] = {}
        total_penalty = 0.0

        # -------------------------------------------------------------
        # 1. Structural Validation
        # -------------------------------------------------------------
        if not isinstance(payload, dict):
            reason = "Malformed payload: root must be a JSON object"
            check = DiagnosticCheck(
                name="payload_structure",
                passed=False,
                penalty=100.0,
                reason=reason,
            )
            return ReliabilityAssessment(
                decision=Decision.UNCERTAIN,
                reliability_score=0.0,
                calibrated_probability=None,
                primary_reason=reason,
                reasons=[reason],
                checks=[check],
                metrics={},
            )

        node_id = payload.get("node_id")
        if not isinstance(node_id, str) or not node_id.strip():
            reason = "Missing or invalid node_id"
            check = DiagnosticCheck(
                name="node_id_validity",
                passed=False,
                penalty=100.0,
                reason=reason,
            )
            return ReliabilityAssessment(
                decision=Decision.UNCERTAIN,
                reliability_score=0.0,
                calibrated_probability=None,
                primary_reason=reason,
                reasons=[reason],
                checks=[check],
                metrics={},
            )

        # Isolate simulated rolling history from physical device state to prevent cross-contamination
        is_sim = (
            bool(payload.get("is_simulated"))
            or "sim" in node_id.lower()
            or "demo" in node_id.lower()
        )
        state_key = f"sim:{node_id}" if is_sim else node_id
        node_state = self._get_node_state(state_key)

        # -------------------------------------------------------------
        # 2. Extract Sensor Fields
        # -------------------------------------------------------------
        s1_raw = payload.get("sensor_1_c")
        s1_valid_flag = payload.get("sensor_1_valid")
        s2_raw = payload.get("sensor_2_c")
        s2_valid_flag = payload.get("sensor_2_valid")
        seq = payload.get("seq")
        uptime_ms = payload.get("uptime_ms")

        s1_num = float(s1_raw) if self._is_finite_number(s1_raw) else None
        s2_num = float(s2_raw) if self._is_finite_number(s2_raw) else None

        metrics["sensor_1_c"] = s1_num
        metrics["sensor_2_c"] = s2_num
        metrics["seq"] = seq
        metrics["uptime_ms"] = uptime_ms

        # -------------------------------------------------------------
        # 3. Telemetry Continuity & Reboot Detection (Pre-Check)
        # -------------------------------------------------------------
        missing_data_detected = False
        reboot_detected = False

        if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0:
            if node_state.last_seq is not None:
                expected_seq = node_state.last_seq + 1
                if seq > expected_seq:
                    missing_data_detected = True
                    dropped = seq - expected_seq
                    penalty = min(25.0, 5.0 * dropped)
                    reason = f"Packet loss detected: sequence jumped from {node_state.last_seq} to {seq} ({dropped} dropped)"
                    checks.append(
                        DiagnosticCheck(
                            name="sequence_continuity",
                            passed=False,
                            penalty=penalty,
                            reason=reason,
                            metrics={"dropped_packets": dropped},
                        )
                    )
                    total_penalty += penalty
                    reasons.append(reason)
                elif seq < node_state.last_seq:
                    # Sequence rollback - node restart
                    reboot_detected = True
                    node_state.reset_history()
                    reason = f"Sequence rollback detected ({node_state.last_seq} -> {seq}), node restarted"
                    checks.append(
                        DiagnosticCheck(
                            name="sequence_continuity",
                            passed=False,
                            penalty=10.0,
                            reason=reason,
                        )
                    )
                    total_penalty += 10.0
                    reasons.append(reason)
                else:
                    checks.append(
                        DiagnosticCheck(
                            name="sequence_continuity",
                            passed=True,
                            penalty=0.0,
                            reason="Sequence number contiguous",
                        )
                    )
            else:
                checks.append(
                    DiagnosticCheck(
                        name="sequence_continuity",
                        passed=True,
                        penalty=0.0,
                        reason="Initial sequence received",
                    )
                )
        else:
            checks.append(
                DiagnosticCheck(
                    name="sequence_continuity",
                    passed=False,
                    penalty=15.0,
                    reason="Invalid or missing sequence number",
                )
            )
            total_penalty += 15.0
            reasons.append("Invalid or missing sequence number")

        # Uptime reboot check
        if isinstance(uptime_ms, int) and not isinstance(uptime_ms, bool) and uptime_ms >= 0:
            if node_state.last_uptime_ms is not None and uptime_ms < node_state.last_uptime_ms:
                reboot_detected = True
                node_state.reset_history()
                reason = (
                    f"Node reboot detected: uptime decreased from "
                    f"{node_state.last_uptime_ms}ms to {uptime_ms}ms"
                )
                checks.append(
                    DiagnosticCheck(
                        name="uptime_continuity",
                        passed=False,
                        penalty=10.0,
                        reason=reason,
                    )
                )
                total_penalty += 10.0
                reasons.append(reason)
            else:
                checks.append(
                    DiagnosticCheck(
                        name="uptime_continuity",
                        passed=True,
                        penalty=0.0,
                        reason="Uptime monotonically increasing",
                    )
                )
        else:
            checks.append(
                DiagnosticCheck(
                    name="uptime_continuity",
                    passed=False,
                    penalty=10.0,
                    reason="Invalid or missing uptime_ms",
                )
            )
            total_penalty += 10.0

        # Staleness Check (Time Gap Between Readings)
        stale_detected = False
        if node_state.last_timestamp is not None and not reboot_detected:
            time_gap = received_timestamp - node_state.last_timestamp
            metrics["time_gap_s"] = round(time_gap, 2)
            stale_threshold = self.expected_interval_s * DEFAULT_STALE_INTERVAL_FACTOR
            if time_gap > stale_threshold:
                stale_detected = True
                penalty = min(20.0, 10.0 + (time_gap / self.expected_interval_s) * 2.0)
                reason = f"Telemetry is stale: time gap of {time_gap:.1f}s exceeds threshold ({stale_threshold:.1f}s)"
                checks.append(
                    DiagnosticCheck(
                        name="staleness",
                        passed=False,
                        penalty=penalty,
                        reason=reason,
                        metrics={"gap_s": round(time_gap, 2)},
                    )
                )
                total_penalty += penalty
                reasons.append(reason)
            else:
                checks.append(
                    DiagnosticCheck(
                        name="staleness",
                        passed=True,
                        penalty=0.0,
                        reason=f"Telemetry interval normal ({time_gap:.1f}s)",
                        metrics={"gap_s": round(time_gap, 2)},
                    )
                )

        # -------------------------------------------------------------
        # 4. Sensor Hardware & Range Checks (Invalid Readings)
        # -------------------------------------------------------------
        s1_usable = False
        s2_usable = False
        sensor_fault_detected = False

        prev_sample = node_state.history[-1] if node_state.history else None

        for i, val, flag in [
            (1, s1_num, s1_valid_flag),
            (2, s2_num, s2_valid_flag),
        ]:
            sensor_name = f"sensor_{i}"
            other_val = s2_num if i == 1 else s1_num
            prev_val = getattr(prev_sample, f"s{i}") if prev_sample else None

            sensor_issues = []
            penalty = 0.0

            if flag is not True:
                sensor_issues.append(f"{sensor_name} flag reported invalid ({flag})")
                penalty += 40.0
                sensor_fault_detected = True

            if val is None:
                sensor_issues.append(f"{sensor_name} value is missing or non-numeric")
                penalty += 50.0
                sensor_fault_detected = True
            else:
                # Check for DS18B20 disconnect value (-127C)
                if abs(val - DS18B20_DISCONNECT_C) < 0.1:
                    sensor_issues.append(
                        f"{sensor_name} read -127.0C (DS18B20 disconnect / wiring fault)"
                    )
                    penalty += 50.0
                    sensor_fault_detected = True

                # Context-aware DS18B20 power-on reset check (+85C)
                elif abs(val - DS18B20_POWER_ON_RESET_C) < 0.05:
                    # +85C is the DS18B20 power-on reset state if read before first conversion.
                    # However, +85C can also be a legitimate temperature in hot environments.
                    # It is flagged as a power-on reset fault ONLY if:
                    # 1) It occurs on initial boot (seq <= 1 or uptime_ms < 2500) while other sensor is at ambient, OR
                    # 2) It jumped abruptly to 85.0C from a baseline far from 85C (e.g. from 25C to 85C), OR
                    # 3) Sibling sensor is healthy and reading a significantly different temperature.
                    is_boot_reading = (
                        (isinstance(seq, int) and seq <= 1)
                        or (isinstance(uptime_ms, int) and uptime_ms < 2500)
                    )
                    abrupt_jump = prev_val is not None and abs(prev_val - 85.0) > 10.0
                    sibling_divergence = other_val is not None and abs(other_val - 85.0) > self.max_agreement_diff_c

                    if (is_boot_reading and sibling_divergence) or abrupt_jump or (sibling_divergence and prev_val is None):
                        sensor_issues.append(
                            f"{sensor_name} read 85.0C (suspected DS18B20 power-on reset default without conversion)"
                        )
                        penalty += 45.0
                        sensor_fault_detected = True
                    else:
                        # Legitimate 85C reading in a hot process, agreed upon by sibling or gradual trend
                        if flag is True:
                            if i == 1:
                                s1_usable = True
                            else:
                                s2_usable = True

                # Check physical range (-55C to +125C)
                elif not (DS18B20_MIN_TEMP_C <= val <= DS18B20_MAX_TEMP_C):
                    sensor_issues.append(
                        f"{sensor_name} reading {val}C outside physical DS18B20 limits"
                    )
                    penalty += 50.0
                    sensor_fault_detected = True
                else:
                    if flag is True:
                        if i == 1:
                            s1_usable = True
                        else:
                            s2_usable = True

            passed = len(sensor_issues) == 0
            check_reason = (
                f"{sensor_name} verified valid"
                if passed
                else "; ".join(sensor_issues)
            )
            checks.append(
                DiagnosticCheck(
                    name=f"{sensor_name}_limits",
                    passed=passed,
                    penalty=min(penalty, 50.0),
                    reason=check_reason,
                    metrics={"value": val, "flag": flag},
                )
            )
            if not passed:
                total_penalty += min(penalty, 50.0)
                reasons.extend(sensor_issues)

        # -------------------------------------------------------------
        # 5. Sensor Agreement Check (Dual Sensor Disagreement)
        # -------------------------------------------------------------
        diff = None
        disagreement_detected = False
        if s1_usable and s2_usable and s1_num is not None and s2_num is not None:
            diff = abs(s1_num - s2_num)
            metrics["dual_sensor_diff_c"] = round(diff, 3)

            if diff > self.max_agreement_diff_c:
                disagreement_detected = True
                penalty = min(40.0, 15.0 + (diff - self.max_agreement_diff_c) * 10.0)
                reason = (
                    f"Dual sensors disagree: delta {diff:.2f}C exceeds "
                    f"threshold {self.max_agreement_diff_c:.2f}C"
                )
                checks.append(
                    DiagnosticCheck(
                        name="sensor_agreement",
                        passed=False,
                        penalty=penalty,
                        reason=reason,
                        metrics={"diff_c": round(diff, 3)},
                    )
                )
                total_penalty += penalty
                reasons.append(reason)
            else:
                checks.append(
                    DiagnosticCheck(
                        name="sensor_agreement",
                        passed=True,
                        penalty=0.0,
                        reason=f"Dual sensors agree within {diff:.2f}C",
                        metrics={"diff_c": round(diff, 3)},
                    )
                )
        else:
            checks.append(
                DiagnosticCheck(
                    name="sensor_agreement",
                    passed=False,
                    penalty=15.0,
                    reason="Dual sensor agreement cannot be evaluated (one or both sensors unusable)",
                )
            )
            total_penalty += 15.0

        # -------------------------------------------------------------
        # 6. Flatline Detection (Frozen Sensor vs. Natural Equilibrium)
        # -------------------------------------------------------------
        flatline_s1 = False
        flatline_s2 = False

        if len(node_state.history) >= self.flatline_window_size - 1:
            recent_s1 = [s.s1 for s in node_state.history if s.s1 is not None]
            if s1_num is not None:
                recent_s1.append(s1_num)

            recent_s2 = [s.s2 for s in node_state.history if s.s2 is not None]
            if s2_num is not None:
                recent_s2.append(s2_num)

            first_ts = node_state.history[0].timestamp if node_state.history else received_timestamp
            window_duration = received_timestamp - first_ts

            # Flatline check requires BOTH sufficient samples AND sufficient elapsed time
            if (
                len(recent_s1) >= self.flatline_window_size
                and len(recent_s2) >= self.flatline_window_size
                and window_duration >= self.min_flatline_duration_s
            ):
                s1_constant = len(set(recent_s1)) == 1
                s2_constant = len(set(recent_s2)) == 1
                s1_span = max(recent_s1) - min(recent_s1)
                s2_span = max(recent_s2) - min(recent_s2)

                # Asymmetric flatline: One sensor is frozen while the other shows natural variation
                if s1_constant and s2_span > 0.15:
                    flatline_s1 = True
                    sensor_fault_detected = True
                    reason = (
                        f"Sensor 1 frozen: constant {s1_num}C for {window_duration:.1f}s "
                        f"while Sensor 2 exhibited natural variation ({s2_span:.2f}C span)"
                    )
                    reasons.append(reason)
                    checks.append(
                        DiagnosticCheck(
                            name="flatline_sensor_1",
                            passed=False,
                            penalty=30.0,
                            reason=reason,
                        )
                    )
                    total_penalty += 30.0
                elif s2_constant and s1_span > 0.15:
                    flatline_s2 = True
                    sensor_fault_detected = True
                    reason = (
                        f"Sensor 2 frozen: constant {s2_num}C for {window_duration:.1f}s "
                        f"while Sensor 1 exhibited natural variation ({s1_span:.2f}C span)"
                    )
                    reasons.append(reason)
                    checks.append(
                        DiagnosticCheck(
                            name="flatline_sensor_2",
                            passed=False,
                            penalty=30.0,
                            reason=reason,
                        )
                    )
                    total_penalty += 30.0
                elif s1_constant and s2_constant:
                    # Both sensors are constant: legitimate steady thermal equilibrium
                    checks.append(
                        DiagnosticCheck(
                            name="flatline_check",
                            passed=True,
                            penalty=0.0,
                            reason=f"Steady thermal equilibrium: both sensors steady over {window_duration:.1f}s",
                        )
                    )

        if not flatline_s1 and not flatline_s2 and not any(c.name.startswith("flatline_") for c in checks):
            checks.append(
                DiagnosticCheck(
                    name="flatline_check",
                    passed=True,
                    penalty=0.0,
                    reason="Thermal variance nominal; no frozen sensor detected",
                )
            )

        # -------------------------------------------------------------
        # 7. Rate of Change & Sudden Spikes (Event vs Fault)
        # -------------------------------------------------------------
        s1_delta: Optional[float] = None
        s2_delta: Optional[float] = None
        s1_roc: Optional[float] = None
        s2_roc: Optional[float] = None
        s1_spiked = False
        s2_spiked = False

        if len(node_state.history) > 0 and not reboot_detected:
            prev = node_state.history[-1]
            dt = max(received_timestamp - prev.timestamp, 0.1)

            if s1_num is not None and prev.s1 is not None:
                s1_delta = s1_num - prev.s1
                s1_roc = abs(s1_delta) / dt
                metrics["sensor_1_rate_c_s"] = round(s1_roc, 3)
                if s1_roc > self.max_rate_of_change_c_per_s:
                    s1_spiked = True

            if s2_num is not None and prev.s2 is not None:
                s2_delta = s2_num - prev.s2
                s2_roc = abs(s2_delta) / dt
                metrics["sensor_2_rate_c_s"] = round(s2_roc, 3)
                if s2_roc > self.max_rate_of_change_c_per_s:
                    s2_spiked = True

        rate_of_change_check_passed = True
        rate_reason = "Temperature rates of change within expected thermal inertia bounds"

        if s1_spiked or s2_spiked:
            if s1_spiked and s2_spiked:
                assert s1_delta is not None and s2_delta is not None
                same_direction = (s1_delta > 0 and s2_delta > 0) or (s1_delta < 0 and s2_delta < 0)
                magnitude_concordant = abs(s1_delta - s2_delta) <= self.max_agreement_diff_c
                if same_direction and magnitude_concordant:
                    rate_reason = (
                        f"Both sensors registered concurrent rapid temperature change "
                        f"(S1: {s1_delta:+.2f}C, S2: {s2_delta:+.2f}C in {dt:.1f}s)"
                    )
                else:
                    rate_reason = (
                        f"Sensors spiked in conflicting directions or non-concordant magnitudes "
                        f"(S1: {s1_delta:+.2f}C, S2: {s2_delta:+.2f}C)"
                    )
                    rate_of_change_check_passed = False
            elif s1_spiked and not s2_spiked:
                rate_reason = (
                    f"Sensor 1 spiked rapidly ({s1_delta:+.2f}C) while Sensor 2 remained stable"
                )
                rate_of_change_check_passed = False
                sensor_fault_detected = True
            elif s2_spiked and not s1_spiked:
                rate_reason = (
                    f"Sensor 2 spiked rapidly ({s2_delta:+.2f}C) while Sensor 1 remained stable"
                )
                rate_of_change_check_passed = False
                sensor_fault_detected = True

            if not rate_of_change_check_passed:
                total_penalty += 35.0
                reasons.append(rate_reason)
                checks.append(
                    DiagnosticCheck(
                        name="rate_of_change",
                        passed=False,
                        penalty=35.0,
                        reason=rate_reason,
                        metrics={"s1_delta": s1_delta, "s2_delta": s2_delta, "dt": dt},
                    )
                )
            else:
                checks.append(
                    DiagnosticCheck(
                        name="rate_of_change",
                        passed=True,
                        penalty=0.0,
                        reason=rate_reason,
                        metrics={"s1_delta": s1_delta, "s2_delta": s2_delta, "dt": dt},
                    )
                )

        # -------------------------------------------------------------
        # 8. Compute Rule-Based Reliability Score (Heuristic)
        # -------------------------------------------------------------
        final_score = max(0.0, min(100.0, 100.0 - total_penalty))

        # -------------------------------------------------------------
        # 9. Evidence-Based Decision Logic
        # -------------------------------------------------------------
        decision: Decision
        primary_reason: str

        if s1_spiked and s2_spiked and s1_usable and s2_usable:
            assert s1_delta is not None and s2_delta is not None
            same_direction = (s1_delta > 0 and s2_delta > 0) or (s1_delta < 0 and s2_delta < 0)
            post_jump_agreement = diff is not None and diff <= self.max_agreement_diff_c
            magnitude_concordant = abs(s1_delta - s2_delta) <= self.max_agreement_diff_c
            contiguous = not missing_data_detected and not stale_detected and not reboot_detected

            if same_direction and post_jump_agreement and magnitude_concordant and contiguous:
                decision = Decision.REAL_EVENT
                primary_reason = (
                    f"Real thermal event confirmed: concordant rapid temperature change on dual sensors "
                    f"(S1: {s1_delta:+.2f}C, S2: {s2_delta:+.2f}C, agreement: {diff:.2f}C)"
                )
            else:
                decision = Decision.UNCERTAIN
                primary_reason = (
                    "Uncertain: dual sensors changed rapidly but lacked corroborating consistency "
                    f"(same_direction={same_direction}, agree={post_jump_agreement}, "
                    f"concordant={magnitude_concordant}, contiguous={contiguous})"
                )
        elif sensor_fault_detected:
            decision = Decision.SENSOR_FAULT
            if flatline_s1:
                primary_reason = "Sensor fault: sensor 1 frozen while sensor 2 showed normal thermal variance"
            elif flatline_s2:
                primary_reason = "Sensor fault: sensor 2 frozen while sensor 1 showed normal thermal variance"
            elif s1_spiked and not s2_spiked:
                primary_reason = "Sensor fault: sensor 1 diverged rapidly while sensor 2 remained steady"
            elif s2_spiked and not s1_spiked:
                primary_reason = "Sensor fault: sensor 2 diverged rapidly while sensor 1 remained steady"
            elif not s1_usable and not s2_usable:
                primary_reason = "Sensor fault: both sensors unusable or reporting hardware errors"
            elif not s1_usable:
                primary_reason = "Sensor fault: sensor 1 reporting hardware fault or out-of-spec reading"
            else:
                primary_reason = "Sensor fault: sensor 2 reporting hardware fault or out-of-spec reading"
        elif disagreement_detected:
            decision = Decision.UNCERTAIN
            primary_reason = (
                f"Uncertain: dual sensors disagree by {diff:.2f}C without ground-truth attribution"
            )
        elif missing_data_detected or stale_detected or reboot_detected:
            decision = Decision.UNCERTAIN
            primary_reason = (
                "Uncertain: telemetry continuity interrupted (packet loss, staleness, or node reboot)"
            )
        elif not s1_usable or not s2_usable:
            decision = Decision.UNCERTAIN
            primary_reason = (
                "Uncertain: only one sensor is available; cross-sensor corroboration unavailable"
            )
        elif final_score >= 80.0 and len(reasons) == 0:
            decision = Decision.NORMAL
            primary_reason = "All reliability and physical consistency checks passed"
        else:
            decision = Decision.UNCERTAIN
            primary_reason = (
                f"Uncertain: minor anomalies detected ({'; '.join(reasons)})"
                if reasons
                else "Uncertain: telemetry lacks conclusive corroboration"
            )

        # Update node state history for future continuity checks
        node_state.update(
            seq=seq if isinstance(seq, int) else None,
            uptime_ms=uptime_ms if isinstance(uptime_ms, int) else None,
            timestamp=received_timestamp,
            s1=s1_num,
            s2=s2_num,
        )

        return ReliabilityAssessment(
            decision=decision,
            reliability_score=round(final_score, 2),
            calibrated_probability=None,
            primary_reason=primary_reason,
            reasons=reasons if reasons else ["Nominal operation"],
            checks=checks,
            metrics=metrics,
        )

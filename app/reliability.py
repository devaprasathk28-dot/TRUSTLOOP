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
    NETWORK_FAULT = "NETWORK FAULT"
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
    s3: Optional[float] = None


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
        s3: Optional[float] = None,
    ) -> None:
        self.history.append(
            TelemetrySample(
                seq=seq,
                uptime_ms=uptime_ms,
                timestamp=timestamp,
                s1=s1,
                s2=s2,
                s3=s3,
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
        s3_raw = payload.get("sensor_3_c")
        s3_valid_flag = payload.get("sensor_3_valid")
        has_sensor_3 = "sensor_3_c" in payload or "sensor_3_valid" in payload
        seq = payload.get("seq")
        uptime_ms = payload.get("uptime_ms")

        s1_num = float(s1_raw) if self._is_finite_number(s1_raw) else None
        s2_num = float(s2_raw) if self._is_finite_number(s2_raw) else None
        s3_num = float(s3_raw) if self._is_finite_number(s3_raw) else None

        metrics["sensor_1_c"] = s1_num
        metrics["sensor_2_c"] = s2_num
        if has_sensor_3:
            metrics["sensor_3_c"] = s3_num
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
        s3_usable = False
        sensor_fault_detected = False

        prev_sample = node_state.history[-1] if node_state.history else None

        sensor_values = [
            (1, s1_num, s1_valid_flag),
            (2, s2_num, s2_valid_flag),
        ]
        if has_sensor_3:
            sensor_values.append((3, s3_num, s3_valid_flag))

        for i, val, flag in sensor_values:
            sensor_name = f"sensor_{i}"
            sibling_values = [
                candidate
                for sensor_index, candidate, candidate_flag in sensor_values
                if sensor_index != i
                and candidate_flag is True
                and candidate is not None
            ]
            other_val = min(sibling_values, key=lambda candidate: abs(candidate - val)) if sibling_values and val is not None else (sibling_values[0] if sibling_values else None)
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
                            elif i == 2:
                                s2_usable = True
                            else:
                                s3_usable = True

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
                        elif i == 2:
                            s2_usable = True
                        else:
                            s3_usable = True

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
        # 5. Sensor Agreement Check (Pairwise Agreement)
        # -------------------------------------------------------------
        usable_sensors = {
            1: s1_num if s1_usable else None,
            2: s2_num if s2_usable else None,
            3: s3_num if has_sensor_3 and s3_usable else None,
        }
        usable_sensors = {
            index: value for index, value in usable_sensors.items()
            if value is not None
        }

        pair_differences = {}
        for offset, (left_index, left_value) in enumerate(usable_sensors.items()):
            for right_index, right_value in list(usable_sensors.items())[offset + 1:]:
                pair_differences[f"sensor_{left_index}_vs_sensor_{right_index}_diff_c"] = round(
                    abs(left_value - right_value), 3
                )

        if pair_differences:
            metrics["sensor_pair_differences_c"] = pair_differences

        disagreement_detected = any(
            difference > self.max_agreement_diff_c
            for difference in pair_differences.values()
        )
        diff = max(pair_differences.values()) if pair_differences else None

        # With three sensors, use majority agreement when two sensors agree
        # and the third diverges. Do not claim which sensor is faulty solely
        # from disagreement; preserve uncertainty unless other evidence exists.
        if len(usable_sensors) >= 2:
            if disagreement_detected:
                penalty = min(
                    40.0,
                    15.0 + (diff - self.max_agreement_diff_c) * 10.0,
                )
                reason = (
                    f"Usable sensors disagree: maximum pairwise delta {diff:.2f}C "
                    f"exceeds threshold {self.max_agreement_diff_c:.2f}C"
                )
                checks.append(
                    DiagnosticCheck(
                        name="sensor_agreement",
                        passed=False,
                        penalty=penalty,
                        reason=reason,
                        metrics=pair_differences,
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
                        reason=(
                            f"{len(usable_sensors)} usable sensors agree within "
                            f"{self.max_agreement_diff_c:.2f}C"
                        ),
                        metrics=pair_differences,
                    )
                )
        else:
            checks.append(
                DiagnosticCheck(
                    name="sensor_agreement",
                    passed=False,
                    penalty=15.0,
                    reason="Sensor agreement cannot be evaluated: fewer than two usable sensors",
                    metrics=pair_differences,
                )
            )
            total_penalty += 15.0

        # 6. Flatline Detection (Multi-Sensor vs. Natural Equilibrium)
        # -------------------------------------------------------------
        flatline_s1 = False
        flatline_s2 = False
        flatline_s3 = False
        flatline_sensors = set()

        history_window = list(node_state.history)[-(self.flatline_window_size - 1):]
        current_timestamp = received_timestamp
        first_ts = history_window[0].timestamp if history_window else current_timestamp
        window_duration = current_timestamp - first_ts

        if (
            len(history_window) + 1 >= self.flatline_window_size
            and window_duration >= self.min_flatline_duration_s
        ):
            window_values = {}

            for sensor_index, current_value in (
                (1, s1_num if s1_usable else None),
                (2, s2_num if s2_usable else None),
                (3, s3_num if has_sensor_3 and s3_usable else None),
            ):
                if current_value is None:
                    continue

                previous_values = [
                    getattr(sample, f"s{sensor_index}")
                    for sample in history_window
                    if getattr(sample, f"s{sensor_index}") is not None
                ]
                values = previous_values + [current_value]

                if len(values) >= self.flatline_window_size:
                    window_values[sensor_index] = values

            spans = {
                index: max(values) - min(values)
                for index, values in window_values.items()
            }
            constant_sensors = {
                index for index, values in window_values.items()
                if len(set(values)) == 1
            }

            # A sensor is considered frozen only when another available sensor
            # shows meaningful variation; steady equilibrium alone is not a fault.
            varying_sensors = {
                index for index, span in spans.items() if span > 0.15
            }
            steady_sensors = {
                index for index, span in spans.items() if span <= 0.15
            }

            for sensor_index in sorted(constant_sensors):
                # When multiple sensors remain steady and in mutual agreement,
                # they corroborate each other's steady reading. Constant agreement is
                # evidence of concordance, not proof of individual sensor health;
                # disagreement with a varying sensor will be assessed under sensor agreement.
                corroborated_constant = any(
                    other != sensor_index
                    and other in steady_sensors
                    and abs(window_values[sensor_index][-1] - window_values[other][-1]) <= self.max_agreement_diff_c
                    for other in steady_sensors
                )
                if corroborated_constant:
                    continue

                if any(other != sensor_index for other in varying_sensors):
                    flatline_sensors.add(sensor_index)
                    sensor_fault_detected = True
                    reason = (
                        f"Sensor {sensor_index} appears frozen at "
                        f"{window_values[sensor_index][-1]}C for "
                        f"{window_duration:.1f}s while another sensor varies"
                    )
                    reasons.append(reason)
                    checks.append(
                        DiagnosticCheck(
                            name=f"flatline_sensor_{sensor_index}",
                            passed=False,
                            penalty=30.0,
                            reason=reason,
                            metrics={
                                "sensor_index": sensor_index,
                                "sensor_span_c": round(spans[sensor_index], 4),
                                "window_duration_s": round(window_duration, 2),
                            },
                        )
                    )
                    total_penalty += 30.0

            flatline_s1 = 1 in flatline_sensors
            flatline_s2 = 2 in flatline_sensors
            flatline_s3 = 3 in flatline_sensors

            if not flatline_sensors:
                steady_count = len(constant_sensors)
                if steady_count == len(window_values) and steady_count > 0:
                    equilibrium_reason = (
                        f"Steady thermal equilibrium: {steady_count} available "
                        f"sensor(s) steady over {window_duration:.1f}s"
                    )
                else:
                    equilibrium_reason = "Thermal variance nominal; no frozen sensor detected"

                checks.append(
                    DiagnosticCheck(
                        name="flatline_check",
                        passed=True,
                        penalty=0.0,
                        reason=equilibrium_reason,
                        metrics={f"sensor_{i}_span_c": round(span, 4) for i, span in spans.items()},
                    )
                )
        else:
            checks.append(
                DiagnosticCheck(
                    name="flatline_check",
                    passed=True,
                    penalty=0.0,
                    reason="Insufficient sample history or elapsed time for flatline detection",
                )
            )

        # -------------------------------------------------------------

        # 7. Rate of Change & Sudden Spikes (Multi-Sensor Event vs Fault)
        # -------------------------------------------------------------
        sensor_deltas = {}
        sensor_rocs = {}
        sensor_spiked = {1: False, 2: False, 3: False}
        s1_delta = s2_delta = s3_delta = None
        s1_roc = s2_roc = s3_roc = None
        s1_spiked = s2_spiked = s3_spiked = False
        dt = None

        if node_state.history and not reboot_detected:
            prev = node_state.history[-1]
            dt = max(received_timestamp - prev.timestamp, 0.1)

            current_values = {
                1: s1_num if s1_usable else None,
                2: s2_num if s2_usable else None,
                3: s3_num if has_sensor_3 and s3_usable else None,
            }

            for sensor_index, current_value in current_values.items():
                previous_value = getattr(prev, f"s{sensor_index}")
                if current_value is None or previous_value is None:
                    continue

                delta = current_value - previous_value
                roc = abs(delta) / dt
                sensor_deltas[sensor_index] = delta
                sensor_rocs[sensor_index] = roc
                sensor_spiked[sensor_index] = (
                    roc > self.max_rate_of_change_c_per_s
                )
                metrics[f"sensor_{sensor_index}_rate_c_s"] = round(roc, 3)
                metrics[f"sensor_{sensor_index}_delta_c"] = round(delta, 3)

            s1_delta, s2_delta, s3_delta = (
                sensor_deltas.get(1),
                sensor_deltas.get(2),
                sensor_deltas.get(3),
            )
            s1_roc, s2_roc, s3_roc = (
                sensor_rocs.get(1),
                sensor_rocs.get(2),
                sensor_rocs.get(3),
            )
            s1_spiked, s2_spiked, s3_spiked = (
                sensor_spiked[1], sensor_spiked[2], sensor_spiked[3]
            )

        rate_of_change_check_passed = True
        rate_reason = "Temperature rates of change within expected thermal inertia bounds"

        spiking_indices = [
            index for index, spiked in sensor_spiked.items()
            if spiked and index in sensor_deltas
        ]

        if spiking_indices:
            spike_deltas = [sensor_deltas[index] for index in spiking_indices]
            same_direction = (
                all(delta > 0 for delta in spike_deltas)
                or all(delta < 0 for delta in spike_deltas)
            )
            magnitude_concordant = (
                max(spike_deltas) - min(spike_deltas)
                <= self.max_agreement_diff_c
            ) if len(spike_deltas) >= 2 else False

            if len(spiking_indices) >= 2 and same_direction and magnitude_concordant:
                rate_reason = (
                    "Multiple sensors corroborate a rapid temperature change: "
                    + ", ".join(
                        f"S{index} {sensor_deltas[index]:+.2f}C"
                        for index in spiking_indices
                    )
                    + f" over {dt:.1f}s"
                )
            elif len(spiking_indices) == 1:
                index = spiking_indices[0]
                rate_reason = (
                    f"Sensor {index} spiked rapidly "
                    f"({sensor_deltas[index]:+.2f}C); corroboration is insufficient"
                )
                rate_of_change_check_passed = False
                sensor_fault_detected = True
            else:
                rate_reason = (
                    "Rapid changes are not directionally or quantitatively concordant "
                    "across sensors"
                )
                rate_of_change_check_passed = False

            if not rate_of_change_check_passed:
                total_penalty += 35.0
                reasons.append(rate_reason)

            checks.append(
                DiagnosticCheck(
                    name="rate_of_change",
                    passed=rate_of_change_check_passed,
                    penalty=0.0 if rate_of_change_check_passed else 35.0,
                    reason=rate_reason,
                    metrics={
                        "sensor_deltas_c": {
                            str(index): round(delta, 3)
                            for index, delta in sensor_deltas.items()
                        },
                        "spiking_sensors": spiking_indices,
                        "dt_s": dt,
                    },
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="rate_of_change",
                    passed=True,
                    penalty=0.0,
                    reason=rate_reason,
                    metrics={
                        "sensor_rates_c_s": {
                            str(index): round(rate, 3)
                            for index, rate in sensor_rocs.items()
                        },
                        "dt_s": dt,
                    },
                )
            )

        # -------------------------------------------------------------

        # 8. Compute Rule-Based Reliability Score (Heuristic)
        # -------------------------------------------------------------
        final_score = max(0.0, min(100.0, 100.0 - total_penalty))

        # -------------------------------------------------------------
        # 9. Evidence-Based Decision Logic (Multi-Sensor)
        # -------------------------------------------------------------
        decision: Decision
        primary_reason: str

        event_indices = [
            index for index, spiked in sensor_spiked.items()
            if spiked and index in sensor_deltas and index in usable_sensors
        ]
        event_deltas = [sensor_deltas[index] for index in event_indices]

        event_same_direction = (
            len(event_deltas) >= 2
            and (
                all(delta > 0 for delta in event_deltas)
                or all(delta < 0 for delta in event_deltas)
            )
        )
        event_magnitude_concordant = (
            len(event_deltas) >= 2
            and max(event_deltas) - min(event_deltas)
            <= self.max_agreement_diff_c
        )
        event_sensor_values = [
            usable_sensors[index] for index in event_indices
        ]
        event_post_jump_agreement = (
            len(event_sensor_values) >= 2
            and max(event_sensor_values) - min(event_sensor_values)
            <= self.max_agreement_diff_c
        )
        contiguous = (
            not missing_data_detected
            and not stale_detected
            and not reboot_detected
        )

        real_event_confirmed = (
            len(event_indices) >= 2
            and event_same_direction
            and event_magnitude_concordant
            and event_post_jump_agreement
            and contiguous
            and not sensor_fault_detected
        )

        if real_event_confirmed:
            decision = Decision.REAL_EVENT
            primary_reason = (
                "Real thermal event confirmed by corroborating sensors: "
                + ", ".join(
                    f"S{index} {sensor_deltas[index]:+.2f}C"
                    for index in event_indices
                )
            )
        elif (
            disagreement_detected
            and len(event_indices) == 1
            and abs(sensor_deltas[event_indices[0]]) < 10.0
            and not flatline_sensors
        ):
            decision = Decision.UNCERTAIN
            primary_reason = (
                "Uncertain: an isolated rapid sensor change coincides with "
                "cross-sensor disagreement; the available evidence does not "
                "reliably distinguish a sensor fault from a real localized or "
                "lagged thermal response"
            )
        elif sensor_fault_detected:
            decision = Decision.SENSOR_FAULT
            if flatline_sensors:
                primary_reason = (
                    "Sensor fault: sensor(s) "
                    + ", ".join(str(index) for index in sorted(flatline_sensors))
                    + " appear frozen while another sensor varies"
                )
            elif len(event_indices) == 1:
                index = event_indices[0]
                primary_reason = (
                    f"Sensor fault: sensor {index} registered an isolated rapid "
                    "change without sufficient corroboration"
                )
            else:
                unusable = [
                    index for index, usable in (
                        (1, s1_usable), (2, s2_usable),
                        (3, s3_usable if has_sensor_3 else True),
                    ) if not usable
                ]
                primary_reason = (
                    "Sensor fault: unusable sensor(s) "
                    + ", ".join(str(index) for index in unusable)
                    if unusable
                    else "Sensor fault: physical or consistency checks detected an anomaly"
                )
        elif disagreement_detected:
            decision = Decision.UNCERTAIN
            if not has_sensor_3:
                primary_reason = (
                    f"Uncertain: dual sensors disagree by {diff:.2f}C without ground-truth attribution"
                )
            else:
                primary_reason = (
                    f"Uncertain: maximum pairwise sensor difference {diff:.2f}C "
                    "exceeds the agreement threshold; the faulty sensor cannot be "
                    "identified from disagreement alone"
                )
        elif missing_data_detected or stale_detected or reboot_detected:
            decision = Decision.UNCERTAIN
            primary_reason = (
                "Uncertain: telemetry continuity interrupted (packet loss, staleness, or node reboot)"
            )
        elif len(usable_sensors) < 2:
            decision = Decision.UNCERTAIN
            primary_reason = (
                "Uncertain: fewer than two usable sensors; cross-sensor corroboration unavailable"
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
            s3=s3_num if has_sensor_3 else None,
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

"""TRUSTLOOP Temporal Intelligence Engine.

Performs modular temporal analysis over validated telemetry and rolling feature windows:
1. EWMA (Exponentially Weighted Moving Average):
   - Computes smoothed baselines, smoothed inter-sensor differentials, and residual tracking errors.
2. CUSUM (Cumulative Sum Control Chart):
   - Detects persistent, small unilateral sensor deviations before gross threshold trips.
3. Change-Point Detection (Windowed Mean-Shift):
   - Identifies abrupt transitions and distinguishes multi-sensor concordant physical shifts
     from isolated sensor hardware jumps.
4. Temporal Persistence and Recovery Tracking:
   - Tracks acute spikes, tests for baseline recovery within 1-2 steps, and counts intermittent
     spike recurrence over sliding windows.
5. Sensor-Specific Rolling Variance and Flatline Persistence:
   - Tracks sample variance over sliding history; identifies zero-variance ADC register lockup
     (flatline) even at benign plausible temperatures.

Supports both 2-sensor and 3-sensor telemetry payloads.
Degrades safely on missing sensors, short histories, or invalid data.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import logging
import math
from typing import Any, Deque, Dict, List, Optional, Tuple

logger = logging.getLogger("trustloop.temporal")

# Physical constants for DS18B20 digital thermometer
DS18B20_QUANTIZATION_C = 0.0625  # 12-bit DS18B20 resolution
NOMINAL_SAMPLING_INTERVAL_S = 2.0


@dataclass
class SensorTemporalMetrics:
    """Temporal indicators for an individual sensor."""

    sensor_id: str  # "sensor_1", "sensor_2", "sensor_3"
    current_temp: Optional[float]
    ewma_temp: Optional[float]
    ewma_residual: Optional[float]
    cusum_high: float
    cusum_low: float
    cusum_alarm: bool
    rolling_variance: Optional[float]
    flatline_steps: int
    flatline_detected: bool
    recent_spikes_count: int
    last_spike_recovered: bool
    consecutive_healthy_steps: int = 0
    transient_recovering: bool = False
    clearance_duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TemporalAssessment:
    """Consolidated temporal intelligence assessment for a telemetry message."""

    node_id: str
    status: str  # "INITIALIZING", "OPTIMAL", "WARNING", "DEGRADED"
    sample_count: int
    window_duration_s: float
    sensors: Dict[str, SensorTemporalMetrics]
    concordant_change_point: bool
    drift_detected: bool
    drift_sensors: List[str]
    flatline_detected: bool
    flatline_sensors: List[str]
    intermittent_spikes_detected: bool
    intermittent_sensors: List[str]
    reasons: List[str]
    diagnostics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        res = asdict(self)
        res["sensors"] = {k: v.to_dict() for k, v in self.sensors.items()}
        return res


class SensorTemporalTracker:
    """Tracks temporal time-series statistics for a single sensor channel."""

    def __init__(
        self,
        sensor_id: str,
        ewma_alpha: float = 0.20,
        cusum_k: float = 0.75,
        cusum_h: float = 4.0,
        cusum_sigma: float = 0.10,
        variance_window: int = 10,
        flatline_variance_threshold: float = 1e-6,
        flatline_min_steps: int = 8,
        spike_rate_threshold_c_s: float = 0.35,
    ):
        self.sensor_id = sensor_id
        self.ewma_alpha = ewma_alpha
        self.cusum_k = cusum_k
        self.cusum_h = cusum_h
        self.cusum_sigma = cusum_sigma
        self.variance_window = variance_window
        self.flatline_variance_threshold = flatline_variance_threshold
        self.flatline_min_steps = flatline_min_steps
        self.spike_rate_threshold_c_s = spike_rate_threshold_c_s

        # Rolling state
        self.history: Deque[Tuple[float, float]] = deque(maxlen=30)  # (timestamp, temp)
        self.ewma: Optional[float] = None
        self.baseline_offset: Optional[float] = None
        self.offset_samples: List[float] = []
        self.cusum_pos: float = 0.0
        self.cusum_neg: float = 0.0
        self.consecutive_flatline_steps: int = 0
        self.spike_timestamps: Deque[float] = deque(maxlen=20)
        self.pending_spike_check: Optional[Tuple[float, float]] = None  # (pre_spike_temp, spike_temp)
        self.last_spike_recovered: bool = False

        # Step 3.3 Transient clearance & consecutive healthy tracking
        self.consecutive_healthy_steps: int = 0
        self.transient_recovery_threshold: int = 2
        self.is_transient_recovering: bool = False
        self.transient_start_ts: Optional[float] = None
        self.transient_clearance_duration_s: float = 0.0

    def update(
        self,
        temp: Optional[float],
        timestamp: float,
        peer_consensus_temp: Optional[float] = None,
    ) -> SensorTemporalMetrics:
        """Update tracker with a new reading and compute indicators."""
        if temp is None or not math.isfinite(temp):
            return SensorTemporalMetrics(
                sensor_id=self.sensor_id,
                current_temp=None,
                ewma_temp=self.ewma,
                ewma_residual=None,
                cusum_high=self.cusum_pos,
                cusum_low=self.cusum_neg,
                cusum_alarm=False,
                rolling_variance=None,
                flatline_steps=self.consecutive_flatline_steps,
                flatline_detected=False,
                recent_spikes_count=len(self.spike_timestamps),
                last_spike_recovered=self.last_spike_recovered,
            )

        # 1. Check recovery of any previous pending spike
        is_recovery_step = False
        if self.pending_spike_check is not None:
            pre_temp, spike_val = self.pending_spike_check
            # If current temp returned close to pre_temp (within 0.35°C), spike was transient & recovered
            if abs(temp - pre_temp) <= 0.35 and abs(spike_val - pre_temp) > 0.30:
                self.last_spike_recovered = True
                self.is_transient_recovering = True
                is_recovery_step = True
            else:
                self.last_spike_recovered = False
            self.pending_spike_check = None

        # 2. Check for acute single-step spike (skip if returning to baseline from a transient spike)
        rate = 0.0
        if len(self.history) > 0 and not is_recovery_step:
            last_ts, last_temp = self.history[-1]
            dt = max(timestamp - last_ts, 0.1)
            rate = abs(temp - last_temp) / dt
            if rate >= self.spike_rate_threshold_c_s:
                self.spike_timestamps.append(timestamp)
                self.pending_spike_check = (last_temp, temp)
                self.transient_start_ts = timestamp
                self.consecutive_healthy_steps = 0
                self.is_transient_recovering = False

        # Clean old spikes outside a 40-second window
        while self.spike_timestamps and (timestamp - self.spike_timestamps[0] > 40.0):
            self.spike_timestamps.popleft()

        # Append to rolling history
        self.history.append((timestamp, temp))

        # 3. Update EWMA
        if self.ewma is None:
            self.ewma = temp
            ewma_residual = 0.0
        else:
            self.ewma = self.ewma_alpha * temp + (1.0 - self.ewma_alpha) * self.ewma
            ewma_residual = temp - self.ewma

        # 4. Update CUSUM against peer consensus baseline with static offset compensation
        ref_baseline = peer_consensus_temp if peer_consensus_temp is not None else self.ewma
        raw_diff = temp - ref_baseline

        if len(self.offset_samples) < 5:
            self.offset_samples.append(raw_diff)
            self.baseline_offset = sum(self.offset_samples) / len(self.offset_samples)

        active_offset = self.baseline_offset if self.baseline_offset is not None else 0.0
        dyn_residual = raw_diff - active_offset

        # Check concordance with peer consensus and rate stability
        is_concordant = (abs(dyn_residual) <= 0.35)
        is_rate_stable = (rate < 0.15) if (len(self.history) > 1 and not is_recovery_step) else False

        if is_concordant and is_rate_stable and not is_recovery_step:
            self.consecutive_healthy_steps += 1
        elif is_concordant and is_recovery_step:
            self.consecutive_healthy_steps = 1
        else:
            self.consecutive_healthy_steps = 0

        # Normalize dynamic drift residual by sensor noise sigma (0.10°C)
        deviation = dyn_residual / self.cusum_sigma

        # When a transient spike has recovered and the sensor has maintained
        # stable, concordant operation for >= transient_recovery_threshold:
        # Clear the transient spike deviation from CUSUM to avoid false drift alarm!
        if self.last_spike_recovered and self.consecutive_healthy_steps >= self.transient_recovery_threshold:
            self.cusum_pos = 0.0
            self.cusum_neg = 0.0
            self.ewma = temp
            self.is_transient_recovering = False
            if self.transient_start_ts is not None:
                self.transient_clearance_duration_s = max(0.0, timestamp - self.transient_start_ts)
                self.transient_start_ts = None
        else:
            self.cusum_pos = max(0.0, self.cusum_pos + (deviation - self.cusum_k))
            self.cusum_neg = max(0.0, self.cusum_neg - (deviation + self.cusum_k))

        cusum_alarm = (self.cusum_pos > self.cusum_h) or (self.cusum_neg > self.cusum_h)

        # 5. Compute Rolling Sample Variance & Flatline
        recent_temps = [t for _, t in list(self.history)[-self.variance_window:]]
        if len(recent_temps) >= 4:
            n = len(recent_temps)
            mean_val = sum(recent_temps) / n
            var_val = sum((x - mean_val) ** 2 for x in recent_temps) / (n - 1)
        else:
            var_val = None

        # Flatline detection: variance is below numerical threshold for at least flatline_min_steps
        flatline_detected = False
        if var_val is not None and var_val <= self.flatline_variance_threshold and len(recent_temps) >= self.flatline_min_steps:
            self.consecutive_flatline_steps = len(recent_temps)
            flatline_detected = True
        else:
            self.consecutive_flatline_steps = 0

        return SensorTemporalMetrics(
            sensor_id=self.sensor_id,
            current_temp=round(temp, 4),
            ewma_temp=round(self.ewma, 4) if self.ewma is not None else None,
            ewma_residual=round(ewma_residual, 4) if ewma_residual is not None else None,
            cusum_high=round(self.cusum_pos, 3),
            cusum_low=round(self.cusum_neg, 3),
            cusum_alarm=cusum_alarm,
            rolling_variance=round(var_val, 6) if var_val is not None else None,
            flatline_steps=self.consecutive_flatline_steps,
            flatline_detected=flatline_detected,
            recent_spikes_count=len(self.spike_timestamps),
            last_spike_recovered=self.last_spike_recovered,
            consecutive_healthy_steps=self.consecutive_healthy_steps,
            transient_recovering=self.is_transient_recovering,
            clearance_duration_s=round(self.transient_clearance_duration_s, 3),
        )

    def reset(self) -> None:
        """Reset internal state on sequence disconnect or manual reboot."""
        self.history.clear()
        self.ewma = None
        self.baseline_offset = None
        self.offset_samples.clear()
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        self.consecutive_flatline_steps = 0
        self.spike_timestamps.clear()
        self.pending_spike_check = None
        self.last_spike_recovered = False


class NodeTemporalState:
    """Maintains multi-sensor temporal tracking for a specific device node."""

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.sensors: Dict[str, SensorTemporalTracker] = {
            "sensor_1": SensorTemporalTracker("sensor_1"),
            "sensor_2": SensorTemporalTracker("sensor_2"),
            "sensor_3": SensorTemporalTracker("sensor_3"),
        }
        self.sample_count: int = 0
        self.first_timestamp: Optional[float] = None
        self.last_timestamp: Optional[float] = None

        # Historical window of multi-sensor means for change-point detection
        self.mean_history: Deque[Tuple[float, float]] = deque(maxlen=20)  # (timestamp, consensus_mean)

    def evaluate(self, payload: Dict[str, Any], received_timestamp: Optional[float] = None) -> TemporalAssessment:
        ts = received_timestamp or payload.get("timestamp") or 0.0
        if self.first_timestamp is None:
            self.first_timestamp = ts
        self.last_timestamp = ts
        self.sample_count += 1
        window_duration = max(0.0, ts - self.first_timestamp)

        # Extract available valid temperatures
        active_temps: Dict[str, float] = {}
        for i in (1, 2, 3):
            s_name = f"sensor_{i}"
            val_flag = payload.get(f"{s_name}_valid")
            temp = payload.get(f"{s_name}_c")
            if val_flag is not False and isinstance(temp, (int, float)) and math.isfinite(temp):
                if -55.0 <= temp <= 125.0 and temp != -127.0 and temp != 85.0:
                    active_temps[s_name] = float(temp)

        # Compute consensus peer baseline (median of active sensors for robust spike rejection)
        if len(active_temps) >= 3:
            sorted_vals = sorted(active_temps.values())
            consensus_temp = sorted_vals[len(sorted_vals) // 2]
        elif active_temps:
            consensus_temp = sum(active_temps.values()) / len(active_temps)
        else:
            consensus_temp = None

        # Update per-sensor trackers
        sensor_metrics: Dict[str, SensorTemporalMetrics] = {}
        for s_name, tracker in self.sensors.items():
            curr_temp = active_temps.get(s_name)
            metrics = tracker.update(curr_temp, ts, peer_consensus_temp=consensus_temp)
            sensor_metrics[s_name] = metrics

        # -------------------------------------------------------------
        # Change-Point Detection (Windowed Concordant Shift)
        # -------------------------------------------------------------
        concordant_change_point = False
        if consensus_temp is not None:
            self.mean_history.append((ts, consensus_temp))
            if len(self.mean_history) >= 8 and len(active_temps) >= 2:
                # Compare recent 3 steps with preceding 5 steps
                recent = [m for _, m in list(self.mean_history)[-3:]]
                baseline = [m for _, m in list(self.mean_history)[-8:-3]]
                mean_recent = sum(recent) / len(recent)
                mean_base = sum(baseline) / len(baseline)
                shift = mean_recent - mean_base

                # Check if all active sensors moved in the same direction by at least 0.5°C
                if abs(shift) >= 0.50:
                    all_concordant = True
                    for s_name in active_temps:
                        s_hist = [t for _, t in list(self.sensors[s_name].history)[-3:]]
                        s_base = [t for _, t in list(self.sensors[s_name].history)[-8:-3]]
                        if s_hist and s_base:
                            s_shift = (sum(s_hist) / len(s_hist)) - (sum(s_base) / len(s_base))
                            if (s_shift * shift) <= 0 or abs(s_shift) < 0.30:
                                all_concordant = False
                                break
                    concordant_change_point = all_concordant

        # -------------------------------------------------------------
        # Synthesize Diagnoses and Warnings
        # -------------------------------------------------------------
        drift_sensors = [s for s, m in sensor_metrics.items() if m.cusum_alarm]
        flatline_sensors = [s for s, m in sensor_metrics.items() if m.flatline_detected]
        intermittent_sensors = [s for s, m in sensor_metrics.items() if m.recent_spikes_count >= 2]

        reasons: List[str] = []
        if flatline_sensors:
            reasons.append(f"Temporal flatline confirmed: zero sample variance on {', '.join(flatline_sensors)}")
        if drift_sensors:
            reasons.append(f"Temporal drift confirmed via CUSUM accumulation on {', '.join(drift_sensors)}")
        if intermittent_sensors:
            reasons.append(f"Intermittent spike recurrence detected on {', '.join(intermittent_sensors)}")
        if concordant_change_point:
            reasons.append("Concordant multi-sensor change-point detected (real physical transition)")

        # Determine overall status
        if self.sample_count < 5:
            status = "INITIALIZING"
        elif flatline_sensors or drift_sensors:
            status = "WARNING"
        elif intermittent_sensors:
            status = "DEGRADED"
        else:
            status = "OPTIMAL"

        diagnostics: Dict[str, Any] = {
            "active_sensor_count": len(active_temps),
            "consensus_temp": round(consensus_temp, 3) if consensus_temp is not None else None,
            "sample_count": self.sample_count,
            "window_duration_s": round(window_duration, 2),
            "drift_sensors": drift_sensors,
            "flatline_sensors": flatline_sensors,
            "intermittent_sensors": intermittent_sensors,
            "concordant_change_point": concordant_change_point,
            "recovering_sensors": [s for s, m in sensor_metrics.items() if m.transient_recovering],
            "healthy_steps": {s: m.consecutive_healthy_steps for s, m in sensor_metrics.items()},
        }

        return TemporalAssessment(
            node_id=self.node_id,
            status=status,
            sample_count=self.sample_count,
            window_duration_s=window_duration,
            sensors=sensor_metrics,
            concordant_change_point=concordant_change_point,
            drift_detected=len(drift_sensors) > 0,
            drift_sensors=drift_sensors,
            flatline_detected=len(flatline_sensors) > 0,
            flatline_sensors=flatline_sensors,
            intermittent_spikes_detected=len(intermittent_sensors) > 0,
            intermittent_sensors=intermittent_sensors,
            reasons=reasons,
            diagnostics=diagnostics,
        )

    def reset(self) -> None:
        for tracker in self.sensors.values():
            tracker.reset()
        self.sample_count = 0
        self.first_timestamp = None
        self.last_timestamp = None
        self.mean_history.clear()


class TemporalIntelligenceEngine:
    """Manages temporal state across nodes with singleton accessibility."""

    _instance: Optional[TemporalIntelligenceEngine] = None

    def __init__(self):
        self.nodes: Dict[str, NodeTemporalState] = {}

    @classmethod
    def get_instance(cls) -> TemporalIntelligenceEngine:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def evaluate(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
    ) -> TemporalAssessment:
        node_id = str(payload.get("node_id") or "default_node")
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeTemporalState(node_id)
        return self.nodes[node_id].evaluate(payload, received_timestamp=received_timestamp)

    def reset_node(self, node_id: str) -> None:
        if node_id in self.nodes:
            self.nodes[node_id].reset()

    def reset_all(self) -> None:
        self.nodes.clear()

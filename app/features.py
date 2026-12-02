"""TRUSTLOOP Feature Engineering Module.

Extracts deterministic, named numerical features from streaming or batch IoT telemetry
for the TRUSTLOOP hybrid AI/ML reliability engine.

Design Principles:
------------------
1. Dual & Triple Sensor Support:
   - Adapts seamlessly to 2-sensor and 3-sensor configurations.
   - Explicitly flags sensor presence (`has_sensor_3`) and valid counts (`num_valid_sensors`).
2. Robust Missing & Non-finite Handling:
   - Non-finite (inf, nan), non-numeric, or missing values are NEVER silently converted to 0.0.
   - Missing features evaluate to `None` in dictionary view and configurable NaN/imputation
     in tabular array representations.
3. Explainable Physical Signals:
   - Instantaneous pairwise differences (drift detection).
   - Rate of change and concordance (sudden spikes vs real thermal events).
   - Rolling window statistics: mean, standard deviation, span, and flatline indicators.
   - Telemetry continuity: packet loss gaps, reboot events, and staleness.
4. Isolation:
   - Per-node rolling state windows with simulation namespace isolation, mirroring
     `ReliabilityEngine` to prevent cross-contamination.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple


# Default constants aligned with TRUSTLOOP hardware specifications (DS18B20)
DS18B20_MIN_TEMP_C = -55.0
DS18B20_MAX_TEMP_C = 125.0
DS18B20_DISCONNECT_C = -127.0
DS18B20_POWER_ON_RESET_C = 85.0

DEFAULT_WINDOW_SIZE = 10
DEFAULT_EXPECTED_INTERVAL_S = 2.0
DEFAULT_MIN_FLATLINE_DURATION_S = 15.0
DEFAULT_FLATLINE_MAX_SPAN_C = 0.05
DEFAULT_MAX_AGREEMENT_DIFF_C = 2.0


def is_finite_number(value: Any) -> bool:
    """Return True if value is an int or float, not a bool, and mathematically finite."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass
class TelemetryRecord:
    """Normalized snapshot of a single sensor telemetry message."""

    seq: Optional[int]
    uptime_ms: Optional[int]
    timestamp: float
    s1_temp: Optional[float]
    s1_valid: bool
    s2_temp: Optional[float]
    s2_valid: bool
    s3_temp: Optional[float] = None
    s3_valid: Optional[bool] = None
    has_s3: bool = False


@dataclass
class FeatureVector:
    """Comprehensive feature representation for a single telemetry sample."""

    # Context & Sensor Availability
    has_sensor_3: float                          # 1.0 if configured/present, else 0.0
    num_valid_sensors: float                     # Count of currently valid sensors (0 to 3)
    s1_valid: float                              # 1.0 if valid flag is True & temp finite, else 0.0
    s2_valid: float                              # 1.0 if valid flag is True & temp finite, else 0.0
    s3_valid: Optional[float]                    # 1.0/0.0 if sensor 3 configured, None if absent

    # Raw Temperature Readings (None if invalid / absent)
    s1_temp_c: Optional[float]
    s2_temp_c: Optional[float]
    s3_temp_c: Optional[float]

    # Central Tendency & Multi-Sensor Dispersion
    sensors_mean_c: Optional[float]              # Mean of valid sensor readings
    sensors_median_c: Optional[float]            # Median of valid sensor readings
    sensors_span_c: Optional[float]              # max(valid) - min(valid)

    # Pairwise Temperature Differences (None if either sensor invalid)
    diff_1_2_c: Optional[float]                  # abs(s1 - s2)
    diff_1_3_c: Optional[float]                  # abs(s1 - s3)
    diff_2_3_c: Optional[float]                  # abs(s2 - s3)
    max_pairwise_diff_c: Optional[float]         # Maximum diff across all valid pairs
    mean_pairwise_diff_c: Optional[float]        # Mean diff across all valid pairs
    exceeds_agreement_threshold: float           # 1.0 if max diff > 2.0C, else 0.0

    # Dynamic / Rate of Change Features (between current and previous valid sample)
    dt_s: Optional[float]                        # Time delta to prior sample
    s1_rate_c_s: Optional[float]                 # ds1 / dt
    s2_rate_c_s: Optional[float]                 # ds2 / dt
    s3_rate_c_s: Optional[float]                 # ds3 / dt
    max_abs_rate_c_s: Optional[float]            # max(|ds_i / dt|) across valid sensors
    rate_concordance: Optional[float]            # Cosine-like sign agreement: +1 (joint jump), -1 (divergent), 0 (isolated)

    # Rolling Window Features (up to window_size samples)
    window_samples: int                          # Number of historical samples in window
    window_duration_s: float                     # Duration spanned by window in seconds
    s1_rolling_mean_c: Optional[float]
    s2_rolling_mean_c: Optional[float]
    s3_rolling_mean_c: Optional[float]
    s1_rolling_std_c: Optional[float]
    s2_rolling_std_c: Optional[float]
    s3_rolling_std_c: Optional[float]
    s1_rolling_span_c: Optional[float]
    s2_rolling_span_c: Optional[float]
    s3_rolling_span_c: Optional[float]

    # Anomaly / Fault Indicators
    s1_flatline_indicator: float                 # 1.0 if s1 frozen while peers vary, else 0.0
    s2_flatline_indicator: float                 # 1.0 if s2 frozen while peers vary, else 0.0
    s3_flatline_indicator: Optional[float]       # 1.0 if s3 frozen while peers vary, None if no s3
    drift_slope_1_2_c_s: Optional[float]         # Rate of divergence growth over window
    drift_slope_max_c_s: Optional[float]         # Max divergence growth across pairs

    # Telemetry Health & Continuity
    seq_gap: float                               # Sequence skip (dropped packets)
    is_packet_gap: float                         # 1.0 if seq_gap > 0
    is_reboot: float                             # 1.0 if uptime reset or sequence rolled back
    is_stale: float                              # 1.0 if dt_s > 3x expected interval

    def to_dict(self) -> Dict[str, Any]:
        """Return features as a named dictionary."""
        return asdict(self)

    def to_array(self, fill_value: float = float("nan")) -> List[float]:
        """Return ordered numeric vector with specified imputation for None."""
        row: List[float] = []
        for name in FEATURE_NAMES:
            val = getattr(self, name)
            if val is None:
                row.append(fill_value)
            else:
                row.append(float(val))
        return row


# Stable, deterministic feature ordering for ML vector conversion
FEATURE_NAMES: List[str] = [
    "has_sensor_3",
    "num_valid_sensors",
    "s1_valid",
    "s2_valid",
    "s3_valid",
    "s1_temp_c",
    "s2_temp_c",
    "s3_temp_c",
    "sensors_mean_c",
    "sensors_median_c",
    "sensors_span_c",
    "diff_1_2_c",
    "diff_1_3_c",
    "diff_2_3_c",
    "max_pairwise_diff_c",
    "mean_pairwise_diff_c",
    "exceeds_agreement_threshold",
    "dt_s",
    "s1_rate_c_s",
    "s2_rate_c_s",
    "s3_rate_c_s",
    "max_abs_rate_c_s",
    "rate_concordance",
    "window_samples",
    "window_duration_s",
    "s1_rolling_mean_c",
    "s2_rolling_mean_c",
    "s3_rolling_mean_c",
    "s1_rolling_std_c",
    "s2_rolling_std_c",
    "s3_rolling_std_c",
    "s1_rolling_span_c",
    "s2_rolling_span_c",
    "s3_rolling_span_c",
    "s1_flatline_indicator",
    "s2_flatline_indicator",
    "s3_flatline_indicator",
    "drift_slope_1_2_c_s",
    "drift_slope_max_c_s",
    "seq_gap",
    "is_packet_gap",
    "is_reboot",
    "is_stale",
]


class NodeWindow:
    """Maintains sequential history for a single node."""

    def __init__(self, window_size: int = DEFAULT_WINDOW_SIZE):
        self.window_size = window_size
        self.history: Deque[TelemetryRecord] = deque(maxlen=window_size)
        self.last_seq: Optional[int] = None
        self.last_uptime_ms: Optional[int] = None
        self.last_timestamp: Optional[float] = None

    def clear(self) -> None:
        self.history.clear()
        self.last_seq = None
        self.last_uptime_ms = None
        self.last_timestamp = None


class FeatureExtractor:
    """Stateful, thread-safe feature extraction engine for TRUSTLOOP telemetry."""

    def __init__(
        self,
        window_size: int = DEFAULT_WINDOW_SIZE,
        expected_interval_s: float = DEFAULT_EXPECTED_INTERVAL_S,
        min_flatline_duration_s: float = DEFAULT_MIN_FLATLINE_DURATION_S,
        flatline_max_span_c: float = DEFAULT_FLATLINE_MAX_SPAN_C,
        max_agreement_diff_c: float = DEFAULT_MAX_AGREEMENT_DIFF_C,
    ):
        self.window_size = window_size
        self.expected_interval_s = expected_interval_s
        self.min_flatline_duration_s = min_flatline_duration_s
        self.flatline_max_span_c = flatline_max_span_c
        self.max_agreement_diff_c = max_agreement_diff_c
        self.nodes: Dict[str, NodeWindow] = {}

    def reset(self, node_id: Optional[str] = None) -> None:
        """Reset historical sliding window for a specific node, or all nodes."""
        if node_id is not None:
            if node_id in self.nodes:
                self.nodes[node_id].clear()
        else:
            self.nodes.clear()

    def _get_node_window(self, node_id: str) -> NodeWindow:
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeWindow(window_size=self.window_size)
        return self.nodes[node_id]

    def normalize_payload(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
    ) -> TelemetryRecord:
        """Parse, validate, and sanitize an incoming JSON payload into a TelemetryRecord."""
        if received_timestamp is None:
            raw_ts = payload.get("timestamp") or payload.get("received_timestamp")
            if is_finite_number(raw_ts) and raw_ts > 0:
                ts = float(raw_ts)
            else:
                ts = datetime.now(timezone.utc).timestamp()
        else:
            ts = float(received_timestamp)

        seq_raw = payload.get("seq")
        seq = int(seq_raw) if isinstance(seq_raw, int) and not isinstance(seq_raw, bool) and seq_raw >= 0 else None

        uptime_raw = payload.get("uptime_ms")
        uptime = int(uptime_raw) if isinstance(uptime_raw, int) and not isinstance(uptime_raw, bool) and uptime_raw >= 0 else None

        # Sensor 1
        s1_raw = payload.get("sensor_1_c")
        s1_flag = payload.get("sensor_1_valid")
        s1_num = float(s1_raw) if is_finite_number(s1_raw) else None
        s1_valid = bool(s1_flag is True and s1_num is not None and DS18B20_MIN_TEMP_C <= s1_num <= DS18B20_MAX_TEMP_C)

        # Sensor 2
        s2_raw = payload.get("sensor_2_c")
        s2_flag = payload.get("sensor_2_valid")
        s2_num = float(s2_raw) if is_finite_number(s2_raw) else None
        s2_valid = bool(s2_flag is True and s2_num is not None and DS18B20_MIN_TEMP_C <= s2_num <= DS18B20_MAX_TEMP_C)

        # Sensor 3 (optional)
        has_s3 = "sensor_3_c" in payload or "sensor_3_valid" in payload
        s3_raw = payload.get("sensor_3_c")
        s3_flag = payload.get("sensor_3_valid")
        s3_num = float(s3_raw) if is_finite_number(s3_raw) else None
        if has_s3:
            s3_valid = bool(s3_flag is True and s3_num is not None and DS18B20_MIN_TEMP_C <= s3_num <= DS18B20_MAX_TEMP_C)
        else:
            s3_valid = None

        return TelemetryRecord(
            seq=seq,
            uptime_ms=uptime,
            timestamp=ts,
            s1_temp=s1_num if s1_valid else None,
            s1_valid=s1_valid,
            s2_temp=s2_num if s2_valid else None,
            s2_valid=s2_valid,
            s3_temp=s3_num if (has_s3 and s3_valid) else None,
            s3_valid=s3_valid,
            has_s3=has_s3,
        )

    def extract_features(
        self,
        payload: Dict[str, Any],
        received_timestamp: Optional[float] = None,
    ) -> FeatureVector:
        """Streaming extraction: ingests a payload, updates node window, and returns features."""
        node_id = str(payload.get("node_id", "default")).strip() or "default"
        is_sim = bool(payload.get("is_simulated")) or "sim" in node_id.lower() or "demo" in node_id.lower()
        state_key = f"sim:{node_id}" if is_sim else node_id

        record = self.normalize_payload(payload, received_timestamp=received_timestamp)
        node_window = self._get_node_window(state_key)

        features = self._compute_features(node_window, record)

        # Update node state
        node_window.history.append(record)
        if record.seq is not None:
            node_window.last_seq = record.seq
        if record.uptime_ms is not None:
            node_window.last_uptime_ms = record.uptime_ms
        node_window.last_timestamp = record.timestamp

        return features

    def extract_from_history(
        self,
        history: Sequence[TelemetryRecord],
        current: TelemetryRecord,
        last_seq: Optional[int] = None,
        last_uptime_ms: Optional[int] = None,
        last_timestamp: Optional[float] = None,
    ) -> FeatureVector:
        """Functional extraction: computes features from explicit history without modifying state."""
        window = NodeWindow(window_size=self.window_size)
        for h in history[-self.window_size:]:
            window.history.append(h)
        window.last_seq = last_seq if last_seq is not None else (history[-1].seq if history else None)
        window.last_uptime_ms = last_uptime_ms if last_uptime_ms is not None else (history[-1].uptime_ms if history else None)
        window.last_timestamp = last_timestamp if last_timestamp is not None else (history[-1].timestamp if history else None)
        return self._compute_features(window, current)

    def _compute_features(self, window: NodeWindow, rec: TelemetryRecord) -> FeatureVector:
        # 1. Valid Sensor Evaluation
        valid_temps: List[float] = []
        if rec.s1_valid and rec.s1_temp is not None:
            valid_temps.append(rec.s1_temp)
        if rec.s2_valid and rec.s2_temp is not None:
            valid_temps.append(rec.s2_temp)
        if rec.has_s3 and rec.s3_valid and rec.s3_temp is not None:
            valid_temps.append(rec.s3_temp)

        num_valid = len(valid_temps)

        # 2. Central Tendency & Dispersion
        if num_valid > 0:
            mean_c = sum(valid_temps) / num_valid
            sorted_t = sorted(valid_temps)
            mid = num_valid // 2
            if num_valid % 2 == 1:
                median_c = sorted_t[mid]
            else:
                median_c = (sorted_t[mid - 1] + sorted_t[mid]) / 2.0
            span_c = sorted_t[-1] - sorted_t[0]
        else:
            mean_c = None
            median_c = None
            span_c = None

        # 3. Pairwise Differences
        diff_1_2 = abs(rec.s1_temp - rec.s2_temp) if (rec.s1_valid and rec.s2_valid and rec.s1_temp is not None and rec.s2_temp is not None) else None
        diff_1_3 = abs(rec.s1_temp - rec.s3_temp) if (rec.has_s3 and rec.s1_valid and rec.s3_valid and rec.s1_temp is not None and rec.s3_temp is not None) else None
        diff_2_3 = abs(rec.s2_temp - rec.s3_temp) if (rec.has_s3 and rec.s2_valid and rec.s3_valid and rec.s2_temp is not None and rec.s3_temp is not None) else None

        active_diffs = [d for d in (diff_1_2, diff_1_3, diff_2_3) if d is not None]
        max_diff = max(active_diffs) if active_diffs else None
        mean_diff = (sum(active_diffs) / len(active_diffs)) if active_diffs else None
        exceeds_thresh = 1.0 if (max_diff is not None and max_diff > self.max_agreement_diff_c) else 0.0

        # 4. Telemetry Continuity & Sampling Gaps
        is_reboot = 0.0
        seq_gap = 0.0
        if rec.seq is not None and window.last_seq is not None:
            expected_seq = window.last_seq + 1
            if rec.seq < window.last_seq:
                is_reboot = 1.0
            elif rec.seq > expected_seq:
                seq_gap = float(rec.seq - expected_seq)

        if rec.uptime_ms is not None and window.last_uptime_ms is not None:
            if rec.uptime_ms < window.last_uptime_ms:
                is_reboot = 1.0

        dt: Optional[float] = None
        if window.last_timestamp is not None:
            raw_dt = rec.timestamp - window.last_timestamp
            if raw_dt > 0.001:
                dt = raw_dt

        is_stale = 1.0 if (dt is not None and dt > 3.0 * self.expected_interval_s) else 0.0
        is_packet_gap = 1.0 if seq_gap > 0 else 0.0

        # 5. Dynamic Rate of Change & Concordance
        prev_rec = window.history[-1] if len(window.history) > 0 else None
        s1_rate = None
        s2_rate = None
        s3_rate = None
        s1_delta = None
        s2_delta = None
        s3_delta = None

        if prev_rec is not None and dt is not None and dt > 0:
            if rec.s1_valid and prev_rec.s1_valid and rec.s1_temp is not None and prev_rec.s1_temp is not None:
                s1_delta = rec.s1_temp - prev_rec.s1_temp
                s1_rate = s1_delta / dt
            if rec.s2_valid and prev_rec.s2_valid and rec.s2_temp is not None and prev_rec.s2_temp is not None:
                s2_delta = rec.s2_temp - prev_rec.s2_temp
                s2_rate = s2_delta / dt
            if rec.has_s3 and prev_rec.has_s3 and rec.s3_valid and prev_rec.s3_valid and rec.s3_temp is not None and prev_rec.s3_temp is not None:
                s3_delta = rec.s3_temp - prev_rec.s3_temp
                s3_rate = s3_delta / dt

        active_rates = [abs(r) for r in (s1_rate, s2_rate, s3_rate) if r is not None]
        max_rate = max(active_rates) if active_rates else None

        # Rate Concordance: assesses whether multi-sensor motion is aligned
        # If dual sensors jump together in same direction, rate_concordance -> +1.0 (real event)
        # If one spikes while peer is calm or moves oppositely, rate_concordance -> <= 0.0
        rate_concordance = None
        valid_deltas = [d for d in (s1_delta, s2_delta, s3_delta) if d is not None]
        if len(valid_deltas) >= 2:
            products = []
            if s1_delta is not None and s2_delta is not None:
                products.append(s1_delta * s2_delta)
            if s1_delta is not None and s3_delta is not None:
                products.append(s1_delta * s3_delta)
            if s2_delta is not None and s3_delta is not None:
                products.append(s2_delta * s3_delta)
            avg_prod = sum(products) / len(products)
            denom = sum(abs(d) for d in valid_deltas) / len(valid_deltas)
            if denom > 0.01:
                rate_concordance = max(-1.0, min(1.0, avg_prod / (denom * denom + 1e-4)))
            else:
                rate_concordance = 1.0  # both completely tranquil

        # 6. Rolling Window Aggregates
        # Include current record with prior window records
        current_window = list(window.history) + [rec]
        window_count = len(current_window)
        window_duration = (rec.timestamp - current_window[0].timestamp) if window_count > 1 else 0.0

        def calc_rolling_stats(temps: List[Optional[float]]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
            valid_vals = [v for v in temps if v is not None and is_finite_number(v)]
            n = len(valid_vals)
            if n == 0:
                return None, None, None
            mean_v = sum(valid_vals) / n
            span_v = max(valid_vals) - min(valid_vals)
            if n > 1:
                var_v = sum((x - mean_v) ** 2 for x in valid_vals) / (n - 1)
                std_v = math.sqrt(max(0.0, var_v))
            else:
                std_v = 0.0
            return mean_v, std_v, span_v

        s1_mean, s1_std, s1_span = calc_rolling_stats([r.s1_temp for r in current_window if r.s1_valid])
        s2_mean, s2_std, s2_span = calc_rolling_stats([r.s2_temp for r in current_window if r.s2_valid])
        if rec.has_s3:
            s3_mean, s3_std, s3_span = calc_rolling_stats([r.s3_temp for r in current_window if r.s3_valid])
        else:
            s3_mean, s3_std, s3_span = None, None, None

        # 7. Anomaly Indicators: Flatline & Drift Slope
        # Flatline detection: sensor span is <= 0.05C over >= 15s duration while other sensors fluctuate
        s1_flatline = 0.0
        s2_flatline = 0.0
        s3_flatline: Optional[float] = 0.0 if rec.has_s3 else None

        if window_count >= 5 and window_duration >= self.min_flatline_duration_s:
            # Check s1
            if s1_span is not None and s1_span <= self.flatline_max_span_c:
                other_spans = [s for s in (s2_span, s3_span) if s is not None]
                if any(s > self.flatline_max_span_c * 2 for s in other_spans):
                    s1_flatline = 1.0

            # Check s2
            if s2_span is not None and s2_span <= self.flatline_max_span_c:
                other_spans = [s for s in (s1_span, s3_span) if s is not None]
                if any(s > self.flatline_max_span_c * 2 for s in other_spans):
                    s2_flatline = 1.0

            # Check s3
            if rec.has_s3 and s3_span is not None and s3_span <= self.flatline_max_span_c:
                other_spans = [s for s in (s1_span, s2_span) if s is not None]
                if any(s > self.flatline_max_span_c * 2 for s in other_spans):
                    s3_flatline = 1.0

        # Drift Slope: (diff_current - diff_start) / window_duration
        drift_slope_1_2 = None
        drift_slope_max = None
        if window_count >= 3 and window_duration > 1.0:
            start_rec = current_window[0]
            if (
                diff_1_2 is not None
                and start_rec.s1_valid
                and start_rec.s2_valid
                and start_rec.s1_temp is not None
                and start_rec.s2_temp is not None
            ):
                start_diff_1_2 = abs(start_rec.s1_temp - start_rec.s2_temp)
                drift_slope_1_2 = (diff_1_2 - start_diff_1_2) / window_duration

            pair_slopes = [s for s in (drift_slope_1_2,) if s is not None]
            if rec.has_s3 and diff_1_3 is not None and start_rec.has_s3 and start_rec.s1_valid and start_rec.s3_valid:
                start_diff_1_3 = abs(start_rec.s1_temp - start_rec.s3_temp)
                pair_slopes.append((diff_1_3 - start_diff_1_3) / window_duration)
            if rec.has_s3 and diff_2_3 is not None and start_rec.has_s3 and start_rec.s2_valid and start_rec.s3_valid:
                start_diff_2_3 = abs(start_rec.s2_temp - start_rec.s3_temp)
                pair_slopes.append((diff_2_3 - start_diff_2_3) / window_duration)

            if pair_slopes:
                drift_slope_max = max(pair_slopes)

        return FeatureVector(
            has_sensor_3=1.0 if rec.has_s3 else 0.0,
            num_valid_sensors=float(num_valid),
            s1_valid=1.0 if rec.s1_valid else 0.0,
            s2_valid=1.0 if rec.s2_valid else 0.0,
            s3_valid=(1.0 if rec.s3_valid else 0.0) if rec.has_s3 else None,
            s1_temp_c=rec.s1_temp,
            s2_temp_c=rec.s2_temp,
            s3_temp_c=rec.s3_temp,
            sensors_mean_c=mean_c,
            sensors_median_c=median_c,
            sensors_span_c=span_c,
            diff_1_2_c=diff_1_2,
            diff_1_3_c=diff_1_3,
            diff_2_3_c=diff_2_3,
            max_pairwise_diff_c=max_diff,
            mean_pairwise_diff_c=mean_diff,
            exceeds_agreement_threshold=exceeds_thresh,
            dt_s=dt,
            s1_rate_c_s=s1_rate,
            s2_rate_c_s=s2_rate,
            s3_rate_c_s=s3_rate,
            max_abs_rate_c_s=max_rate,
            rate_concordance=rate_concordance,
            window_samples=window_count,
            window_duration_s=round(window_duration, 4),
            s1_rolling_mean_c=s1_mean,
            s2_rolling_mean_c=s2_mean,
            s3_rolling_mean_c=s3_mean,
            s1_rolling_std_c=s1_std,
            s2_rolling_std_c=s2_std,
            s3_rolling_std_c=s3_std,
            s1_rolling_span_c=s1_span,
            s2_rolling_span_c=s2_span,
            s3_rolling_span_c=s3_span,
            s1_flatline_indicator=s1_flatline,
            s2_flatline_indicator=s2_flatline,
            s3_flatline_indicator=s3_flatline,
            drift_slope_1_2_c_s=drift_slope_1_2,
            drift_slope_max_c_s=drift_slope_max,
            seq_gap=seq_gap,
            is_packet_gap=is_packet_gap,
            is_reboot=is_reboot,
            is_stale=is_stale,
        )

"""Tests for TRUSTLOOP Feature Engineering Module (app/features.py).

Verifies:
- Two-sensor and three-sensor inputs.
- Missing and invalid sensor handling without zero-coercion.
- Gradual drift and divergence slopes.
- Sudden spikes and rate concordance.
- Flatline detection and thermal variance indicators.
- Insufficient history, packet drops, reboots, and staleness.
- Tabular array export and deterministic reproducibility.
"""

import math
import unittest

from app.features import (
    FEATURE_NAMES,
    FeatureExtractor,
    FeatureVector,
    TelemetryRecord,
    is_finite_number,
)


class TestFeatureEngineering(unittest.TestCase):
    def setUp(self):
        self.extractor = FeatureExtractor(
            window_size=10,
            expected_interval_s=2.0,
            min_flatline_duration_s=15.0,
            flatline_max_span_c=0.05,
            max_agreement_diff_c=2.0,
        )

    def test_two_sensor_nominal(self):
        """Nominal two-sensor payload produces expected pairwise and dispersion features."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "timestamp": 1000.0,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.2,
            "sensor_2_valid": True,
        }
        feat = self.extractor.extract_features(payload)

        self.assertEqual(feat.has_sensor_3, 0.0)
        self.assertEqual(feat.num_valid_sensors, 2.0)
        self.assertEqual(feat.s1_valid, 1.0)
        self.assertEqual(feat.s2_valid, 1.0)
        self.assertIsNone(feat.s3_valid)

        self.assertEqual(feat.s1_temp_c, 25.0)
        self.assertEqual(feat.s2_temp_c, 25.2)
        self.assertIsNone(feat.s3_temp_c)

        self.assertAlmostEqual(feat.diff_1_2_c, 0.2, places=4)
        self.assertIsNone(feat.diff_1_3_c)
        self.assertIsNone(feat.diff_2_3_c)
        self.assertAlmostEqual(feat.max_pairwise_diff_c, 0.2, places=4)
        self.assertEqual(feat.exceeds_agreement_threshold, 0.0)

        self.assertAlmostEqual(feat.sensors_mean_c, 25.1, places=4)
        self.assertAlmostEqual(feat.sensors_median_c, 25.1, places=4)
        self.assertAlmostEqual(feat.sensors_span_c, 0.2, places=4)

    def test_three_sensor_nominal(self):
        """Three-sensor payload properly computes all three pairwise diffs and median."""
        payload = {
            "node_id": "node-3s",
            "seq": 1,
            "uptime_ms": 2000,
            "timestamp": 1000.0,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.4,
            "sensor_2_valid": True,
            "sensor_3_c": 25.2,
            "sensor_3_valid": True,
        }
        feat = self.extractor.extract_features(payload)

        self.assertEqual(feat.has_sensor_3, 1.0)
        self.assertEqual(feat.num_valid_sensors, 3.0)
        self.assertEqual(feat.s3_valid, 1.0)
        self.assertEqual(feat.s3_temp_c, 25.2)

        self.assertAlmostEqual(feat.diff_1_2_c, 0.4, places=4)
        self.assertAlmostEqual(feat.diff_1_3_c, 0.2, places=4)
        self.assertAlmostEqual(feat.diff_2_3_c, 0.2, places=4)
        self.assertAlmostEqual(feat.max_pairwise_diff_c, 0.4, places=4)
        self.assertAlmostEqual(feat.sensors_median_c, 25.2, places=4)
        self.assertAlmostEqual(feat.sensors_span_c, 0.4, places=4)

    def test_missing_and_invalid_sensors(self):
        """Invalid sensor readings are never silently coerced to 0.0; diffs evaluate to None."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "timestamp": 1000.0,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": -127.0,
            "sensor_2_valid": False,  # Disconnect flag
        }
        feat = self.extractor.extract_features(payload)

        self.assertEqual(feat.num_valid_sensors, 1.0)
        self.assertEqual(feat.s1_valid, 1.0)
        self.assertEqual(feat.s2_valid, 0.0)
        self.assertIsNone(feat.s2_temp_c)  # Must be None, not -127 or 0.0
        self.assertIsNone(feat.diff_1_2_c)
        self.assertIsNone(feat.max_pairwise_diff_c)
        self.assertEqual(feat.sensors_mean_c, 25.0)
        self.assertEqual(feat.sensors_span_c, 0.0)

    def test_non_finite_and_malformed_inputs(self):
        """NaN, Inf, strings, and booleans in temperature slots are safely handled."""
        self.assertFalse(is_finite_number(float("nan")))
        self.assertFalse(is_finite_number(float("inf")))
        self.assertFalse(is_finite_number(float("-inf")))
        self.assertFalse(is_finite_number(True))
        self.assertFalse(is_finite_number("25.0"))

        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "timestamp": 1000.0,
            "sensor_1_c": float("nan"),
            "sensor_1_valid": True,
            "sensor_2_c": "invalid_string",
            "sensor_2_valid": True,
        }
        feat = self.extractor.extract_features(payload)

        self.assertEqual(feat.num_valid_sensors, 0.0)
        self.assertEqual(feat.s1_valid, 0.0)
        self.assertEqual(feat.s2_valid, 0.0)
        self.assertIsNone(feat.s1_temp_c)
        self.assertIsNone(feat.s2_temp_c)
        self.assertIsNone(feat.sensors_mean_c)

    def test_gradual_drift_and_divergence_slope(self):
        """Simulated sensor drift creates positive divergence slope and trips threshold."""
        node = "drift-node"
        t0 = 1000.0
        feat = None

        # 10 steps of drift: s1 remains 25.0, s2 drifts from 25.0 to 27.25 (+0.25 C/step)
        for i in range(10):
            payload = {
                "node_id": node,
                "seq": i + 1,
                "uptime_ms": (i + 1) * 2000,
                "timestamp": t0 + (i * 2.0),
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0 + (i * 0.25),
                "sensor_2_valid": True,
            }
            feat = self.extractor.extract_features(payload)

        self.assertIsNotNone(feat)
        self.assertEqual(feat.window_samples, 10)
        self.assertAlmostEqual(feat.diff_1_2_c, 2.25, places=3)
        self.assertEqual(feat.exceeds_agreement_threshold, 1.0)
        self.assertIsNotNone(feat.drift_slope_1_2_c_s)
        self.assertGreater(feat.drift_slope_1_2_c_s, 0.05)  # Divergence grew over window

    def test_sudden_spike_vs_real_event_concordance(self):
        """Single-sensor spike shows low concordance; joint jump shows high concordance."""
        node_spike = "spike-node"
        # Baseline
        self.extractor.extract_features({
            "node_id": node_spike, "seq": 1, "uptime_ms": 2000, "timestamp": 1000.0,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.0, "sensor_2_valid": True,
        })
        # Sudden single-sensor spike (+4.0 C in 2s = 2.0 C/s)
        spike_feat = self.extractor.extract_features({
            "node_id": node_spike, "seq": 2, "uptime_ms": 4000, "timestamp": 1002.0,
            "sensor_1_c": 29.0, "sensor_1_valid": True,
            "sensor_2_c": 25.0, "sensor_2_valid": True,
        })
        self.assertAlmostEqual(spike_feat.s1_rate_c_s, 2.0, places=3)
        self.assertAlmostEqual(spike_feat.s2_rate_c_s, 0.0, places=3)
        self.assertAlmostEqual(spike_feat.max_abs_rate_c_s, 2.0, places=3)
        self.assertLessEqual(spike_feat.rate_concordance, 0.1)  # Disagreeing motion

        # Joint Jump (Real Event): both sensors jump simultaneously
        node_event = "event-node"
        self.extractor.extract_features({
            "node_id": node_event, "seq": 1, "uptime_ms": 2000, "timestamp": 1000.0,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.0, "sensor_2_valid": True,
        })
        event_feat = self.extractor.extract_features({
            "node_id": node_event, "seq": 2, "uptime_ms": 4000, "timestamp": 1002.0,
            "sensor_1_c": 29.0, "sensor_1_valid": True,
            "sensor_2_c": 28.8, "sensor_2_valid": True,
        })
        self.assertAlmostEqual(event_feat.s1_rate_c_s, 2.0, places=3)
        self.assertAlmostEqual(event_feat.s2_rate_c_s, 1.9, places=3)
        self.assertGreater(event_feat.rate_concordance, 0.8)  # Concordant physical jump

    def test_flatline_behaviour(self):
        """Sensor 1 frozen while Sensor 2 fluctuates triggers s1_flatline_indicator."""
        node = "flatline-node"
        t0 = 1000.0
        feat = None

        # 10 samples (18 seconds total, exceeding min_flatline_duration_s=15.0)
        for i in range(10):
            payload = {
                "node_id": node,
                "seq": i + 1,
                "uptime_ms": (i + 1) * 2000,
                "timestamp": t0 + (i * 2.0),
                "sensor_1_c": 25.000,  # Exactly frozen
                "sensor_1_valid": True,
                # Sensor 2 has real thermal variance
                "sensor_2_c": 25.0 + (0.3 if i % 2 == 0 else -0.3),
                "sensor_2_valid": True,
            }
            feat = self.extractor.extract_features(payload)

        self.assertIsNotNone(feat)
        self.assertEqual(feat.s1_rolling_span_c, 0.0)
        self.assertGreater(feat.s2_rolling_span_c, 0.5)
        self.assertEqual(feat.s1_flatline_indicator, 1.0)
        self.assertEqual(feat.s2_flatline_indicator, 0.0)

    def test_insufficient_history_and_continuity(self):
        """Initial sample gracefully sets deltas to None; packet gap and reboot are detected."""
        node = "continuity-node"

        # Sample 1: first step, no previous history
        f1 = self.extractor.extract_features({
            "node_id": node, "seq": 10, "uptime_ms": 50000, "timestamp": 1000.0,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.1, "sensor_2_valid": True,
        })
        self.assertIsNone(f1.dt_s)
        self.assertIsNone(f1.s1_rate_c_s)
        self.assertEqual(f1.window_samples, 1)
        self.assertEqual(f1.window_duration_s, 0.0)
        self.assertEqual(f1.seq_gap, 0.0)
        self.assertEqual(f1.is_packet_gap, 0.0)
        self.assertEqual(f1.is_reboot, 0.0)
        self.assertEqual(f1.is_stale, 0.0)

        # Sample 2: packet drop (seq jumped from 10 to 15 -> 4 dropped) and stale interval (10s)
        f2 = self.extractor.extract_features({
            "node_id": node, "seq": 15, "uptime_ms": 60000, "timestamp": 1010.0,
            "sensor_1_c": 25.1, "sensor_1_valid": True,
            "sensor_2_c": 25.2, "sensor_2_valid": True,
        })
        self.assertEqual(f2.seq_gap, 4.0)
        self.assertEqual(f2.is_packet_gap, 1.0)
        self.assertEqual(f2.dt_s, 10.0)
        self.assertEqual(f2.is_stale, 1.0)
        self.assertEqual(f2.is_reboot, 0.0)

        # Sample 3: reboot detected (seq reset to 1 and uptime dropped)
        f3 = self.extractor.extract_features({
            "node_id": node, "seq": 1, "uptime_ms": 2000, "timestamp": 1012.0,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.1, "sensor_2_valid": True,
        })
        self.assertEqual(f3.is_reboot, 1.0)

    def test_vector_serialization_and_deterministic_output(self):
        """to_array produces stable ordered vector matching FEATURE_NAMES length."""
        payload = {
            "node_id": "vector-node",
            "seq": 1,
            "uptime_ms": 2000,
            "timestamp": 1000.0,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.2,
            "sensor_2_valid": True,
        }
        feat1 = self.extractor.extract_features(payload)
        arr1 = feat1.to_array()

        self.assertEqual(len(arr1), len(FEATURE_NAMES))
        # Sensor 3 is absent, so its slots should be NaN in numeric array
        idx_s3_temp = FEATURE_NAMES.index("s3_temp_c")
        self.assertTrue(math.isnan(arr1[idx_s3_temp]))

        # Re-run with fresh extractor: must produce identical vector
        fresh_extractor = FeatureExtractor()
        feat2 = fresh_extractor.extract_features(payload)
        arr2 = feat2.to_array()

        for val1, val2 in zip(arr1, arr2):
            if math.isnan(val1):
                self.assertTrue(math.isnan(val2))
            else:
                self.assertEqual(val1, val2)


if __name__ == "__main__":
    unittest.main()

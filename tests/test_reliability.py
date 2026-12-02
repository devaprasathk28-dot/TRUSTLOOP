"""Unit tests for TRUSTLOOP Reliability Engine."""

import unittest
from app.reliability import (
    DS18B20_DISCONNECT_C,
    DS18B20_POWER_ON_RESET_C,
    Decision,
    ReliabilityEngine,
)


class TestReliabilityEngine(unittest.TestCase):
    def setUp(self):
        self.engine = ReliabilityEngine(
            max_agreement_diff_c=2.0,
            max_rate_of_change_c_per_s=1.5,
            flatline_window_size=5,  # Short window for testability
            min_flatline_duration_s=8.0,
            expected_interval_s=2.0,
        )

    # -------------------------------------------------------------
    # 1. Normal Readings & Stable Environmental Equilibrium
    # -------------------------------------------------------------
    def test_normal_readings(self):
        """Dual sensors agreeing, steady sequence, within physical bounds."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 24.5,
            "sensor_1_valid": True,
            "sensor_2_c": 24.8,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)

        self.assertEqual(assessment.decision, Decision.NORMAL)
        self.assertGreaterEqual(assessment.reliability_score, 90.0)
        self.assertIsNone(assessment.calibrated_probability)
        self.assertTrue(any(c.name == "sensor_agreement" and c.passed for c in assessment.checks))

    def test_legitimate_stable_temperature_is_not_fault(self):
        """Stable room temperature where both sensors read constant value is NOT a fault."""
        for i in range(1, 8):
            assessment = self.engine.evaluate(
                {
                    "node_id": "stable-node",
                    "seq": i,
                    "uptime_ms": i * 2000,
                    "sensor_1_c": 22.0,
                    "sensor_1_valid": True,
                    "sensor_2_c": 22.0,
                    "sensor_2_valid": True,
                },
                received_timestamp=100.0 + i * 2.0,
            )
        # Symmetrical stability must NOT trigger SENSOR FAULT
        self.assertNotEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertEqual(assessment.decision, Decision.NORMAL)

    # -------------------------------------------------------------
    # 2. Invalid Sensors & Context-Aware 85C Evaluation
    # -------------------------------------------------------------
    def test_invalid_sensor_flag(self):
        """Sensor hardware validity flag is False."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": False,  # Fault flag
            "sensor_2_c": 25.2,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertIn("sensor_1 flag reported invalid", assessment.primary_reason + str(assessment.reasons))
        self.assertLess(assessment.reliability_score, 70.0)

    def test_ds18b20_disconnect_reading(self):
        """Sensor 1 reads -127.0C (DS18B20 OneWire disconnection)."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": DS18B20_DISCONNECT_C,
            "sensor_1_valid": True,
            "sensor_2_c": 24.0,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("-127.0C" in r for r in assessment.reasons))

    def test_ds18b20_power_on_reset_at_boot(self):
        """Sensor 2 reads +85.0C at boot while Sensor 1 is at 24C -> SENSOR FAULT."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 24.0,
            "sensor_1_valid": True,
            "sensor_2_c": DS18B20_POWER_ON_RESET_C,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("85.0C" in r for r in assessment.reasons))

    def test_legitimate_85c_in_hot_process(self):
        """Both sensors agree at 85.0C in a hot process -> NORMAL, NOT fault."""
        payload = {
            "node_id": "hot-node",
            "seq": 10,
            "uptime_ms": 20000,
            "sensor_1_c": 85.0,
            "sensor_1_valid": True,
            "sensor_2_c": 85.1,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.NORMAL)
        self.assertFalse(any("power-on reset" in r for r in assessment.reasons))

    def test_out_of_physical_bounds(self):
        """Sensor reads physically impossible temperature (> 125C)."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 190.0,
            "sensor_1_valid": True,
            "sensor_2_c": 24.0,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("outside physical DS18B20 limits" in r for r in assessment.reasons))

    # -------------------------------------------------------------
    # 3. Sensor Disagreement
    # -------------------------------------------------------------
    def test_sensor_disagreement(self):
        """Sensors diverge by more than the agreement threshold (e.g., 5.0C vs max 2.0C)."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 22.0,
            "sensor_1_valid": True,
            "sensor_2_c": 31.0,  # 9C difference
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertTrue(any("disagree" in r.lower() for r in assessment.reasons))
        self.assertLess(assessment.reliability_score, 85.0)

    # -------------------------------------------------------------
    # 4. Shared Temperature Changes & Corroboration Checks
    # -------------------------------------------------------------
    def test_shared_temperature_change_real_event(self):
        """Both sensors jump together rapidly and concordantly -> REAL EVENT."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.2,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # Both jump by +10C 2 seconds later (concordant delta and agreeing post-delta)
        second_payload = {
            "node_id": "test-node",
            "seq": 2,
            "uptime_ms": 3000,
            "sensor_1_c": 35.0,
            "sensor_1_valid": True,
            "sensor_2_c": 35.3,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(second_payload, received_timestamp=102.0)
        self.assertEqual(assessment.decision, Decision.REAL_EVENT)
        self.assertIn("Real thermal event confirmed", assessment.primary_reason)

    def test_unconcordant_simultaneous_change_is_uncertain(self):
        """Both jump in same direction, but magnitudes diverge widely -> UNCERTAIN, NOT REAL EVENT."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # S1 jumps by +7C while S2 jumps by +25C (both spike > 1.5C/s, but non-concordant deltas)
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 2,
                "uptime_ms": 3000,
                "sensor_1_c": 32.0,
                "sensor_1_valid": True,
                "sensor_2_c": 50.0,
                "sensor_2_valid": True,
            },
            received_timestamp=102.0,
        )
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)

    def test_shared_jump_with_packet_loss_is_uncertain(self):
        """Sensors jump concordantly, but packet loss occurred on transition -> UNCERTAIN."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.2,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # Packet drop: sequence jumped from 1 to 6
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 6,
                "uptime_ms": 11000,
                "sensor_1_c": 35.0,
                "sensor_1_valid": True,
                "sensor_2_c": 35.3,
                "sensor_2_valid": True,
            },
            received_timestamp=102.0,
        )
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)

    # -------------------------------------------------------------
    # 5. Single Sensor Jump (SENSOR FAULT)
    # -------------------------------------------------------------
    def test_single_sensor_jump_fault(self):
        """Sensor 1 spikes while Sensor 2 stays stable -> SENSOR FAULT."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # Sensor 1 jumps by +15C in 2 seconds, Sensor 2 stays at 25.1C
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 2,
                "uptime_ms": 3000,
                "sensor_1_c": 40.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=102.0,
        )
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertIn("Sensor 1 spiked rapidly", str(assessment.reasons))

    # -------------------------------------------------------------
    # 6. Telemetry Continuity: Gaps and Reboots (Not Sensor Faults)
    # -------------------------------------------------------------
    def test_missing_data_packet_drop(self):
        """Sequence jumps from 10 to 15 (packet loss) -> UNCERTAIN, not SENSOR FAULT."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 10,
                "uptime_ms": 20000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 15,
                "uptime_ms": 30000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=102.0,
        )
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertTrue(any("Packet loss detected" in r for r in assessment.reasons))

    def test_node_reboot_clears_history_and_is_not_fault(self):
        """Node reboot (uptime decrease) is a telemetry reset, NOT a sensor fault."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 50,
                "uptime_ms": 100000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # Uptime resets to 1000ms
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=102.0,
        )
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertFalse(any("Sensor fault" in r for r in assessment.reasons))

    # -------------------------------------------------------------
    # 7. Flatline Detection vs. Insufficient Window
    # -------------------------------------------------------------
    def test_asymmetric_flatline_detection(self):
        """Sensor 1 frozen while Sensor 2 naturally fluctuates over duration -> SENSOR FAULT."""
        window_size = 5
        for i in range(1, window_size):
            self.engine.evaluate(
                {
                    "node_id": "test-node",
                    "seq": i,
                    "uptime_ms": i * 2000,
                    "sensor_1_c": 25.000,
                    "sensor_1_valid": True,
                    "sensor_2_c": 25.0 + (i * 0.2),  # Sensor 2 moves significantly
                    "sensor_2_valid": True,
                },
                received_timestamp=100.0 + i * 2.0,
            )

        # 5th sample with sensor 1 still constant while sensor 2 moved > 0.15C
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": window_size,
                "uptime_ms": window_size * 2000,
                "sensor_1_c": 25.000,
                "sensor_1_valid": True,
                "sensor_2_c": 25.8,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0 + window_size * 2.0,
        )
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("frozen" in r.lower() for r in assessment.reasons))

    def test_three_sensor_gradual_drift_does_not_falsely_flag_stable_sensors_as_frozen(self):
        """In 3-sensor mode, two agreeing constant sensors must not be flagged as frozen when sensor 3 drifts."""
        window_size = 5
        for i in range(1, window_size):
            self.engine.evaluate(
                {
                    "node_id": "three-sensor-node",
                    "seq": i,
                    "uptime_ms": i * 2000,
                    "sensor_1_c": 24.0,
                    "sensor_1_valid": True,
                    "sensor_2_c": 24.1,
                    "sensor_2_valid": True,
                    "sensor_3_c": 24.0 + (i * 0.5),  # Sensor 3 gradually drifts
                    "sensor_3_valid": True,
                },
                received_timestamp=100.0 + i * 2.0,
            )

        # 5th sample: S1 and S2 remain constant and concordant, S3 has drifted to 26.5C
        assessment = self.engine.evaluate(
            {
                "node_id": "three-sensor-node",
                "seq": window_size,
                "uptime_ms": window_size * 2000,
                "sensor_1_c": 24.0,
                "sensor_1_valid": True,
                "sensor_2_c": 24.1,
                "sensor_2_valid": True,
                "sensor_3_c": 26.5,
                "sensor_3_valid": True,
            },
            received_timestamp=100.0 + window_size * 2.0,
        )

        # Stable sensors 1 and 2 must NOT be declared frozen/flatlined
        self.assertFalse(any("Sensor 1 appears frozen" in r for r in assessment.reasons))
        self.assertFalse(any("Sensor 2 appears frozen" in r for r in assessment.reasons))
        # Constant agreement is not proof of health; cross-sensor disagreement produces UNCERTAIN outcome
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)

    def test_three_sensor_single_sensor_true_flatline_detected(self):
        """In 3-sensor mode, a single frozen sensor with no steady partner while others vary IS detected."""
        window_size = 5
        for i in range(1, window_size):
            self.engine.evaluate(
                {
                    "node_id": "three-sensor-node-flatline",
                    "seq": i,
                    "uptime_ms": i * 2000,
                    "sensor_1_c": 22.0,  # Sensor 1 stuck flatlined
                    "sensor_1_valid": True,
                    "sensor_2_c": 24.0 + (i * 0.2),  # Sensor 2 varying with environment
                    "sensor_2_valid": True,
                    "sensor_3_c": 24.1 + (i * 0.2),  # Sensor 3 varying with environment
                    "sensor_3_valid": True,
                },
                received_timestamp=100.0 + i * 2.0,
            )

        # 5th sample
        assessment = self.engine.evaluate(
            {
                "node_id": "three-sensor-node-flatline",
                "seq": window_size,
                "uptime_ms": window_size * 2000,
                "sensor_1_c": 22.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
                "sensor_3_c": 25.1,
                "sensor_3_valid": True,
            },
            received_timestamp=100.0 + window_size * 2.0,
        )

        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("Sensor 1 appears frozen" in r for r in assessment.reasons))
        self.assertFalse(any("Sensor 2 appears frozen" in r for r in assessment.reasons))
        self.assertFalse(any("Sensor 3 appears frozen" in r for r in assessment.reasons))

    def test_insufficient_duration_does_not_trigger_flatline(self):
        """Readings with too few samples or insufficient elapsed time do not trigger flatline."""
        # Only 2 samples
        self.engine.evaluate(
            {
                "node_id": "quick-node",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )
        assessment = self.engine.evaluate(
            {
                "node_id": "quick-node",
                "seq": 2,
                "uptime_ms": 2000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
            },
            received_timestamp=101.0,
        )
        self.assertEqual(assessment.decision, Decision.NORMAL)

    # -------------------------------------------------------------
    # 8. Stale Data Detection
    # -------------------------------------------------------------
    def test_stale_data_detection(self):
        """Time gap between samples exceeds stale threshold."""
        self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 1,
                "uptime_ms": 2000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=100.0,
        )

        # Arrives 30 seconds later (expected interval is 2.0s, threshold is 6.0s)
        assessment = self.engine.evaluate(
            {
                "node_id": "test-node",
                "seq": 2,
                "uptime_ms": 32000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            },
            received_timestamp=130.0,
        )
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertTrue(any("stale" in r.lower() for r in assessment.reasons))

    # -------------------------------------------------------------
    # 9. Malformed Input
    # -------------------------------------------------------------
    def test_malformed_input_non_dict(self):
        """Input is a string or list instead of a JSON object."""
        assessment = self.engine.evaluate("not a dict")
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertEqual(assessment.reliability_score, 0.0)
        self.assertIn("Malformed payload", assessment.primary_reason)

    def test_malformed_input_missing_node_id(self):
        """Payload is missing node_id."""
        assessment = self.engine.evaluate({"seq": 1, "sensor_1_c": 25.0})
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        self.assertEqual(assessment.reliability_score, 0.0)
        self.assertIn("Missing or invalid node_id", assessment.primary_reason)

    def test_malformed_non_numeric_sensor_values(self):
        """Sensor value contains string or NaN."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": "invalid_string",
            "sensor_1_valid": True,
            "sensor_2_c": float("nan"),
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload, received_timestamp=100.0)
        self.assertEqual(assessment.decision, Decision.SENSOR_FAULT)
        self.assertTrue(any("missing or non-numeric" in r for r in assessment.reasons))

    # -------------------------------------------------------------
    # 10. Calibrated Probability Contract
    # -------------------------------------------------------------
    def test_calibrated_probability_is_none(self):
        """Rule-based score must be distinct from calibrated probability."""
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 24.5,
            "sensor_1_valid": True,
            "sensor_2_c": 24.8,
            "sensor_2_valid": True,
        }
        assessment = self.engine.evaluate(payload)
        self.assertIsInstance(assessment.reliability_score, float)
        self.assertGreaterEqual(assessment.reliability_score, 0.0)
        self.assertLessEqual(assessment.reliability_score, 100.0)
        self.assertIsNone(assessment.calibrated_probability)


if __name__ == "__main__":
    unittest.main()

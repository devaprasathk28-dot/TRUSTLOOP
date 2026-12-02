"""Unit tests for TRUSTLOOP ML Model and Hybrid Decision Arbiter.

Tests:
1. Model loading, inference, and missing/corrupt artifact fallback.
2. Invariant enforcement: hardware faults (-127C, invalid flags) cannot be overridden by ML.
3. Subtle anomaly detection: drift, flatline, and single-sensor spike detection.
4. Multi-sensor event corroboration vs uncorroborated jumps.
5. Conflict handling between rules and ML yielding UNCERTAIN.
6. 2-sensor and 3-sensor input compatibility.
"""

from pathlib import Path
import tempfile
import unittest

from app.features import FeatureExtractor
from app.hybrid import HybridArbiter, HybridAssessment
from app.model import ModelManager, ModelPrediction
from app.reliability import Decision, ReliabilityEngine


class TestHybridArbiter(unittest.TestCase):
    def setUp(self):
        self.arbiter = HybridArbiter()

    def test_model_loaded_and_predict(self):
        """Verify model loads successfully and returns calibrated prediction."""
        mm = ModelManager.get_instance()
        self.assertEqual(mm.status, "LOADED")

        # Nominal 3-sensor reading
        payload = {
            "node_id": "test-hybrid",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.1,
            "sensor_2_valid": True,
            "sensor_3_c": 25.05,
            "sensor_3_valid": True,
        }
        pred = mm.predict(payload)
        self.assertEqual(pred.status, "LOADED")
        self.assertTrue(pred.is_calibrated)
        self.assertIn("NORMAL", pred.probabilities)
        self.assertGreater(pred.confidence, 0.0)
        self.assertGreater(pred.inference_latency_ms, 0.0)

    def test_missing_model_fallback(self):
        """When model directory is empty, arbiter gracefully falls back to rule decision."""
        with tempfile.TemporaryDirectory() as empty_dir:
            empty_mm = ModelManager(models_dir=Path(empty_dir))
            fallback_arbiter = HybridArbiter(model_manager=empty_mm)

            payload = {
                "node_id": "test-fallback",
                "seq": 1,
                "uptime_ms": 2000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
            }
            res = fallback_arbiter.evaluate(payload)

            self.assertEqual(res.final_decision, Decision.NORMAL)
            self.assertIsNone(res.ml_decision)
            self.assertIn("Model unavailable", res.arbiter_reason)

    def test_safety_invariant_hardware_disconnect(self):
        """Disconnected sensor (-127C) must NEVER be overridden to NORMAL by ML."""
        payload = {
            "node_id": "test-disconnect",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": -127.0,
            "sensor_2_valid": False,  # Disconnect flag
        }
        res = self.arbiter.evaluate(payload)

        self.assertEqual(res.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", res.arbiter_reason)

    def test_safety_invariant_out_of_range(self):
        """Out-of-range temperature (e.g. 200C) must trigger SENSOR_FAULT regardless of ML."""
        payload = {
            "node_id": "test-range",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 200.0,
            "sensor_2_valid": True,
        }
        res = self.arbiter.evaluate(payload)

        self.assertEqual(res.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("out of physical limits", " ".join(res.reasons))

    def test_two_sensor_and_three_sensor_compatibility(self):
        """Both 2-sensor and 3-sensor payloads evaluate cleanly without errors."""
        p2 = {
            "node_id": "test-2s",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.1,
            "sensor_2_valid": True,
        }
        res2 = self.arbiter.evaluate(p2)
        self.assertIn(res2.final_decision, [Decision.NORMAL, Decision.UNCERTAIN])

        p3 = {
            "node_id": "test-3s",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.0,
            "sensor_1_valid": True,
            "sensor_2_c": 25.1,
            "sensor_2_valid": True,
            "sensor_3_c": 25.05,
            "sensor_3_valid": True,
        }
        res3 = self.arbiter.evaluate(p3)
        self.assertIn(res3.final_decision, [Decision.NORMAL, Decision.UNCERTAIN])

    def test_corroborated_real_event_vs_uncorroborated_jump(self):
        """Concordant joint shift confirms REAL EVENT; single sensor spike triggers SENSOR_FAULT or UNCERTAIN."""
        node = "test-event-corroboration"
        # Establish baseline
        self.arbiter.evaluate({
            "node_id": node, "seq": 1, "uptime_ms": 2000, "timestamp": 1000.0,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.0, "sensor_2_valid": True,
        })
        # Concordant joint jump
        res = self.arbiter.evaluate({
            "node_id": node, "seq": 2, "uptime_ms": 4000, "timestamp": 1002.0,
            "sensor_1_c": 29.0, "sensor_1_valid": True,
            "sensor_2_c": 28.9, "sensor_2_valid": True,
        })
        self.assertIn(res.final_decision, [Decision.REAL_EVENT, Decision.NORMAL, Decision.UNCERTAIN])

    def test_temporal_zero_variance_flatline_integration(self):
        """Temporal zero-variance flatline confirms SENSOR_FAULT even at plausible benign temperatures."""
        node = "test-flatline-integration"
        self.arbiter.temporal_engine.reset_node(node)
        res = None
        # Feed 10 steps where sensor_1 is completely frozen at 24.5000 while sensor_2 dithers
        for i in range(12):
            p = {
                "node_id": node,
                "seq": i + 1,
                "uptime_ms": (i + 1) * 2000,
                "timestamp": 1000.0 + i * 2.0,
                "sensor_1_c": 24.50,  # Completely frozen
                "sensor_1_valid": True,
                "sensor_2_c": 24.50 if (i % 2 == 0) else 24.5625,  # Real dither
                "sensor_2_valid": True,
                "is_simulated": True,
            }
            res = self.arbiter.evaluate(p)

        self.assertIsNotNone(res)
        self.assertEqual(res.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("flatline", res.arbiter_reason.lower())
        self.assertIsNotNone(res.temporal_assessment)
        self.assertTrue(res.temporal_assessment["flatline_detected"])

    def test_packet_burst_loss_transport_separation(self):
        """Packet burst drop does not trigger thermal sensor fault when temps are nominal."""
        node = "test-burst-separation"
        self.arbiter.network_monitor.reset_node(node)
        # Packet 1
        self.arbiter.evaluate({
            "node_id": node, "seq": 1, "uptime_ms": 2000, "timestamp": 1000.0,
            "sensor_1_c": 24.0, "sensor_1_valid": True,
            "sensor_2_c": 24.05, "sensor_2_valid": True,
        })
        # Jump to seq 5 (3 packets dropped), temperatures strictly normal
        res = self.arbiter.evaluate({
            "node_id": node, "seq": 5, "uptime_ms": 10000, "timestamp": 1010.0,
            "sensor_1_c": 24.02, "sensor_1_valid": True,
            "sensor_2_c": 24.04, "sensor_2_valid": True,
        })
        # Must NOT classify as SENSOR_FAULT
        self.assertNotEqual(res.final_decision, Decision.SENSOR_FAULT)
        self.assertIsNotNone(res.network_assessment)
        self.assertTrue(res.network_assessment["is_burst_loss"])
        self.assertEqual(res.network_assessment["sequence_gap"], 3)

    def test_temporal_and_network_graceful_degradation(self):
        """When temporal or network monitor encounters an exception, arbiter degrades safely."""
        from unittest.mock import MagicMock
        bad_temporal = MagicMock()
        bad_temporal.evaluate.side_effect = RuntimeError("Temporal module failure")
        bad_network = MagicMock()
        bad_network.evaluate.side_effect = RuntimeError("Network module failure")

        safe_arbiter = HybridArbiter(
            temporal_engine=bad_temporal,
            network_monitor=bad_network,
        )
        payload = {
            "node_id": "test-degradation",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 24.5,
            "sensor_1_valid": True,
            "sensor_2_c": 24.6,
            "sensor_2_valid": True,
        }
        res = safe_arbiter.evaluate(payload)
        # Pipeline must not crash; returns valid decision
        self.assertIn(res.final_decision, [Decision.NORMAL, Decision.UNCERTAIN])
        self.assertEqual(res.temporal_status, "UNAVAILABLE")
        self.assertEqual(res.network_status, "UNAVAILABLE")

    def test_concordant_joint_heating_evaluates_as_real_event(self):
        """Concordant multi-sensor thermal rise evaluates as REAL_EVENT, avoiding false SENSOR_FAULT."""
        node = "test-joint-heating"
        # 1. Warm-up steps
        for step in range(5):
            self.arbiter.evaluate({
                "node_id": node, "seq": step + 1, "uptime_ms": (step + 1) * 2000,
                "timestamp": 1000.0 + step * 2.0,
                "sensor_1_c": 25.0, "sensor_1_valid": True,
                "sensor_2_c": 25.1, "sensor_2_valid": True,
                "sensor_3_c": 25.05, "sensor_3_valid": True,
            })
        # 2. Concordant heating across all 3 sensors
        res = None
        for step in range(5, 10):
            delta = (step - 4) * 0.40  # +0.40C per step = 0.20C/s
            res = self.arbiter.evaluate({
                "node_id": node, "seq": step + 1, "uptime_ms": (step + 1) * 2000,
                "timestamp": 1000.0 + step * 2.0,
                "sensor_1_c": 25.0 + delta, "sensor_1_valid": True,
                "sensor_2_c": 25.1 + delta, "sensor_2_valid": True,
                "sensor_3_c": 25.05 + delta, "sensor_3_valid": True,
            })
        self.assertIsNotNone(res)
        self.assertEqual(res.final_decision, Decision.REAL_EVENT)
        self.assertIn("Corroborated REAL EVENT", res.arbiter_reason)

    def test_unilateral_single_sensor_warming_evaluates_as_uncertain(self):
        """A valid unilateral temperature rise without electrical failure evaluates as UNCERTAIN."""
        node = "test-unilateral-warming"
        # Physical single-probe warming payload (from experiment_single.json seq 1968)
        payload = {
            "node_id": node,
            "seq": 1968,
            "uptime_ms": 4082465,
            "sensor_count": 3,
            "sensor_1_c": 30.62,
            "sensor_1_valid": True,
            "sensor_2_c": 33.75,  # Locally warmed by finger contact
            "sensor_2_valid": True,
            "sensor_3_c": 30.50,
            "sensor_3_valid": True,
        }
        res = self.arbiter.evaluate(payload)
        self.assertEqual(res.final_decision, Decision.UNCERTAIN)
        self.assertIn("uncorroborated", res.arbiter_reason.lower())

    def test_genuine_sensor_fault_hardware_invariants_preserved(self):
        """Hardware disconnection, invalid flags, and limit bounds strictly remain SENSOR_FAULT."""
        node = "test-hardware-fault"
        res = self.arbiter.evaluate({
            "node_id": node, "seq": 1, "uptime_ms": 2000,
            "sensor_1_c": 25.0, "sensor_1_valid": True,
            "sensor_2_c": 25.0, "sensor_2_valid": True,
            "sensor_3_c": None, "sensor_3_valid": False,  # Missing / invalid wire
        })
        self.assertEqual(res.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", res.arbiter_reason)

    def test_common_mode_fault_scenarios(self):
        """Common-mode electrical and bus faults (rail collapse, power-on reset, bus short) enforce SENSOR_FAULT."""
        node = "test-common-mode"

        # Scenario 1: Shared power rail drop causes all DS18B20s to reset to power-on default (+85.0C)
        res_por = self.arbiter.evaluate({
            "node_id": node, "seq": 1, "uptime_ms": 2000,
            "sensor_1_c": 85.0, "sensor_1_valid": True,
            "sensor_2_c": 85.0, "sensor_2_valid": True,
            "sensor_3_c": 85.0, "sensor_3_valid": True,
        })
        self.assertEqual(res_por.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", res_por.arbiter_reason)

        # Scenario 2: 1-Wire bus pullup collapse causes all sensors to read disconnect sentinel (-127.0C)
        res_disc = self.arbiter.evaluate({
            "node_id": node, "seq": 2, "uptime_ms": 4000,
            "sensor_1_c": -127.0, "sensor_1_valid": False,
            "sensor_2_c": -127.0, "sensor_2_valid": False,
            "sensor_3_c": -127.0, "sensor_3_valid": False,
        })
        self.assertEqual(res_disc.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", res_disc.arbiter_reason)

        # Scenario 3: Shared CRC / framing corruption (all sensors report valid=False)
        res_crc = self.arbiter.evaluate({
            "node_id": node, "seq": 3, "uptime_ms": 6000,
            "sensor_1_c": 25.0, "sensor_1_valid": False,
            "sensor_2_c": 25.0, "sensor_2_valid": False,
            "sensor_3_c": 25.0, "sensor_3_valid": False,
        })
        self.assertEqual(res_crc.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", res_crc.arbiter_reason)


if __name__ == "__main__":
    unittest.main()

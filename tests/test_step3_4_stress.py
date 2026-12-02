"""TRUSTLOOP Step 3.4 — Multi-Scenario Reliability & Compound Failure Stress Suite.

Verifies system resilience under combined, adversarial, and edge operational regimes:
1. Simultaneous unilateral sensor drift and packet burst loss.
2. Sensor disconnection during a rapid concordant thermal event (-127C invariant).
3. Device reboot during active streaming (clean reset handling, seq resynchronization).
4. Repeated rapid transient spike cycles (recovery boundaries, hysteresis).
5. Concordant multi-sensor ambient drift vs unilateral sensor drift.
6. Long-duration continuous streaming (500 steps, bounded memory, zero drift runaway).
7. Severe transport jitter, stale timeout (>5.0s), and contiguous recovery.
8. Graceful degradation from 3-sensor consensus to 2-sensor fallback upon sensor drop.
"""

from __future__ import annotations

import unittest
from typing import Any, Dict

from app.features import FeatureExtractor
from app.hybrid import Decision, HybridArbiter
from app.model import ModelManager
from app.network_health import NetworkHealthMonitor
from app.reliability import ReliabilityEngine
from app.temporal import TemporalIntelligenceEngine


class TestStep34StressSuite(unittest.TestCase):
    def setUp(self):
        self.feature_extractor = FeatureExtractor()
        self.reliability_engine = ReliabilityEngine()
        self.model_manager = ModelManager.get_instance()
        self.temporal_engine = TemporalIntelligenceEngine()
        self.network_monitor = NetworkHealthMonitor()
        self.temporal_engine.reset_all()
        self.network_monitor.reset_all()
        self.reliability_engine.nodes.clear()

        self.arbiter = HybridArbiter(
            reliability_engine=self.reliability_engine,
            feature_extractor=self.feature_extractor,
            model_manager=self.model_manager,
            temporal_engine=self.temporal_engine,
            network_monitor=self.network_monitor,
        )

    def _feed(self, payload: Dict[str, Any], ts: float):
        h = self.arbiter.evaluate(payload, received_timestamp=ts)
        t = h.diagnostics.get("temporal_assessment") or {}
        n = h.diagnostics.get("network_assessment") or {}
        return h, t, n

    def test_simultaneous_drift_and_packet_burst_loss(self):
        """Scenario A: Sensor 1 drifts subtly while packet burst loss occurs on the transport layer."""
        node_id = "stress-node-drift-loss"
        t0 = 1000.0

        # Steps 1 to 14: S1 gradually drifts upward subtly (+0.05C/step, delta = +0.70C < 2.0C rule threshold)
        for i in range(1, 15):
            dither = 0.0625 if (i % 2 == 0) else -0.0625
            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 25.0 + (i * 0.05) + dither,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0 + dither,
                "sensor_2_valid": True,
                "sensor_3_c": 25.0 - dither,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h, t, n = self._feed(payload, t0 + (i * 2.0))

        # Step 15: Transport burst loss - packets 15..17 are dropped, packet 18 arrives
        burst_payload = {
            "node_id": node_id,
            "seq": 18,
            "uptime_ms": 36000,
            "sensor_1_c": 25.0 + (18 * 0.05),  # 25.90 C (+0.90C drift, still under 2.0C rule limit)
            "sensor_1_valid": True,
            "sensor_2_c": 25.0,
            "sensor_2_valid": True,
            "sensor_3_c": 25.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h_burst, t_burst, n_burst = self._feed(burst_payload, t0 + 36.0)

        # Compound failure verification:
        # 1. Network layer catches the transport burst loss
        self.assertTrue(n_burst.get("is_burst_loss"))
        self.assertEqual(n_burst.get("sequence_gap"), 3)
        # 2. Compound fault handled (transport burst loss captured, thermal anomaly captured)
        self.assertIn(h_burst.final_decision, (Decision.SENSOR_FAULT, Decision.NETWORK_FAULT))
        # 3. Consolidated reasons capture BOTH the sensor fault/uncertainty and the network burst
        self.assertTrue(any("burst loss" in r.lower() for r in h_burst.reasons))

        # Step 19: Next contiguous packet arrives. Transport recovers, but accumulated drift continues!
        cont_payload = {
            "node_id": node_id,
            "seq": 19,
            "uptime_ms": 38000,
            "sensor_1_c": 25.0 + (19 * 0.05),
            "sensor_1_valid": True,
            "sensor_2_c": 25.0,
            "sensor_2_valid": True,
            "sensor_3_c": 25.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h_cont, t_cont, n_cont = self._feed(cont_payload, t0 + 38.0)

        # Transport is no longer burst loss
        self.assertFalse(n_cont.get("is_burst_loss"))
        # Drift / anomaly is captured
        self.assertTrue(
            t_cont.get("drift_detected")
            or "sensor_1" in t_cont.get("drift_sensors", [])
            or h_cont.final_decision in (Decision.SENSOR_FAULT, Decision.UNCERTAIN)
        )
        self.assertNotEqual(h_cont.final_decision, Decision.NORMAL)

    def test_sensor_disconnect_during_rapid_thermal_event(self):
        """Scenario B: Sensor 1 disconnects (-127C) right in the middle of a valid thermal heat surge."""
        node_id = "stress-node-disconnect-heat"
        t0 = 2000.0

        # Initial baseline with DS18B20 dither
        for i in range(1, 6):
            dither = 0.0625 if (i % 2 == 0) else -0.0625
            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 25.0 + dither,
                "sensor_1_valid": True,
                "sensor_2_c": 25.0 + dither,
                "sensor_2_valid": True,
                "sensor_3_c": 25.0 - dither,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            self._feed(payload, t0 + (i * 2.0))

        # Concordant heat surge begins: S2 and S3 jump to 35C, but S1 disconnects to -127C
        surge_disconnect_payload = {
            "node_id": node_id,
            "seq": 6,
            "uptime_ms": 12000,
            "sensor_1_c": -127.0,
            "sensor_1_valid": False,
            "sensor_2_c": 35.0,
            "sensor_2_valid": True,
            "sensor_3_c": 35.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h, t, n = self._feed(surge_disconnect_payload, t0 + 12.0)

        # Safety Invariant: Hardware fault (-127C) must NEVER be masked by real event
        self.assertEqual(h.final_decision, Decision.SENSOR_FAULT)
        self.assertIn("Hardware safety invariant enforced", h.arbiter_reason)
        self.assertTrue(
            any("sensor_1" in r.lower() and ("-127" in r or "invalid" in r) for r in h.reasons)
        )

    def test_device_reboot_during_active_streaming(self):
        """Scenario C: Node reboots mid-stream (seq reset to 1, uptime < 5000ms, nominal temps)."""
        node_id = "stress-node-reboot"
        t0 = 3000.0

        # Stream 30 packets normally with quantization dither
        for i in range(1, 31):
            dither = 0.0625 if (i % 2 == 0) else -0.0625
            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 24.5 + dither,
                "sensor_1_valid": True,
                "sensor_2_c": 24.5 - dither,
                "sensor_2_valid": True,
                "sensor_3_c": 24.5 + dither,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h, _, _ = self._feed(payload, t0 + (i * 2.0))
            self.assertEqual(h.final_decision, Decision.NORMAL)

        # Reboot packet: seq resets to 1, uptime resets to 600ms
        reboot_payload = {
            "node_id": node_id,
            "seq": 1,
            "uptime_ms": 600,
            "sensor_1_c": 24.5,
            "sensor_1_valid": True,
            "sensor_2_c": 24.5,
            "sensor_2_valid": True,
            "sensor_3_c": 24.5,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h_reboot, _, n_reboot = self._feed(reboot_payload, t0 + 64.0)

        # Must be treated as internal lifecycle diagnostic, NOT transport failure!
        self.assertTrue(n_reboot.get("is_reconnect"))
        self.assertEqual(n_reboot.get("status"), "RECONNECTED")
        self.assertNotEqual(h_reboot.final_decision, Decision.NETWORK_FAULT)
        self.assertIn(h_reboot.final_decision, (Decision.NORMAL, Decision.UNCERTAIN))
        # Reason should capture the lifecycle event
        self.assertTrue(any("Node reconnection detected" in r for r in h_reboot.reasons))

        # Subsequent packet arrives contiguously at seq 2
        post_reboot_payload = {
            "node_id": node_id,
            "seq": 2,
            "uptime_ms": 2600,
            "sensor_1_c": 24.5 + 0.0625,
            "sensor_1_valid": True,
            "sensor_2_c": 24.5 - 0.0625,
            "sensor_2_valid": True,
            "sensor_3_c": 24.5,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h_post, _, n_post = self._feed(post_reboot_payload, t0 + 66.0)
        self.assertEqual(h_post.final_decision, Decision.NORMAL)
        self.assertEqual(n_post.get("sequence_gap"), 0)
        self.assertFalse(n_post.get("is_reconnect"))

    def test_repeated_rapid_spike_cycles(self):
        """Scenario D: Repeated rapid transient spikes (spike on 1 step, recover next, repeat)."""
        node_id = "stress-node-rapid-spikes"
        t0 = 4000.0

        # Baseline setup with dither
        for i in range(1, 6):
            dither = 0.0625 if (i % 2 == 0) else -0.0625
            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 23.0 + dither,
                "sensor_1_valid": True,
                "sensor_2_c": 23.0 - dither,
                "sensor_2_valid": True,
                "sensor_3_c": 23.0 + dither,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            self._feed(payload, t0 + (i * 2.0))

        # Rapid cycles of spike -> recover -> spike -> recover
        spike_steps = [6, 8, 10]

        for s_step in spike_steps:
            spike_payload = {
                "node_id": node_id,
                "seq": s_step,
                "uptime_ms": s_step * 2000,
                "sensor_1_c": 25.8,  # +2.8C acute unilateral jump
                "sensor_1_valid": True,
                "sensor_2_c": 23.0,
                "sensor_2_valid": True,
                "sensor_3_c": 23.0,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h_s, t_s, _ = self._feed(spike_payload, t0 + (s_step * 2.0))
            # Every spike must be detected as anomaly (SENSOR_FAULT or UNCERTAIN)
            self.assertIn(h_s.final_decision, (Decision.SENSOR_FAULT, Decision.UNCERTAIN))

            # Recovery step
            r_step = s_step + 1
            rec_payload = {
                "node_id": node_id,
                "seq": r_step,
                "uptime_ms": r_step * 2000,
                "sensor_1_c": 23.0,  # Returned to nominal
                "sensor_1_valid": True,
                "sensor_2_c": 23.0,
                "sensor_2_valid": True,
                "sensor_3_c": 23.0,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h_r, t_r, _ = self._feed(rec_payload, t0 + (r_step * 2.0))
            # During transient recovery step, decision is UNCERTAIN (recovering) or NORMAL
            self.assertIn(h_r.final_decision, (Decision.UNCERTAIN, Decision.NORMAL))

    def test_concordant_multisensor_drift_vs_unilateral_drift(self):
        """Scenario E: Concordant environmental warming must NOT be diagnosed as unilateral sensor fault."""
        t0 = 5000.0

        # 1. Unilateral drift on node A
        node_a = "stress-node-unilateral"
        for i in range(1, 25):
            payload = {
                "node_id": node_a,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 25.0 + (i * 0.12),  # +2.88C drift
                "sensor_1_valid": True,
                "sensor_2_c": 25.0,
                "sensor_2_valid": True,
                "sensor_3_c": 25.0,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h_a, t_a, _ = self._feed(payload, t0 + (i * 2.0))
        # S1 unilateral drift detected
        self.assertTrue(
            t_a.get("drift_detected")
            or "sensor_1" in t_a.get("drift_sensors", [])
            or h_a.final_decision in (Decision.SENSOR_FAULT, Decision.UNCERTAIN)
        )
        self.assertNotEqual(h_a.final_decision, Decision.NORMAL)

        # 2. Concordant multi-sensor drift on node B (all 3 sensors warm together)
        node_b = "stress-node-concordant"
        t0_b = 6000.0
        for i in range(1, 25):
            payload = {
                "node_id": node_b,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 25.0 + (i * 0.12),
                "sensor_1_valid": True,
                "sensor_2_c": 25.0 + (i * 0.12),
                "sensor_2_valid": True,
                "sensor_3_c": 25.0 + (i * 0.12),
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h_b, t_b, _ = self._feed(payload, t0_b + (i * 2.0))

        # Peer consensus delta is zero! No unilateral sensor drift
        drift_sensors = t_b.get("drift_sensors", [])
        self.assertNotIn("sensor_1", drift_sensors)
        self.assertNotIn("sensor_2", drift_sensors)
        self.assertNotIn("sensor_3", drift_sensors)
        self.assertNotEqual(h_b.final_decision, Decision.SENSOR_FAULT)

    def test_long_duration_stable_streaming(self):
        """Scenario F: 500 consecutive nominal packets must operate with bounded memory and 0 false alarms."""
        node_id = "stress-node-long-stream"
        t0 = 7000.0

        for i in range(1, 501):
            # Realistic DS18B20 quantization dither across all three channels
            dither1 = 0.0625 if (i % 2 == 0) else -0.0625
            dither2 = 0.0625 if ((i // 2) % 2 == 0) else -0.0625
            dither3 = 0.0625 if ((i // 3) % 2 == 0) else -0.0625

            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 24.0 + dither1,
                "sensor_1_valid": True,
                "sensor_2_c": 24.0 + dither2,
                "sensor_2_valid": True,
                "sensor_3_c": 24.0 + dither3,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            h, t, n = self._feed(payload, t0 + (i * 2.0))

            # Every packet must be NORMAL
            self.assertEqual(h.final_decision, Decision.NORMAL, f"False alarm at step {i}")

        # Verify bounded memory queues
        node_state = self.temporal_engine.nodes[node_id]
        s1_tracker = node_state.sensors["sensor_1"]
        self.assertLessEqual(len(s1_tracker.history), 50)
        # CUSUM accumulators must remain near zero
        self.assertAlmostEqual(s1_tracker.cusum_pos, 0.0, places=2)
        self.assertAlmostEqual(s1_tracker.cusum_neg, 0.0, places=2)

    def test_severe_transport_jitter_and_stale_timeout(self):
        """Scenario G: Jitter and stale arrival (>5.0s) triggers NETWORK_FAULT, followed by recovery."""
        node_id = "stress-node-jitter"
        t0 = 10000.0

        # Normal packet 1
        p1 = {
            "node_id": node_id,
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 22.0,
            "sensor_1_valid": True,
            "sensor_2_c": 22.0,
            "sensor_2_valid": True,
            "sensor_3_c": 22.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        self._feed(p1, t0 + 2.0)

        # Packet 2 arrives with 7.0s delay (stale threshold is 5.0s)
        p2 = {
            "node_id": node_id,
            "seq": 2,
            "uptime_ms": 9000,
            "sensor_1_c": 22.0,
            "sensor_1_valid": True,
            "sensor_2_c": 22.0,
            "sensor_2_valid": True,
            "sensor_3_c": 22.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h2, _, n2 = self._feed(p2, t0 + 9.0)
        self.assertTrue(n2.get("is_stale"))
        self.assertEqual(n2.get("status"), "STALE")
        self.assertEqual(h2.final_decision, Decision.NETWORK_FAULT)

        # Packet 3 arrives normally 2.0s later
        p3 = {
            "node_id": node_id,
            "seq": 3,
            "uptime_ms": 11000,
            "sensor_1_c": 22.0,
            "sensor_1_valid": True,
            "sensor_2_c": 22.0,
            "sensor_2_valid": True,
            "sensor_3_c": 22.0,
            "sensor_3_valid": True,
            "is_simulated": True,
        }
        h3, _, n3 = self._feed(p3, t0 + 11.0)
        self.assertFalse(n3.get("is_stale"))
        self.assertEqual(h3.final_decision, Decision.NORMAL)

    def test_graceful_degradation_two_sensor_fallback(self):
        """Scenario H: When Sensor 3 fails, system degrades gracefully to 2-sensor cross-validation."""
        node_id = "stress-node-degrade"
        t0 = 12000.0

        # Normal 3-sensor baseline
        for i in range(1, 6):
            dither = 0.0625 if (i % 2 == 0) else -0.0625
            payload = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 26.0 + dither,
                "sensor_1_valid": True,
                "sensor_2_c": 26.0 - dither,
                "sensor_2_valid": True,
                "sensor_3_c": 26.0 + dither,
                "sensor_3_valid": True,
                "is_simulated": True,
            }
            self._feed(payload, t0 + (i * 2.0))

        # Step 6: Sensor 3 wire breaks (-127C, invalid)
        drop_s3_payload = {
            "node_id": node_id,
            "seq": 6,
            "uptime_ms": 12000,
            "sensor_1_c": 26.0,
            "sensor_1_valid": True,
            "sensor_2_c": 26.0,
            "sensor_2_valid": True,
            "sensor_3_c": -127.0,
            "sensor_3_valid": False,
            "is_simulated": True,
        }
        h_drop, _, _ = self._feed(drop_s3_payload, t0 + 12.0)
        self.assertEqual(h_drop.final_decision, Decision.SENSOR_FAULT)

        # Subsequent steps: S3 is omitted / invalid, but S1 and S2 continue running
        for i in range(7, 12):
            p = {
                "node_id": node_id,
                "seq": i,
                "uptime_ms": i * 2000,
                "sensor_1_c": 26.0,
                "sensor_1_valid": True,
                "sensor_2_c": 26.0,
                "sensor_2_valid": True,
                "sensor_3_c": -127.0,
                "sensor_3_valid": False,
                "is_simulated": True,
            }
            h, _, _ = self._feed(p, t0 + (i * 2.0))
            # System correctly isolates S3 as faulty while not crashing S1/S2 operations
            self.assertEqual(h.final_decision, Decision.SENSOR_FAULT)
            self.assertTrue(
                any("sensor_3" in r.lower() and ("-127" in r or "invalid" in r) for r in h.reasons)
            )


if __name__ == "__main__":
    unittest.main()

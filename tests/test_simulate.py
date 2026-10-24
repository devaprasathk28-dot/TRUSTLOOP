"""Automated unit and integration tests for TRUSTLOOP software sensor simulator."""

import gc
import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app.gateway import initialise_database, validate_payload
from app.reliability import Decision, ReliabilityEngine
from app.simulate import SensorSimulator, SimulatorScenario, simulator


class TestSensorSimulator(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = Path(self.temp_dir.name) / "test_trustloop.db"
        self.db_patch = patch("app.gateway.DB_PATH", self.test_db_path)
        self.db_patch.start()
        initialise_database()
        from app.gateway import reliability_engine
        reliability_engine.nodes.clear()
        self.sim = SensorSimulator(node_id="sim-node-01", base_temp_c=24.5, default_interval_s=2.0)

    def tearDown(self):
        self.sim.stop()
        self.db_patch.stop()
        gc.collect()
        self.temp_dir.cleanup()

    def test_schema_compatibility_all_scenarios(self):
        """All 5 scenarios must generate payloads compliant with the existing gateway schema."""
        for scenario in SimulatorScenario:
            payload = self.sim.generate_sample(scenario=scenario)
            self.assertEqual(payload["node_id"], "sim-node-01")
            self.assertIn("seq", payload)
            self.assertIn("uptime_ms", payload)
            self.assertIn("sensor_1_c", payload)
            self.assertIn("sensor_1_valid", payload)
            self.assertIn("sensor_2_c", payload)
            self.assertIn("sensor_2_valid", payload)
            self.assertTrue(payload["is_simulated"])
            self.assertEqual(payload["scenario"], scenario.value)

            status, reason = validate_payload(payload)
            self.assertIn(status, ("VALID", "WARNING"))
            self.assertNotEqual(status, "INVALID", f"Scenario {scenario} produced invalid schema: {reason}")

    def test_scenario_normal(self):
        """Normal scenario produces closely agreeing dual sensors with high reliability score."""
        self.sim.set_scenario(SimulatorScenario.NORMAL)
        msg_id, assessment = self.sim.step()

        self.assertGreaterEqual(msg_id, 1)
        self.assertEqual(assessment.decision, Decision.NORMAL)
        self.assertGreaterEqual(assessment.reliability_score, 90.0)
        self.assertIn("passed", assessment.primary_reason.lower())

    def test_scenario_drift(self):
        """Drift scenario gradually increases sensor 1 deviation until threshold is exceeded."""
        self.sim.set_scenario(SimulatorScenario.DRIFT)

        assessments = []
        for _ in range(8):
            _, assess = self.sim.step()
            assessments.append(assess)

        # Early steps may still be close, but by step 8 divergence (8 * 0.40C = 3.2C) exceeds 2.0C
        final_assessment = assessments[-1]
        self.assertIn(final_assessment.decision, (Decision.UNCERTAIN, Decision.SENSOR_FAULT))
        self.assertTrue(any("disagree" in r.lower() or "delta" in r.lower() for r in final_assessment.reasons))

    def test_scenario_flatline(self):
        """Flatline holds sensor 1 constant while sensor 2 varies, triggering flatline detection."""
        self.sim.set_scenario(SimulatorScenario.FLATLINE)
        base_time = 1000000.0

        assessments = []
        for i in range(12):
            # Advance timestamps by 2s per step to satisfy 15s min_flatline_duration
            t = base_time + (i * 2.0)
            _, assess = self.sim.step(received_timestamp=t)
            assessments.append(assess)

        # After 10+ samples spanning > 15s, flatline check must detect frozen sensor 1
        flatline_detected = any(
            any(c.name == "flatline_sensor_1" and not c.passed for c in a.checks)
            for a in assessments
        )
        self.assertTrue(flatline_detected, "Flatline on sensor 1 was not detected across 12 samples")

    def test_scenario_missing_data(self):
        """Missing scenario produces packet sequence skips and intermittent sensor dropouts."""
        self.sim.set_scenario(SimulatorScenario.MISSING)

        assessments = []
        for _ in range(7):
            _, assess = self.sim.step()
            assessments.append(assess)

        # Verify that either sequence jump was flagged or invalid sensor reading was reported
        penalties_found = any(
            any(c.name in ("sequence_continuity", "sensor_1_limits") and not c.passed for c in a.checks)
            for a in assessments
        )
        self.assertTrue(penalties_found, "Missing scenario did not trigger continuity or sensor limit penalties")

    def test_scenario_disagreement(self):
        """Disagreement scenario generates sensor difference exceeding the 2.0C threshold."""
        self.sim.set_scenario(SimulatorScenario.DISAGREEMENT)
        _, assessment = self.sim.step()

        self.assertIn(assessment.decision, (Decision.UNCERTAIN, Decision.SENSOR_FAULT))
        agreement_checks = [c for c in assessment.checks if c.name == "sensor_agreement"]
        self.assertTrue(len(agreement_checks) > 0)
        self.assertFalse(agreement_checks[0].passed)
        self.assertIn("exceeds threshold", agreement_checks[0].reason)

    def test_simulation_labeling_backward_compatibility(self):
        """Simulated records are stored with is_simulated=True in raw_payload without schema break."""
        msg_id, _ = self.sim.step(SimulatorScenario.NORMAL)

        conn = sqlite3.connect(self.test_db_path)
        try:
            row = conn.execute(
                "SELECT node_id, raw_payload FROM sensor_messages WHERE id = ?", (msg_id,)
            ).fetchone()
            self.assertIsNotNone(row)
            self.assertEqual(row[0], "sim-node-01")
            parsed = json.loads(row[1])
            self.assertIn("is_simulated", parsed)
            self.assertTrue(parsed["is_simulated"])
        finally:
            conn.close()

    def test_physical_device_preservation(self):
        """Simulated records for node-01 must not falsely mark physical hardware as online."""
        from datetime import datetime, timezone, timedelta
        from app.api import get_devices, get_overview

        # Insert historical physical telemetry that is 10 minutes old (> 60s offline)
        old_time = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        conn = sqlite3.connect(self.test_db_path)
        try:
            conn.execute("""
                INSERT INTO sensor_messages (
                    received_at, topic, node_id, sequence_number, uptime_ms,
                    sensor_1_c, sensor_1_valid, sensor_2_c, sensor_2_valid,
                    validation_status, validation_reason, raw_payload
                ) VALUES (?, 'trustloop/node-01/raw', 'node-01', 1, 1000, 24.0, 1, 24.1, 1, 'VALID', 'ok', '{"node_id":"node-01"}')
            """, (old_time,))
            conn.commit()
        finally:
            conn.close()

        # Generate fresh simulated telemetry right now for node-01
        with patch("app.api.DB_PATH", self.test_db_path):
            self.sim.step(SimulatorScenario.NORMAL)

            # In devices list, node-01 has physical records, so its online status must remain False
            devices = get_devices()
            node_01 = next((d for d in devices if d.node_id == "node-01"), None)
            self.assertIsNotNone(node_01)
            self.assertFalse(node_01.is_online, "Physical hardware was falsely marked online by simulated telemetry!")

            # In overview, online_devices should still be 0
            overview = get_overview()
            self.assertEqual(overview.online_devices, 0)
            self.assertFalse(overview.is_live_data)

    def test_simulation_isolation_full_regression(self):
        """Seed physical node-01 history, run simulation, and verify complete isolation."""
        from datetime import datetime, timezone, timedelta
        from app.api import get_devices, get_overview, get_telemetry, get_events, get_assessments
        from app.gateway import reliability_engine, ingest_payload

        # 1. Seed physical hardware state in reliability engine
        phys_payload_1 = {
            "node_id": "node-01",
            "seq": 100,
            "uptime_ms": 50000,
            "sensor_1_c": 24.2,
            "sensor_1_valid": True,
            "sensor_2_c": 24.3,
            "sensor_2_valid": True,
        }
        phys_time = (datetime.now(timezone.utc) - timedelta(minutes=15)).timestamp()
        ingest_payload(phys_payload_1, topic="trustloop/node-01/raw", received_timestamp=phys_time)

        # Verify physical state in reliability engine
        self.assertIn("node-01", reliability_engine.nodes)
        phys_state = reliability_engine.nodes["node-01"]
        self.assertEqual(phys_state.last_seq, 100)
        self.assertEqual(phys_state.last_uptime_ms, 50000)

        # 2. Run simulation using default sim-node-01 AND simulation targeting node-01 explicitly
        sim_default = SensorSimulator(node_id="sim-node-01")
        sim_default.step(SimulatorScenario.NORMAL)

        sim_explicit_node01 = SensorSimulator(node_id="node-01")
        sim_explicit_node01.step(SimulatorScenario.DRIFT)

        # 3. Verify physical node-01 reliability engine state is completely UNTOUCHED
        self.assertEqual(phys_state.last_seq, 100, "Physical node-01 sequence was corrupted by simulation!")
        self.assertEqual(phys_state.last_uptime_ms, 50000, "Physical node-01 uptime was corrupted by simulation!")

        # 4. Ingest next physical packet (seq 101, uptime 52000)
        phys_payload_2 = {
            "node_id": "node-01",
            "seq": 101,
            "uptime_ms": 52000,
            "sensor_1_c": 24.25,
            "sensor_1_valid": True,
            "sensor_2_c": 24.32,
            "sensor_2_valid": True,
        }
        _, assess_phys = ingest_payload(
            phys_payload_2, topic="trustloop/node-01/raw", received_timestamp=phys_time + 2.0
        )
        self.assertEqual(assess_phys.decision, Decision.NORMAL)
        self.assertEqual(reliability_engine.nodes["node-01"].last_seq, 101)

        # 5. Verify API view isolation
        with patch("app.api.DB_PATH", self.test_db_path):
            overview = get_overview()
            self.assertEqual(overview.online_devices, 0, "Physical device was marked online while offline!")
            self.assertFalse(overview.is_live_data)
            self.assertGreaterEqual(overview.simulated_records_count, 2)
            self.assertEqual(overview.physical_records_count, 2)

            # Telemetry source filtering
            all_telem = get_telemetry()
            phys_telem = get_telemetry(source="physical")
            sim_telem = get_telemetry(source="simulated")
            self.assertEqual(len(phys_telem), 2)
            self.assertEqual(len(sim_telem), 2)
            self.assertEqual(len(all_telem), 4)

            # Events source filtering
            all_events = get_events()
            phys_events = get_events(source="physical")
            sim_events = get_events(source="simulated")
            self.assertEqual(len(phys_events), 2)
            self.assertEqual(len(sim_events), 2)
            self.assertEqual(len(all_events), 4)

            # Assessments source filtering
            phys_assess = get_assessments(source="physical")
            sim_assess = get_assessments(source="simulated")
            self.assertEqual(len(phys_assess), 2)
            self.assertEqual(len(sim_assess), 2)

    def test_start_stop_lifecycle(self):
        """Simulator lifecycle controls start, stop, idempotent calls, and status inspection."""
        sim = SensorSimulator(node_id="lifecycle-node", default_interval_s=0.1)
        self.assertFalse(sim.get_status()["running"])

        # Start background loop
        status = sim.start(scenario=SimulatorScenario.NORMAL, interval_s=0.05)
        self.assertTrue(status["running"])

        # Duplicate start call is idempotent
        status2 = sim.start(scenario=SimulatorScenario.NORMAL, interval_s=0.05)
        self.assertTrue(status2["running"])

        # Allow 2 steps to run
        time.sleep(0.15)
        st = sim.get_status()
        self.assertGreaterEqual(st["step_count"], 1)

        # Stop background loop
        stop_status = sim.stop()
        self.assertFalse(stop_status["running"])

        # Reset counters
        sim.reset()
        reset_status = sim.get_status()
        self.assertEqual(reset_status["step_count"], 0)
        self.assertEqual(reset_status["seq"], 0)

    def test_count_limited_simulation(self):
        """Simulation with count parameter automatically stops after specified steps."""
        sim = SensorSimulator(node_id="count-node", default_interval_s=0.05)
        sim.start(scenario=SimulatorScenario.NORMAL, interval_s=0.05, count=3)

        # Wait for worker thread to complete 3 samples
        sim._thread.join(timeout=2.0)
        status = sim.get_status()
        self.assertFalse(status["running"])
        self.assertEqual(status["step_count"], 3)

    def test_all_five_scenarios_decision_trace(self):
        """Verify bounded runs across all 5 scenarios produce expected decisions and explainable reasons."""
        from app.gateway import reliability_engine

        # 1. Normal: continuous high score
        self.sim.reset()
        reliability_engine.nodes.clear()
        for i in range(1, 13):
            _, a = self.sim.step(scenario=SimulatorScenario.NORMAL, received_timestamp=1000.0 + i * 2.0)
            self.assertEqual(a.decision, Decision.NORMAL)
            self.assertGreaterEqual(a.reliability_score, 90.0)

        # 2. Drift: starts normal, diverges into UNCERTAIN as delta exceeds 2.0°C
        self.sim.reset()
        reliability_engine.nodes.clear()
        drift_decisions = []
        for i in range(1, 13):
            _, a = self.sim.step(scenario=SimulatorScenario.DRIFT, received_timestamp=2000.0 + i * 2.0)
            drift_decisions.append(a.decision)
        self.assertEqual(drift_decisions[0], Decision.NORMAL)
        self.assertIn(Decision.UNCERTAIN, drift_decisions[5:])

        # 3. Flatline: declares SENSOR FAULT once 10-sample window is met
        self.sim.reset()
        reliability_engine.nodes.clear()
        flatline_decisions = []
        for i in range(1, 13):
            _, a = self.sim.step(scenario=SimulatorScenario.FLATLINE, received_timestamp=3000.0 + i * 2.0)
            flatline_decisions.append(a.decision)
        self.assertEqual(flatline_decisions[0], Decision.NORMAL)
        self.assertEqual(flatline_decisions[-1], Decision.SENSOR_FAULT)

        # 4. Missing: captures packet gaps and sensor drops
        self.sim.reset()
        reliability_engine.nodes.clear()
        missing_decisions = []
        for i in range(1, 13):
            _, a = self.sim.step(scenario=SimulatorScenario.MISSING, received_timestamp=4000.0 + i * 2.0)
            missing_decisions.append(a.decision)
        self.assertIn(Decision.UNCERTAIN, missing_decisions)
        self.assertIn(Decision.SENSOR_FAULT, missing_decisions)

        # 5. Disagreement: consistent UNCERTAIN due to uncorroborated ~5.5°C divergence
        self.sim.reset()
        reliability_engine.nodes.clear()
        for i in range(1, 13):
            _, a = self.sim.step(scenario=SimulatorScenario.DISAGREEMENT, received_timestamp=5000.0 + i * 2.0)
            self.assertEqual(a.decision, Decision.UNCERTAIN)
            self.assertEqual(a.reliability_score, 60.0)
            self.assertIn("disagree", a.primary_reason.lower())


if __name__ == "__main__":
    unittest.main()


import gc
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api import app
from app.gateway import initialise_database, ingest_payload, ingest_raw, reliability_engine


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create an isolated temporary SQLite database for API test suite
        cls.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.test_db_path = Path(cls.temp_dir.name) / "test_api_trustloop.db"
        cls.api_db_patch = patch("app.api.DB_PATH", cls.test_db_path)
        cls.gw_db_patch = patch("app.gateway.DB_PATH", cls.test_db_path)
        cls.api_db_patch.start()
        cls.gw_db_patch.start()

        # Initialise empty schema
        initialise_database()
        reliability_engine.nodes.clear()

        # Seed deterministic test records:
        # 1. Valid physical node-01 message (NORMAL)
        ingest_payload(
            {
                "node_id": "node-01",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 24.5,
                "sensor_1_valid": True,
                "sensor_2_c": 24.6,
                "sensor_2_valid": True,
                "is_simulated": False,
            },
            topic="trustloop/node-01/raw",
            received_timestamp=1000000.0,
        )

        # 2. Physical sensor fault reading (SENSOR FAULT)
        ingest_payload(
            {
                "node_id": "node-01",
                "seq": 2,
                "uptime_ms": 3000,
                "sensor_1_c": -127.0,
                "sensor_1_valid": False,
                "sensor_2_c": 24.6,
                "sensor_2_valid": True,
                "is_simulated": False,
            },
            topic="trustloop/node-01/raw",
            received_timestamp=1000002.0,
        )

        # 3. Malformed JSON message (INVALID, UNCERTAIN)
        ingest_raw(
            '{invalid_json: true, "node_id": "node-01"',
            topic="trustloop/node-01/raw",
            received_timestamp=1000004.0,
        )

        # 4. Simulated normal reading (NORMAL, is_simulated=True)
        ingest_payload(
            {
                "node_id": "sim-node-01",
                "seq": 1,
                "uptime_ms": 1000,
                "sensor_1_c": 25.0,
                "sensor_1_valid": True,
                "sensor_2_c": 25.1,
                "sensor_2_valid": True,
                "is_simulated": True,
            },
            topic="trustloop/sim-node-01/raw",
            received_timestamp=1000006.0,
        )

    @classmethod
    def tearDownClass(cls):
        cls.api_db_patch.stop()
        cls.gw_db_patch.stop()
        gc.collect()
        cls.temp_dir.cleanup()

    def setUp(self):
        self.client = TestClient(app)

    def test_health_endpoint(self):
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["database_connected"])
        self.assertGreaterEqual(data["total_messages"], 1)

    def test_overview_endpoint(self):
        resp = self.client.get("/api/overview")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("gateway_status", data)
        self.assertIn("total_devices", data)
        self.assertIn("assessments_breakdown", data)
        self.assertIn("NORMAL", data["assessments_breakdown"])
        self.assertIn("SENSOR FAULT", data["assessments_breakdown"])

    def test_devices_endpoint(self):
        resp = self.client.get("/api/devices")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, list)
        if len(data) > 0:
            dev = data[0]
            self.assertIn("node_id", dev)
            self.assertIn("is_online", dev)
            self.assertIn("total_messages", dev)

    def test_device_detail_not_found(self):
        resp = self.client.get("/api/devices/non-existent-device-xyz")
        self.assertEqual(resp.status_code, 404)

    def test_telemetry_endpoint(self):
        resp = self.client.get("/api/telemetry?limit=5")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, list)
        if len(data) > 0:
            pt = data[0]
            self.assertIn("id", pt)
            self.assertIn("received_at", pt)
            self.assertIn("is_valid_reading", pt)

    def test_telemetry_three_sensor_serialization(self):
        """Verify that when 3-sensor data is ingested, /api/telemetry and /api/devices expose sensor 3."""
        from app.gateway import ingest_payload
        ingest_payload(
            {
                "node_id": "test-node-3s",
                "seq": 101,
                "uptime_ms": 5000,
                "sensor_1_c": 26.1,
                "sensor_1_valid": True,
                "sensor_2_c": 26.2,
                "sensor_2_valid": True,
                "sensor_3_c": 26.0,
                "sensor_3_valid": True,
                "is_simulated": False,
            },
            topic="trustloop/test-node-3s/raw",
            received_timestamp=1000010.0,
        )
        resp = self.client.get("/api/telemetry?node_id=test-node-3s&limit=1")
        self.assertEqual(resp.status_code, 200)
        pts = resp.json()
        self.assertEqual(len(pts), 1)
        self.assertEqual(pts[0]["sensor_1_c"], 26.1)
        self.assertEqual(pts[0]["sensor_2_c"], 26.2)
        self.assertEqual(pts[0]["sensor_3_c"], 26.0)
        self.assertTrue(pts[0]["sensor_3_valid"])

        # Also check /api/devices
        resp_dev = self.client.get("/api/devices/test-node-3s")
        self.assertEqual(resp_dev.status_code, 200)
        dev = resp_dev.json()
        self.assertEqual(dev["sensor_3_c"], 26.0)
        self.assertTrue(dev["sensor_3_valid"])

    def test_reliability_assessments_endpoint(self):
        resp = self.client.get("/api/reliability/assessments?limit=5")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, list)
        if len(data) > 0:
            item = data[0]
            self.assertIn("decision", item)
            self.assertIn("reliability_score", item)
            self.assertIn("primary_reason", item)
            self.assertEqual(item["score_type"], "rule_based_heuristic")

    def test_events_endpoint(self):
        resp = self.client.get("/api/events?limit=10")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIsInstance(data, list)
        if len(data) > 0:
            ev = data[0]
            self.assertIn("raw_payload", ev)
            self.assertIn("validation_status", ev)

    def test_events_endpoint_malformed_json_primary_diagnostic(self):
        resp = self.client.get("/api/events?validation_status=INVALID")
        self.assertEqual(resp.status_code, 200)
        events = resp.json()
        malformed_events = [
            e for e in events
            if e.get("validation_status") == "INVALID"
            and "malformed" in (e.get("validation_reason") or "").lower()
        ]
        self.assertEqual(len(malformed_events), 1)
        for ev in malformed_events:
            # Primary diagnostic must display the JSON parsing error, NOT missing node_id
            self.assertIn("malformed", ev["primary_reason"].lower())
            self.assertNotEqual(ev["primary_reason"], "Missing or invalid node_id")

    def test_assessments_endpoint_malformed_json_primary_diagnostic(self):
        resp = self.client.get("/api/reliability/assessments?decision=UNCERTAIN")
        self.assertEqual(resp.status_code, 200)
        assessments = resp.json()
        malformed_assessments = [
            a for a in assessments
            if a.get("validation_status") == "INVALID"
            and "malformed" in (a.get("primary_reason") or "").lower()
        ]
        self.assertEqual(len(malformed_assessments), 1)
        for a in malformed_assessments:
            self.assertEqual(a["decision"], "UNCERTAIN")
            self.assertTrue(a["is_ingestion_fault"])
            self.assertNotEqual(a["primary_reason"], "Missing or invalid node_id")
            self.assertIn("malformed", a["primary_reason"].lower())

            # Reasons must not report physical/missing node_id rule
            for r in a.get("reasons", []):
                self.assertNotIn("missing or invalid node_id", r.lower())

            # Rule checks must NOT report node_id_validity failure
            checks = a.get("diagnostics", {}).get("checks", [])
            check_names = [c["name"] for c in checks]
            self.assertNotIn("node_id_validity", check_names)

    def test_system_status_endpoint(self):
        resp = self.client.get("/api/system/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["api_version"], "1.0.0")
        self.assertIn("database_size_bytes", data)
        self.assertIn("online_threshold_seconds", data)
        # Ensure passwords or secrets are NOT leaked
        self.assertNotIn("password", str(data).lower())

    def test_simulator_status_endpoint(self):
        resp = self.client.get("/api/simulator/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("running", data)
        self.assertIn("scenario", data)
        self.assertIn("node_id", data)
        self.assertIn("interval_s", data)

    def test_simulator_step_endpoint(self):
        resp = self.client.post(
            "/api/simulator/step",
            json={"scenario": "normal", "node_id": "test-api-sim"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("message_id", data)
        self.assertIn("payload", data)
        self.assertIn("assessment", data)
        self.assertTrue(data["payload"]["is_simulated"])
        self.assertEqual(data["payload"]["node_id"], "test-api-sim")

    def test_simulator_start_stop_endpoints(self):
        resp_start = self.client.post(
            "/api/simulator/start",
            json={"scenario": "normal", "interval_s": 0.5, "count": 1},
        )
        self.assertEqual(resp_start.status_code, 200)

        resp_stop = self.client.post("/api/simulator/stop")
        self.assertEqual(resp_stop.status_code, 200)
        self.assertFalse(resp_stop.json()["running"])

    def test_simulator_reset_endpoint(self):
        resp = self.client.post("/api/simulator/reset")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["step_count"], 0)
        self.assertEqual(data["seq"], 0)


if __name__ == "__main__":
    unittest.main()

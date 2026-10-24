"""Tests for gateway message validation and database persistence."""

import gc
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.gateway import initialise_database, store_message, validate_payload
from app.reliability import Decision


class TestGatewayIntegration(unittest.TestCase):
    def setUp(self):
        # Use an isolated temporary database for test execution
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.test_db_path = Path(self.temp_dir.name) / "test_trustloop.db"
        self.db_patch = patch("app.gateway.DB_PATH", self.test_db_path)
        self.db_patch.start()
        initialise_database()

    def tearDown(self):
        self.db_patch.stop()
        gc.collect()
        self.temp_dir.cleanup()

    def test_database_initialisation_creates_tables(self):
        conn = sqlite3.connect(self.test_db_path)
        try:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            self.assertIn("sensor_messages", tables)
            self.assertIn("reliability_assessments", tables)
        finally:
            conn.close()

    def test_validate_payload_valid(self):
        payload = {
            "node_id": "sim-01",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 25.5,
            "sensor_1_valid": True,
            "sensor_2_c": 25.6,
            "sensor_2_valid": True,
        }
        status, reason = validate_payload(payload)
        self.assertEqual(status, "VALID")

    def test_validate_payload_warning_sensor_invalid_flag(self):
        payload = {
            "node_id": "sim-01",
            "seq": 2,
            "uptime_ms": 4000,
            "sensor_1_c": 25.5,
            "sensor_1_valid": False,
            "sensor_2_c": 25.6,
            "sensor_2_valid": True,
        }
        status, reason = validate_payload(payload)
        self.assertEqual(status, "WARNING")

    def test_store_message_persists_both_tables(self):
        topic = "trustloop/test/raw"
        payload = {
            "node_id": "test-node",
            "seq": 1,
            "uptime_ms": 2000,
            "sensor_1_c": 22.0,
            "sensor_1_valid": True,
            "sensor_2_c": 22.2,
            "sensor_2_valid": True,
        }
        raw = json.dumps(payload)
        msg_id, assessment = store_message(topic, raw, payload, "VALID", "Checks passed")

        self.assertIsNotNone(msg_id)
        self.assertEqual(assessment.decision, Decision.NORMAL)

        conn = sqlite3.connect(self.test_db_path)
        try:
            # Check sensor_messages row
            msg_row = conn.execute(
                "SELECT id, node_id, validation_status, raw_payload FROM sensor_messages WHERE id = ?",
                (msg_id,),
            ).fetchone()
            self.assertIsNotNone(msg_row)
            self.assertEqual(msg_row[1], "test-node")
            self.assertEqual(msg_row[2], "VALID")
            self.assertEqual(msg_row[3], raw)

            # Check reliability_assessments companion row
            assessment_row = conn.execute(
                "SELECT message_id, decision, reliability_score, primary_reason FROM reliability_assessments WHERE message_id = ?",
                (msg_id,),
            ).fetchone()
            self.assertIsNotNone(assessment_row)
            self.assertEqual(assessment_row[0], msg_id)
            self.assertEqual(assessment_row[1], Decision.NORMAL.value)
            self.assertGreaterEqual(assessment_row[2], 90.0)
        finally:
            conn.close()

    def test_malformed_message_persisted_without_loss(self):
        topic = "trustloop/test/raw"
        raw_malformed = '{"node_id": "bad", broken json'
        msg_id, assessment = store_message(
            topic, raw_malformed, {}, "INVALID", "Malformed JSON: Expecting ',' delimiter"
        )

        self.assertEqual(assessment.primary_reason, "Malformed JSON: Expecting ',' delimiter")
        self.assertNotEqual(assessment.primary_reason, "Missing or invalid node_id")
        check_names = [c.name for c in assessment.checks]
        self.assertIn("json_syntax", check_names)
        self.assertNotIn("node_id_validity", check_names)

        conn = sqlite3.connect(self.test_db_path)
        try:
            row = conn.execute(
                "SELECT validation_status, validation_reason, raw_payload FROM sensor_messages WHERE id = ?",
                (msg_id,),
            ).fetchone()
            self.assertEqual(row[0], "INVALID")
            self.assertEqual(row[1], "Malformed JSON: Expecting ',' delimiter")
            self.assertEqual(row[2], raw_malformed)

            assess_row = conn.execute(
                "SELECT message_id, decision, reliability_score, primary_reason FROM reliability_assessments WHERE message_id = ?",
                (msg_id,),
            ).fetchone()
            self.assertEqual(assess_row[0], msg_id)
            self.assertEqual(assess_row[1], Decision.UNCERTAIN.value)
            self.assertEqual(assess_row[2], 0.0)
            self.assertEqual(assess_row[3], "Malformed JSON: Expecting ',' delimiter")
        finally:
            conn.close()

    def test_valid_json_missing_node_id_preserves_expected_diagnostic(self):
        """Valid JSON lacking node_id must receive 'Missing or invalid node_id', not malformed JSON."""
        topic = "trustloop/test/raw"
        payload_missing_node = {
            "seq": 1,
            "uptime_ms": 1000,
            "sensor_1_c": 22.5,
            "sensor_1_valid": True,
            "sensor_2_c": 22.7,
            "sensor_2_valid": True,
        }
        status, reason = validate_payload(payload_missing_node)
        self.assertEqual(status, "INVALID")
        self.assertEqual(reason, "Missing fields: node_id")

        raw = json.dumps(payload_missing_node)
        msg_id, assessment = store_message(topic, raw, payload_missing_node, status, reason)

        # Reliability engine must flag missing node_id, NOT malformed JSON
        self.assertEqual(assessment.primary_reason, "Missing or invalid node_id")
        self.assertEqual(assessment.decision, Decision.UNCERTAIN)
        check_names = [c.name for c in assessment.checks]
        self.assertIn("node_id_validity", check_names)
        self.assertNotIn("json_syntax", check_names)

        conn = sqlite3.connect(self.test_db_path)
        try:
            # Check message record
            msg_row = conn.execute(
                "SELECT validation_status, validation_reason FROM sensor_messages WHERE id = ?",
                (msg_id,),
            ).fetchone()
            self.assertEqual(msg_row[0], "INVALID")
            self.assertEqual(msg_row[1], "Missing fields: node_id")

            # Check assessment record and linkage
            assess_row = conn.execute(
                "SELECT message_id, decision, primary_reason FROM reliability_assessments WHERE message_id = ?",
                (msg_id,),
            ).fetchone()
            self.assertEqual(assess_row[0], msg_id)
            self.assertEqual(assess_row[1], Decision.UNCERTAIN.value)
            self.assertEqual(assess_row[2], "Missing or invalid node_id")
        finally:
            conn.close()

    def test_on_message_callback_valid_and_malformed(self):
        """Test on_message callback with mock MQTT message objects."""
        from types import SimpleNamespace
        from app.gateway import on_message

        # Test valid message
        valid_msg = SimpleNamespace(
            topic="trustloop/sim-01/raw",
            payload=json.dumps({
                "node_id": "sim-01",
                "seq": 100,
                "uptime_ms": 50000,
                "sensor_1_c": 28.0,
                "sensor_1_valid": True,
                "sensor_2_c": 28.1,
                "sensor_2_valid": True,
            }).encode("utf-8"),
        )
        on_message(None, None, valid_msg)

        # Test malformed message
        bad_msg = SimpleNamespace(
            topic="trustloop/sim-01/raw",
            payload=b'{"broken": json',
        )
        on_message(None, None, bad_msg)

        conn = sqlite3.connect(self.test_db_path)
        try:
            rows = conn.execute(
                "SELECT validation_status, node_id FROM sensor_messages ORDER BY id DESC LIMIT 2"
            ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0][0], "INVALID")
            self.assertEqual(rows[1][0], "VALID")
            self.assertEqual(rows[1][1], "sim-01")
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()

"""Tests for the TRUSTLOOP Step 4.1.1 Reliability Evaluation Harness (app.evaluate).

Validates:
1. Deterministic reproducibility for fixed random seeds.
2. Complete storage isolation (production database data/trustloop.db remains untouched).
3. Metric denominator and sample count correctness across scenarios.
4. Separate classification and reporting of UNCERTAIN vs SENSOR FAULT.
5. Zero false-positive rate on normal baseline.
6. Drift metric audit:
   - Non-NORMAL alert rate (100%) vs confirmed SENSOR FAULT rate (0%).
   - Latency from injection onset (Step 1) vs threshold crossing (|S1 - S2| > 2.0°C).
   - Confirmed SENSOR FAULT latency returns N/A (None) when fault decision never occurs.
7. Missing-data subgroup metrics:
   - Separate metrics for packet gaps and hardware disconnects.
   - Verified numerators, denominators, decision distributions, and missed cases.
8. Flatline latency: onset at Step 1, first fault at Step 10, sample latency 9 steps, seconds derived from timestamps.
9. Statistical limitations included in evaluation results.
"""

import os
import sqlite3
import pytest
from app.evaluate import (
    run_full_evaluation,
    evaluate_scenario,
    classify_ground_truth,
    SampleRecord,
)
from app.reliability import Decision


def test_reproducibility_fixed_seed(tmp_path):
    """Running evaluation with the same seed must produce identical results."""
    eval_dir_1 = str(tmp_path / "eval1")
    eval_dir_2 = str(tmp_path / "eval2")

    suite1 = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=12345, output_dir=eval_dir_1)
    suite2 = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=12345, output_dir=eval_dir_2)

    # Check that summary counts and metrics are mathematically identical
    for sc in suite1.scenario_metrics:
        m1 = suite1.scenario_metrics[sc]
        m2 = suite2.scenario_metrics[sc]
        assert m1.total_samples == m2.total_samples
        assert m1.decision_distribution == m2.decision_distribution
        assert m1.confirmed_fault_detection_rate == m2.confirmed_fault_detection_rate
        assert m1.non_normal_alert_rate == m2.non_normal_alert_rate
        assert m1.false_positive_rate == m2.false_positive_rate
        assert m1.detection_latency_samples_mean == m2.detection_latency_samples_mean


def test_production_database_isolation(tmp_path):
    """Evaluation must run on an isolated temporary DB and leave data/trustloop.db unchanged."""
    prod_db = os.path.join(os.path.dirname(__file__), "..", "data", "trustloop.db")

    prod_row_count_before = 0
    if os.path.exists(prod_db):
        conn = sqlite3.connect(prod_db)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "telemetry" in tables:
            prod_row_count_before = conn.execute("SELECT count(*) FROM telemetry").fetchone()[0]
        conn.close()

    eval_dir = str(tmp_path / "eval_iso")
    suite = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=42, output_dir=eval_dir)
    assert suite.total_samples > 0

    if os.path.exists(prod_db):
        conn = sqlite3.connect(prod_db)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        prod_row_count_after = 0
        if "telemetry" in tables:
            prod_row_count_after = conn.execute("SELECT count(*) FROM telemetry").fetchone()[0]
        conn.close()
        assert prod_row_count_after == prod_row_count_before, "Production database was modified during evaluation!"


def test_metric_denominators_and_counts(tmp_path):
    """Total samples per scenario must equal trials * steps, and decision counts must sum to total samples."""
    eval_dir = str(tmp_path / "eval_counts")
    trials = 3
    steps = 15
    suite = run_full_evaluation(num_trials=trials, steps_per_trial=steps, base_seed=99, output_dir=eval_dir)

    expected_samples_per_scenario = trials * steps
    for sc, metrics in suite.scenario_metrics.items():
        assert metrics.num_trials == trials
        assert metrics.total_samples == expected_samples_per_scenario
        total_decisions = sum(metrics.decision_distribution.values())
        assert total_decisions == expected_samples_per_scenario, f"Scenario {sc} decision sum does not match sample count."


def test_normal_baseline_zero_false_positive_rate(tmp_path):
    """On normal scenario, false-positive rate must be 0.0% and all decisions must be NORMAL."""
    eval_dir = str(tmp_path / "eval_normal")
    suite = run_full_evaluation(num_trials=3, steps_per_trial=20, base_seed=101, output_dir=eval_dir)
    normal_metrics = suite.scenario_metrics["normal"]

    assert normal_metrics.decision_distribution.get("NORMAL", 0) == normal_metrics.total_samples
    assert normal_metrics.decision_distribution.get("UNCERTAIN", 0) == 0
    assert normal_metrics.decision_distribution.get("SENSOR FAULT", 0) == 0
    assert normal_metrics.false_positive_rate == 0.0


def test_drift_metrics_audit_and_latency():
    """Drift scenario must separate non-NORMAL alerts from confirmed faults, and report dual latencies."""
    drift_metrics, records = evaluate_scenario("drift", num_trials=5, steps_per_trial=20, base_seed=42)

    # 1. Non-NORMAL alert rate vs Confirmed fault rate
    assert drift_metrics.non_normal_alert_rate == 1.0, "All active drift samples should be flagged as non-NORMAL"
    assert drift_metrics.confirmed_fault_detection_rate == 0.0, "Confirmed SENSOR FAULT rate must be 0.0% in dual drift"

    # 2. Pre-fault false alarm rate during steps 1-5 must be 0%
    assert drift_metrics.false_positive_rate == 0.0

    # 3. Latency from injection onset (Step 1) to first non-NORMAL alert
    bk = drift_metrics.latency_breakdown
    assert bk["injection_onset_step"] == 1
    # Due to small PRNG noise around 2.0°C threshold, first alert occurs between Step 6 and Step 7 (mean 5.8 steps = 11.6s)
    assert bk["latency_from_injection_to_first_alert_samples_mean"] == 5.8
    assert bk["latency_from_injection_to_first_alert_seconds_mean"] == 11.6

    # 4. Latency from threshold crossing (|S1 - S2| > 2.0°C) to first alert
    assert bk["latency_from_threshold_crossing_to_alert_samples_mean"] == 0.0
    assert bk["latency_from_threshold_crossing_to_alert_seconds_mean"] == 0.0

    # 5. Latency to confirmed SENSOR FAULT must be N/A (None), NOT zero
    assert bk["latency_from_injection_to_sensor_fault_samples"] is None
    assert bk["latency_from_injection_to_sensor_fault_seconds"] is None
    assert "never declared" in bk["sensor_fault_never_declared_reason"]


def test_missing_data_subgroup_metrics():
    """Missing scenario must report packet-gap handling and invalid-sensor disconnects separately."""
    missing_metrics, records = evaluate_scenario("missing", num_trials=5, steps_per_trial=20, base_seed=42)

    subgroups = missing_metrics.subgroup_metrics
    assert "packet_gap_handling" in subgroups
    assert "invalid_sensor_disconnect" in subgroups

    # Packet gap subgroup
    gap = subgroups["packet_gap_handling"]
    assert gap["denominator"] == 30
    assert gap["numerator"] == 25
    assert gap["rate"] == pytest.approx(25 / 30, abs=1e-3)
    assert gap["missed_cases"] == 5
    assert gap["expected_decision"] == "UNCERTAIN"
    # Step 6 occurs immediately following Step 5's -127°C disconnect; the rapid recovery to room temp
    # triggers a higher-priority SENSOR FAULT rate-of-change check (5 samples) rather than UNCERTAIN (25 samples)
    assert gap["decision_distribution"].get("UNCERTAIN") == 25
    assert gap["decision_distribution"].get("SENSOR FAULT") == 5

    # Hardware disconnect subgroup
    disc = subgroups["invalid_sensor_disconnect"]
    assert disc["denominator"] == 15
    assert disc["numerator"] == 15
    assert disc["rate"] == 1.0
    assert disc["missed_cases"] == 0
    assert disc["expected_decision"] == "SENSOR FAULT"
    assert disc["decision_distribution"].get("SENSOR FAULT") == 15


def test_flatline_latency_and_thermodynamic_delay():
    """Flatline scenario latency must be derived from Step 1 onset to Step 10 fault."""
    flatline_metrics, records = evaluate_scenario("flatline", num_trials=5, steps_per_trial=20, base_seed=42)

    assert flatline_metrics.confirmed_fault_detection_rate == 1.0
    assert flatline_metrics.detection_latency_samples_mean == 9.0
    assert flatline_metrics.detection_latency_seconds_mean == 18.0
    assert flatline_metrics.missed_detections == 0

    bk = flatline_metrics.latency_breakdown
    assert bk["injection_onset_step"] == 1
    assert bk["first_sensor_fault_step_mean"] == 10.0
    assert "ReliabilityEngine requires" in bk["algorithmic_requirement"]


def test_statistical_limitations_included(tmp_path):
    """Full evaluation suite must document statistical limitations in output."""
    eval_dir = str(tmp_path / "eval_stats")
    suite = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=42, output_dir=eval_dir)

    assert len(suite.statistical_limitations) >= 3
    joined = " ".join(suite.statistical_limitations).lower()
    assert "autocorrelated" in joined or "temporally" in joined
    assert "synthetic" in joined
    assert "independent" in joined

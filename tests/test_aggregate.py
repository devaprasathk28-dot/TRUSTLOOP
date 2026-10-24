"""Tests for the TRUSTLOOP Step 4.2.1 Metric Semantics Audit (app.aggregate).

Validates:
1. Normal baseline metrics:
   - non_normal_alert_rate (counts any decision != NORMAL as an alert false alarm)
   - confirmed_fault_false_positive_rate (counts only confirmed SENSOR FAULT)
2. Ratio-to-percentage consistency:
   - Stored values for ratio metrics must strictly be decimal floats in [0.0, 1.0].
   - Display text must properly format as percentages with '%'.
   - Stored values must never contain unscaled percentage numbers (e.g. 83.3).
3. Latency metadata & sample standard deviation formula:
   - Onset reference, detection criterion, eligible trials, time unit, and aggregation method documented.
   - Standard deviation calculation strictly uses sample standard deviation with Bessel's correction (N - 1).
4. Reconciled sample and trial counts across trial, scenario, and suite levels.
5. Structured N/A metrics and zero-denominator handling with explicit na_reason.
6. Deterministic aggregation for identical inputs.
7. No persistent database mutation during full evaluation runs.
"""

import os
import sqlite3
import pytest
from app.aggregate import (
    MetricValue,
    StatisticalVariation,
    TrialSummary,
    ScenarioAggregate,
    SuiteAggregate,
    aggregate_scenario_samples,
    aggregate_evaluation_suite,
)
from app.evaluate import evaluate_scenario, run_full_evaluation, SampleRecord


def test_normal_baseline_metric_semantics():
    """Normal baseline must explicitly distinguish non-NORMAL alerts from confirmed fault false-positives."""
    metrics, samples = evaluate_scenario("normal", num_trials=5, steps_per_trial=20, base_seed=42)
    agg = aggregate_scenario_samples("normal", samples, interval_s=2.0)

    # 1. Non-NORMAL alert rate
    assert "non_normal_alert_rate" in agg.primary_metrics
    alert_m = agg.primary_metrics["non_normal_alert_rate"]
    assert alert_m.status == "MEASURED"
    assert alert_m.value == 0.0
    assert alert_m.numerator == 0
    assert alert_m.denominator == 100
    assert alert_m.unit == "ratio"
    assert "0.00%" in alert_m.display_text
    assert "operational definition" in alert_m.eligibility_condition.lower()

    # 2. Confirmed fault false-positive rate
    assert "confirmed_fault_false_positive_rate" in agg.primary_metrics
    fault_fp_m = agg.primary_metrics["confirmed_fault_false_positive_rate"]
    assert fault_fp_m.status == "MEASURED"
    assert fault_fp_m.value == 0.0
    assert fault_fp_m.numerator == 0
    assert fault_fp_m.denominator == 100
    assert fault_fp_m.unit == "ratio"
    assert "0.00%" in fault_fp_m.display_text
    assert "confirmed SENSOR FAULT" in fault_fp_m.formula


def test_ratio_to_percentage_consistency(tmp_path):
    """Ratio metrics must store decimal values in [0.0, 1.0] and format as percentages only in display_text."""
    eval_dir = str(tmp_path / "eval_units")
    suite = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=42, output_dir=eval_dir)

    for sc_name, sc_agg in suite.scenario_aggregates.items():
        for m_name, m in sc_agg.primary_metrics.items():
            if m.unit == "ratio" and m.status == "MEASURED":
                assert m.value is not None
                # Value must be decimal ratio in [0.0, 1.0], NEVER raw percentage > 1.0 (unless 1.0)
                assert 0.0 <= m.value <= 1.0, f"Metric {m_name} in {sc_name} stored invalid ratio: {m.value}"
                # Numerator / Denominator must match value
                expected_val = round(float(m.numerator) / float(m.denominator), 4)
                assert m.value == pytest.approx(expected_val, abs=1e-4)
                # Display text must contain '%'
                assert "%" in m.display_text, f"Metric {m_name} display_text lacks '%': {m.display_text}"


def test_latency_metadata_and_sample_std_dev():
    """Latency metrics must document onset reference, detection criterion, and sample std dev formula."""
    drift_metrics, drift_samples = evaluate_scenario("drift", num_trials=5, steps_per_trial=20, base_seed=42)
    agg = aggregate_scenario_samples("drift", drift_samples, interval_s=2.0)

    # Latency from injection onset
    inj_m = agg.latency_metrics["time_from_injection_to_first_alert"]
    assert inj_m.status == "MEASURED"
    assert inj_m.unit == "seconds"
    assert inj_m.onset_reference is not None and "Step 1" in inj_m.onset_reference
    assert inj_m.detection_criterion is not None and "decision != NORMAL" in inj_m.detection_criterion
    assert inj_m.aggregation_method is not None and "mean" in inj_m.aggregation_method.lower()
    assert inj_m.std_dev_formula is not None and "N - 1" in inj_m.std_dev_formula

    # Check StatisticalVariation uses sample standard deviation formula with Bessel's correction
    stat = agg.trial_variation["latency_injection_to_alert_seconds"]
    assert "Bessel's correction N-1" in stat.std_dev_formula
    # For values [12.0, 12.0, 12.0, 10.0, 12.0]: mean is 11.6, sample std dev is sqrt(0.8) ~= 0.89
    assert stat.mean == 11.6
    assert stat.median == 12.0
    assert stat.std_dev == 0.89


def test_reconciliation_sample_and_trial_counts(tmp_path):
    """Scenario and suite aggregates must reconcile exactly with raw sample and trial counts."""
    eval_dir = str(tmp_path / "eval_reconcile")
    suite = run_full_evaluation(num_trials=3, steps_per_trial=12, base_seed=42, output_dir=eval_dir)

    expected_total_samples = 5 * 3 * 12  # 180 samples
    expected_total_trials = 5 * 3        # 15 trials

    assert suite.total_samples == expected_total_samples
    assert suite.total_trials == expected_total_trials
    assert len(suite.samples) == expected_total_samples

    s_agg = suite.suite_aggregate
    assert s_agg is not None
    assert s_agg.total_samples == expected_total_samples
    assert s_agg.total_trials == expected_total_trials

    for sc_name, sc_agg in suite.scenario_aggregates.items():
        assert sc_agg.total_trials == 3
        assert sc_agg.total_samples == 36
        assert len(sc_agg.trial_outcomes) == 3

        trial_sample_sum = sum(t.total_samples for t in sc_agg.trial_outcomes)
        assert trial_sample_sum == sc_agg.total_samples

        for dec in ("NORMAL", "UNCERTAIN", "SENSOR FAULT"):
            trial_dec_sum = sum(t.decision_distribution.get(dec, 0) for t in sc_agg.trial_outcomes)
            assert trial_dec_sum == sc_agg.decision_distribution.get(dec, 0)


def test_structured_na_metrics_and_zero_denominator():
    """Undefined metrics or zero denominators must return structured N/A with an explicit reason."""
    metrics, samples = evaluate_scenario("normal", num_trials=2, steps_per_trial=10, base_seed=42)
    agg = aggregate_scenario_samples("normal", samples, interval_s=2.0)

    cf_metric = agg.primary_metrics["confirmed_fault_detection_rate"]
    assert cf_metric.status == "N/A"
    assert cf_metric.value is None
    assert cf_metric.numerator is None
    assert cf_metric.denominator is None
    assert cf_metric.na_reason is not None
    assert "No faults injected" in cf_metric.na_reason

    d_metrics, d_samples = evaluate_scenario("disagreement", num_trials=2, steps_per_trial=10, base_seed=42)
    d_agg = aggregate_scenario_samples("disagreement", d_samples, interval_s=2.0)
    d_cf = d_agg.primary_metrics["confirmed_fault_detection_rate"]
    assert d_cf.status == "N/A"
    assert d_cf.value is None
    assert "Attribution Ambiguity" in d_cf.na_reason


def test_trial_level_detection_and_missed_detections():
    """Trial summaries must accurately record detection status and missed detection counts."""
    f_metrics, f_samples = evaluate_scenario("flatline", num_trials=5, steps_per_trial=20, base_seed=42)
    f_agg = aggregate_scenario_samples("flatline", f_samples, interval_s=2.0)

    for t in f_agg.trial_outcomes:
        assert t.fault_detected is True
        assert t.missed_fault is False
        assert t.first_sensor_fault_step == 10
        assert t.latency_injection_to_fault_steps == 9
        assert t.latency_injection_to_fault_seconds == 18.0

    trial_rate_m = f_agg.primary_metrics["trial_level_fault_detection_rate"]
    assert trial_rate_m.value == 1.0
    assert trial_rate_m.numerator == 5
    assert trial_rate_m.denominator == 5
    assert f_agg.missed_detections_summary["missed_fault_trials"] == 0


def test_deterministic_aggregation():
    """Aggregating identical sample lists must produce identical structured aggregates."""
    _, samples1 = evaluate_scenario("drift", num_trials=3, steps_per_trial=15, base_seed=777)
    _, samples2 = evaluate_scenario("drift", num_trials=3, steps_per_trial=15, base_seed=777)

    agg1 = aggregate_scenario_samples("drift", samples1, interval_s=2.0)
    agg2 = aggregate_scenario_samples("drift", samples2, interval_s=2.0)

    assert agg1.decision_distribution == agg2.decision_distribution
    for k in agg1.primary_metrics:
        assert agg1.primary_metrics[k].value == agg2.primary_metrics[k].value
        assert agg1.primary_metrics[k].numerator == agg2.primary_metrics[k].numerator
        assert agg1.primary_metrics[k].denominator == agg2.primary_metrics[k].denominator


def test_no_database_mutation(tmp_path):
    """Full evaluation and aggregation must not mutate the persistent database data/trustloop.db."""
    prod_db = os.path.join(os.path.dirname(__file__), "..", "data", "trustloop.db")

    row_count_before = 0
    if os.path.exists(prod_db):
        conn = sqlite3.connect(prod_db)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        if "telemetry" in tables:
            row_count_before = conn.execute("SELECT count(*) FROM telemetry").fetchone()[0]
        conn.close()

    eval_dir = str(tmp_path / "eval_db_check")
    suite = run_full_evaluation(num_trials=2, steps_per_trial=10, base_seed=42, output_dir=eval_dir)
    assert suite.total_samples > 0

    if os.path.exists(prod_db):
        conn = sqlite3.connect(prod_db)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        row_count_after = 0
        if "telemetry" in tables:
            row_count_after = conn.execute("SELECT count(*) FROM telemetry").fetchone()[0]
        conn.close()
        assert row_count_after == row_count_before

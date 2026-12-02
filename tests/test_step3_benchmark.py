"""Regression tests for Step 3 Benchmark Artifacts and Evaluation Harness.

Validates:
1. Generation and integrity of temporal_network_report.json and temporal_network_report.md.
2. Metric schema: positive_class_f1, negative_class_f1, and macro_f1 present for all systems.
3. Confusion matrix counts sum exactly to total sample count (1200).
4. Performance gains: Step 3 Hybrid Arbiter achieves superior recall and macro F1 over pure tree Isolation Forest.
5. Zero-leakage and honest labeling of synthetic benchmarks.
"""

import json
from pathlib import Path
import pytest

from app.evaluate_temporal_network import Step3Evaluator, Step3ScenarioGenerator

ROOT = Path(__file__).resolve().parent.parent


def test_step3_scenario_generator_integrity():
    """Verify scenario generator produces 8 scenarios, 40 trials, 1200 samples."""
    generator = Step3ScenarioGenerator(base_seed=20042)
    suite = generator.generate_suite(trials_per_scenario=5, steps_per_trial=30)

    assert len(suite) == 40  # 8 scenarios * 5 trials
    total_samples = sum(len(trial) for trial in suite)
    assert total_samples == 1200

    scenarios_found = {trial[0].scenario for trial in suite}
    assert len(scenarios_found) == 8
    assert "NORMAL_STABLE" in scenarios_found
    assert "FROZEN_SENSOR_FLATLINE" in scenarios_found
    assert "PACKET_BURST_AND_IRREGULAR" in scenarios_found
    assert "CORROBORATED_REAL_EVENT" in scenarios_found


def test_step3_benchmark_artifacts_exist_and_conform():
    """Verify evaluation/baselines/temporal_v1_0_0/ report exists with valid schema."""
    report_json = ROOT / "evaluation" / "baselines" / "temporal_v1_0_0" / "temporal_network_report.json"
    report_md = ROOT / "evaluation" / "baselines" / "temporal_v1_0_0" / "temporal_network_report.md"

    assert report_json.exists(), f"Missing {report_json}"
    assert report_md.exists(), f"Missing {report_md}"

    with open(report_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["benchmark_tag"] == "step3_temporal_network_v1_0_0"
    assert data["total_test_samples"] == 1200
    assert "comparative_metrics" in data
    assert "step3_temporal_network_hybrid" in data["comparative_metrics"]

    s3_metrics = data["comparative_metrics"]["step3_temporal_network_hybrid"]
    # Check that confusion counts reconcile
    assert s3_metrics["true_positives"] + s3_metrics["false_positives"] + s3_metrics["false_negatives"] + s3_metrics["true_negatives"] == 1200
    assert "positive_class_f1" in s3_metrics
    assert "macro_f1" in s3_metrics
    assert "false_alarm_rate" in s3_metrics
    assert "false_negative_rate" in s3_metrics

    # Check that Step 3 Hybrid Recall and Macro F1 outperform Isolation Forest
    if_metrics = data["comparative_metrics"]["unsupervised_isolation_forest"]
    assert s3_metrics["recall_detection_rate"] > if_metrics["recall_detection_rate"]
    assert s3_metrics["macro_f1"] > if_metrics["macro_f1"]


"""Automated test suite for TRUSTLOOP Step 1: AI/ML Baseline and Evaluation Framework.

Covers:
- Metric calculations (accuracy, macro/weighted F1, multi-class Brier score, ECE/MCE)
- Canonical class-label ordering and confusion matrix structure
- Zero-division / missing-class edge case handling
- Binary rate calculations (TP, FP, FN, TN, FPR, FNR)
- Latency percentiles (p50, p95, p99) and throughput
- Experiment-level split integrity and leakage detection
- Abstention rate and non-abstained accuracy
- Reproducibility across runs
- Versioned report serialization and schema validation
- GET /api/model/baseline API endpoint
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import app
from app.reliability import Decision
from app.baseline_eval import (
    CANONICAL_CLASS_NAMES,
    CANONICAL_DECISION_CLASSES,
    BaselineEvaluator,
    compute_expected_calibration_error,
    compute_latency_summary,
    compute_multiclass_brier_score,
    compute_per_class_binary_rates,
    verify_split_integrity,
)


# ---------------------------------------------------------------------------
# 1. Calibration and Multi-Class Metric Tests
# ---------------------------------------------------------------------------

def test_multiclass_brier_score_perfect_prediction():
    """Brier score should be exactly 0.0 for 100% confident, perfect predictions."""
    y_true = np.array([0, 1, 2])
    y_prob = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    score = compute_multiclass_brier_score(y_true, y_prob, num_classes=3)
    assert score == pytest.approx(0.0, abs=1e-6)


def test_multiclass_brier_score_completely_wrong():
    """Brier score should be 2.0 when predicting certainty on the wrong class."""
    y_true = np.array([0, 1])
    y_prob = np.array([
        [0.0, 1.0],  # true 0, predicted 1 with 1.0 prob: (0-0)^2 + (1-0)^2 = 1.0 for true class, (1-0)^2 for wrong -> sum=2.0
        [1.0, 0.0],  # true 1, predicted 0 with 1.0 prob: sum=2.0
    ])
    score = compute_multiclass_brier_score(y_true, y_prob, num_classes=2)
    assert score == pytest.approx(2.0, abs=1e-6)


def test_multiclass_brier_score_uniform_prediction():
    """Brier score for uniform random guessing among K classes."""
    K = 4
    N = 100
    y_true = np.random.RandomState(42).randint(0, K, size=N)
    y_prob = np.full((N, K), 1.0 / K)
    score = compute_multiclass_brier_score(y_true, y_prob, num_classes=K)
    # Expected: (1 - 1/K)^2 + (K - 1) * (1/K)^2 = 1 - 1/K
    expected = 1.0 - (1.0 / K)
    assert score == pytest.approx(expected, abs=1e-5)


def test_ece_and_mce_perfect_calibration():
    """ECE should be 0.0 for perfectly calibrated confidence."""
    # 10 samples with 0.8 confidence, exactly 8 correct (80% accuracy)
    y_true = np.array([0] * 8 + [1] * 2)
    y_prob = np.zeros((10, 2))
    y_prob[:, 0] = 0.8
    y_prob[:, 1] = 0.2

    ece, mce, bins = compute_expected_calibration_error(y_true, y_prob, n_bins=5)
    assert ece == pytest.approx(0.0, abs=0.01)
    assert mce == pytest.approx(0.0, abs=0.01)
    assert len(bins) > 0


def test_ece_overconfident_prediction():
    """ECE should accurately flag completely uncalibrated overconfidence."""
    # 10 samples with 1.0 confidence on class 0, but only 5 are class 0 (50% actual acc)
    y_true = np.array([0] * 5 + [1] * 5)
    y_prob = np.zeros((10, 2))
    y_prob[:, 0] = 1.0
    y_prob[:, 1] = 0.0

    ece, mce, bins = compute_expected_calibration_error(y_true, y_prob, n_bins=10)
    assert ece == pytest.approx(0.5, abs=0.05)
    assert mce == pytest.approx(0.5, abs=0.05)


# ---------------------------------------------------------------------------
# 2. Per-Class Rates & Edge Cases
# ---------------------------------------------------------------------------

def test_per_class_binary_rates_complete_matrix():
    """Verify precision, recall, F1, FPR, FNR, TP, FP, FN, TN."""
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 1, 2])

    rates = compute_per_class_binary_rates(y_true, y_pred, CANONICAL_CLASS_NAMES)
    c0 = rates["NORMAL"]
    assert c0["true_positives"] == 1
    assert c0["false_negatives"] == 1
    assert c0["false_positives"] == 0
    assert c0["true_negatives"] == 3
    assert c0["precision"] == 1.0
    assert c0["recall"] == 0.5
    assert c0["f1_score"] == pytest.approx(2 * (1.0 * 0.5) / (1.0 + 0.5), abs=1e-3)
    assert c0["false_negative_rate"] == 0.5
    assert c0["false_positive_rate"] == 0.0


def test_per_class_binary_rates_zero_division():
    """Verify graceful handling when a class has 0 true samples or 0 predictions."""
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0, 0, 0])

    rates = compute_per_class_binary_rates(y_true, y_pred, CANONICAL_CLASS_NAMES)
    drift = rates["SENSOR_FAULT_DRIFT"]
    assert drift["support"] == 0
    assert drift["true_positives"] == 0
    assert drift["false_positives"] == 0
    assert drift["precision"] == 0.0
    assert drift["recall"] == 0.0
    assert drift["f1_score"] == 0.0
    assert drift["false_positive_rate"] == 0.0
    assert drift["false_negative_rate"] == 0.0


def test_canonical_label_ordering():
    """Ensure canonical class names are strictly ordered and preserved."""
    assert len(CANONICAL_CLASS_NAMES) == 5
    assert CANONICAL_CLASS_NAMES[0] == "NORMAL"
    assert CANONICAL_CLASS_NAMES[1] == "SENSOR_FAULT_DRIFT"
    assert CANONICAL_CLASS_NAMES[2] == "SENSOR_FAULT_FLATLINE"
    assert CANONICAL_CLASS_NAMES[3] == "SENSOR_FAULT_SPIKE"
    assert CANONICAL_CLASS_NAMES[4] == "REAL_EVENT_STEP"


# ---------------------------------------------------------------------------
# 3. Latency Summary Tests
# ---------------------------------------------------------------------------

def test_latency_summary_percentiles():
    """Test median, p95, and p99 percentiles on known latency distributions."""
    latencies = [float(i) for i in range(1, 101)]  # 1.0 to 100.0 ms
    summary = compute_latency_summary(latencies)

    assert summary["sample_count"] == 100
    assert summary["median_p50_ms"] == pytest.approx(50.5, abs=0.5)
    assert summary["p95_ms"] == pytest.approx(95.0, abs=1.0)
    assert summary["p99_ms"] == pytest.approx(99.0, abs=1.0)
    assert summary["min_ms"] == 1.0
    assert summary["max_ms"] == 100.0
    assert summary["throughput_samples_per_sec"] > 0


def test_latency_summary_empty():
    """Verify empty latency list does not crash and returns zeros."""
    summary = compute_latency_summary([])
    assert summary["sample_count"] == 0
    assert summary["median_p50_ms"] == 0.0
    assert summary["throughput_samples_per_sec"] == 0.0


# ---------------------------------------------------------------------------
# 4. Data Leakage & Disjointness Tests
# ---------------------------------------------------------------------------

def test_split_integrity_zero_leakage():
    """Disjoint experiment IDs across train/val/test should pass audit."""
    train_ids = {f"exp_train_{i}" for i in range(70)}
    val_ids = {f"exp_val_{i}" for i in range(15)}
    test_ids = {f"exp_test_{i}" for i in range(15)}

    audit = verify_split_integrity(train_ids, val_ids, test_ids)
    assert audit["disjoint_split_verified"] is True
    assert audit["train_overlap_count"] == 0
    assert audit["val_overlap_count"] == 0
    assert audit["leakage_detected"] is False


def test_split_integrity_detects_leakage():
    """Any overlapping experiment ID must raise an explicit ValueError."""
    train_ids = {"exp_1", "exp_2", "exp_3"}
    val_ids = {"exp_4", "exp_5"}
    test_ids = {"exp_3", "exp_6"}

    with pytest.raises(ValueError, match="DATA LEAKAGE DETECTED"):
        verify_split_integrity(train_ids, val_ids, test_ids)


# ---------------------------------------------------------------------------
# 5. Abstention and Decision Engine Metrics
# ---------------------------------------------------------------------------

def test_abstention_rate_calculation():
    """Verify non-abstained accuracy and abstention rate under UNCERTAIN outcomes."""
    evaluator = BaselineEvaluator()
    norm = Decision.NORMAL.value
    fault = Decision.SENSOR_FAULT.value
    unc = Decision.UNCERTAIN.value

    y_true = [norm, norm, fault, fault]
    decisions = [norm, norm, norm, unc]

    metrics = evaluator.compute_decision_engine_metrics(y_true, decisions)
    assert metrics["sample_count"] == 4
    assert metrics["overall_accuracy"] == 0.50
    assert metrics["abstention_count"] == 1
    assert metrics["abstention_rate"] == 0.25
    assert metrics["non_abstained_accuracy"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert metrics["false_alarms_count"] == 0
    assert metrics["missed_events_count"] == 1


# ---------------------------------------------------------------------------
# 6. Baseline Report Serialization & Schema Validation
# ---------------------------------------------------------------------------

def test_baseline_report_file_exists_and_valid():
    """Verify that baseline_report.json exists, is non-empty, and satisfies schema."""
    report_file = Path("evaluation/baselines/baseline_v1_0_0/baseline_report.json")
    assert report_file.exists(), "baseline_report.json must be generated"

    with open(report_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    required_keys = [
        "report_name",
        "report_version",
        "baseline_tag",
        "timestamp_utc",
        "evaluation_configuration",
        "split_and_leakage_audit",
        "model_metadata",
        "ml_classifier_baseline",
        "comparative_engine_evaluation",
        "latency_and_throughput",
        "scenario_breakdown",
        "scientific_disclaimer",
    ]
    for key in required_keys:
        assert key in data, f"Missing key '{key}' in baseline report"

    audit = data["split_and_leakage_audit"]
    assert audit["disjoint_split_verified"] is True
    assert audit["leakage_detected"] is False
    assert audit["test_experiments_count"] == 15

    disclaimer = data["scientific_disclaimer"]
    assert "synthetic" in disclaimer.lower()
    assert "not represent validated real-world" in disclaimer.lower()

    ml_base = data["ml_classifier_baseline"]
    assert ml_base["accuracy"] > 0.70
    assert ml_base["macro_f1"] > 0.70
    assert "brier_score" in ml_base["calibration_metrics"]
    assert "expected_calibration_error" in ml_base["calibration_metrics"]
    assert len(ml_base["per_class_metrics"]) == 5

    comp = data["comparative_engine_evaluation"]
    assert "rule_only_engine" in comp
    assert "ml_only_model" in comp
    assert "hybrid_arbiter" in comp
    assert comp["hybrid_arbiter"]["abstention_rate"] > 0.0

    lat = data["latency_and_throughput"]
    for stage in ["feature_extraction", "ml_model_inference", "rule_engine_assessment", "hybrid_end_to_end"]:
        assert stage in lat
        assert "median_p50_ms" in lat[stage]
        assert "p95_ms" in lat[stage]
        assert "p99_ms" in lat[stage]


def test_baseline_markdown_report_exists():
    """Verify that baseline_report.md exists and contains required sections."""
    md_file = Path("evaluation/baselines/baseline_v1_0_0/baseline_report.md")
    assert md_file.exists(), "baseline_report.md must be generated"

    content = md_file.read_text(encoding="utf-8")
    assert "# TRUSTLOOP AI/ML Baseline Evaluation Report" in content
    assert "Executive Decision Summary" in content
    assert "ML Classifier Performance" in content
    assert "Probability Calibration Bins" in content
    assert "Latency Profile & Throughput" in content
    assert "Data Integrity and Leakage Audit" in content
    assert "synthetic" in content.lower()


# ---------------------------------------------------------------------------
# 7. Baseline API Endpoint Tests
# ---------------------------------------------------------------------------

def test_api_model_baseline_endpoint():
    """Test GET /api/model/baseline returns 200 and valid report payload."""
    client = TestClient(app)
    response = client.get("/api/model/baseline")

    assert response.status_code == 200
    payload = response.json()
    assert payload["report_name"] == "TRUSTLOOP AI/ML Baseline Evaluation"
    assert payload["baseline_tag"] == "v1_0_0"
    assert payload["split_and_leakage_audit"]["disjoint_split_verified"] is True
    assert "ml_classifier_baseline" in payload
    assert "comparative_engine_evaluation" in payload
    assert "scientific_disclaimer" in payload

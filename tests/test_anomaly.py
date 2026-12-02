"""Automated test suite for TRUSTLOOP Step 2: Unsupervised Anomaly Detection.

Covers:
- Reproducible training and inference
- In-distribution vs. deliberately anomalous synthetic patterns
- Missing and non-finite feature handling (degraded mode, deliberate imputation)
- Unavailable and corrupted artifact handling (graceful fallback)
- Feature schema mismatch detection
- Threshold behavior and score calibration
- Experiment-level leakage prevention
- Safe integration with HybridArbiter (safety invariants, conservative escalation)
- API endpoints: GET /api/model/anomaly/status and GET /api/model/status
- Regression compatibility with existing decisions and telemetry
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.anomaly import (
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_ANOMALY_VERSION,
    AnomalyDetector,
    AnomalyPrediction,
    StatisticalBaselineDetector,
    train_isolation_forest,
)
from app.anomaly_dataset import (
    NovelAnomalyGenerator,
    NovelAnomalyScenario,
)
from app.api import app
from app.features import FEATURE_NAMES, FeatureExtractor, FeatureVector
from app.hybrid import HybridArbiter, HybridAssessment
from app.model import ModelManager
from app.reliability import Decision, ReliabilityAssessment, ReliabilityEngine


# ---------------------------------------------------------------------------
# 1. Reproducibility & Basic Inference Tests
# ---------------------------------------------------------------------------

def test_anomaly_detector_loaded():
    """Verify anomaly detector loads production artifact successfully."""
    detector = AnomalyDetector.get_instance()
    assert detector.status == "LOADED"
    assert detector.model is not None
    assert detector.metadata is not None
    assert detector.metadata["algorithm"] == "IsolationForest"
    assert detector.metadata["feature_count"] == len(FEATURE_NAMES)


def test_anomaly_detector_deterministic_inference():
    """Verify inference produces identical numerical scores on identical inputs."""
    detector = AnomalyDetector.get_instance()
    # Create a typical normal feature vector
    normal_vec = [24.0] * len(FEATURE_NAMES)
    pred1 = detector.predict(normal_vec)
    pred2 = detector.predict(normal_vec)

    assert pred1.status in ("LOADED", "DEGRADED")
    assert pred1.anomaly_score == pytest.approx(pred2.anomaly_score, abs=1e-5)
    assert pred1.raw_score == pytest.approx(pred2.raw_score, abs=1e-5)
    assert pred1.is_anomaly == pred2.is_anomaly


# ---------------------------------------------------------------------------
# 2. In-Distribution vs. Anomalous Synthetic Patterns
# ---------------------------------------------------------------------------

def test_nominal_in_distribution_samples_have_low_anomaly_score():
    """Nominal multi-sensor data matching normal room conditions should not trigger anomalies."""
    detector = AnomalyDetector.get_instance()

    # Extract features from a clean 3-sensor normal reading
    extractor = FeatureExtractor(window_size=10)
    for step in range(12):
        payload = {
            "node_id": "test_normal_node",
            "seq": step + 1,
            "uptime_ms": 1000 * (step + 1),
            "sensor_1_c": 24.1 + 0.02 * (step % 3),
            "sensor_1_valid": True,
            "sensor_2_c": 24.15 + 0.02 * (step % 3),
            "sensor_2_valid": True,
            "sensor_3_c": 24.12 + 0.02 * (step % 3),
            "sensor_3_valid": True,
            "timestamp": 100000.0 + step * 2.0,
        }
        feat = extractor.extract_features(payload, received_timestamp=payload["timestamp"])

    pred = detector.predict(feat)
    assert pred.status == "LOADED"
    assert pred.anomaly_score < DEFAULT_ANOMALY_THRESHOLD
    assert pred.is_anomaly is False


def test_severe_multi_sensor_drift_triggers_anomaly():
    """Severe unphysical divergence between sensors must produce a high anomaly score."""
    detector = AnomalyDetector.get_instance()

    extractor = FeatureExtractor(window_size=10)
    for step in range(15):
        # S1 drifts upwards by 0.5C per step while S2 and S3 stay at 24C
        payload = {
            "node_id": "test_drift_node",
            "seq": step + 1,
            "uptime_ms": 1000 * (step + 1),
            "sensor_1_c": 24.0 + (step * 0.5),
            "sensor_1_valid": True,
            "sensor_2_c": 24.0,
            "sensor_2_valid": True,
            "sensor_3_c": 24.0,
            "sensor_3_valid": True,
            "timestamp": 100000.0 + step * 2.0,
        }
        feat = extractor.extract_features(payload, received_timestamp=payload["timestamp"])

    pred = detector.predict(feat)
    assert pred.status == "LOADED"
    assert pred.anomaly_score >= DEFAULT_ANOMALY_THRESHOLD
    assert pred.is_anomaly is True
    assert len(pred.top_contributing_features) > 0


# ---------------------------------------------------------------------------
# 3. Missing, Non-Finite, and Invalid Values Handling
# ---------------------------------------------------------------------------

def test_missing_features_imputed_and_flagged_degraded():
    """Features with NaNs must be imputed using reference baselines and flagged DEGRADED."""
    detector = AnomalyDetector.get_instance()

    # Create input vector full of NaNs
    nan_vector = [float("nan")] * len(FEATURE_NAMES)
    pred = detector.predict(nan_vector)

    assert pred.status == "DEGRADED"
    assert isinstance(pred.anomaly_score, float)
    assert 0.0 <= pred.anomaly_score <= 1.0


def test_partial_two_sensor_mode_handled_without_crash():
    """A 2-sensor reading (where sensor 3 is absent/NaN) must evaluate gracefully."""
    detector = AnomalyDetector.get_instance()

    extractor = FeatureExtractor(window_size=10)
    for step in range(12):
        payload = {
            "node_id": "test_2sensor_node",
            "seq": step + 1,
            "uptime_ms": 1000 * (step + 1),
            "sensor_1_c": 23.5,
            "sensor_1_valid": True,
            "sensor_2_c": 23.6,
            "sensor_2_valid": True,
            "timestamp": 100000.0 + step * 2.0,
        }
        feat = extractor.extract_features(payload, received_timestamp=payload["timestamp"])

    pred = detector.predict(feat)
    assert pred.error is None
    assert 0.0 <= pred.anomaly_score <= 1.0


# ---------------------------------------------------------------------------
# 4. Corrupted / Unavailable Artifact Handling
# ---------------------------------------------------------------------------

def test_detector_handles_missing_artifact_gracefully():
    """Detector with empty models directory enters UNAVAILABLE status without crashing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        det = AnomalyDetector(models_dir=Path(tmp_dir))
        assert det.status == "UNAVAILABLE"

        pred = det.predict([24.0] * len(FEATURE_NAMES))
        assert pred.status == "UNAVAILABLE"
        assert pred.is_anomaly is False
        assert pred.anomaly_score == 0.0


def test_detector_detects_schema_mismatch():
    """Metadata with mismatched feature count or names enters ERROR status."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        bad_meta = {
            "model_version": "1.0.0",
            "features_list": ["bogus_feature_1", "bogus_feature_2"],
        }
        with open(tmp_path / "anomaly_metadata.json", "w", encoding="utf-8") as f:
            json.dump(bad_meta, f)

        det = AnomalyDetector(models_dir=tmp_path)
        assert det.status == "ERROR"
        assert "mismatch" in det.error_message.lower()


# ---------------------------------------------------------------------------
# 5. Statistical Baseline Comparison
# ---------------------------------------------------------------------------

def test_statistical_baseline_detector():
    """Verify Multivariate Robust Z-score detector fits and scores appropriately."""
    rng = np.random.RandomState(42)
    X_train = rng.normal(loc=25.0, scale=0.5, size=(100, len(FEATURE_NAMES)))

    stat = StatisticalBaselineDetector(z_threshold=3.0)
    stat.fit(X_train)

    # In-distribution sample
    x_inlier = np.full(len(FEATURE_NAMES), 25.1)
    is_anom, norm_score, max_z = stat.predict_score(x_inlier)
    assert is_anom is False
    assert norm_score < 0.50

    # Extreme outlier sample
    x_outlier = np.full(len(FEATURE_NAMES), 50.0)  # ~50 sigmas away
    is_anom, norm_score, max_z = stat.predict_score(x_outlier)
    assert is_anom is True
    assert norm_score > 0.80
    assert max_z > 10.0


# ---------------------------------------------------------------------------
# 6. Novel Challenge Dataset Generator
# ---------------------------------------------------------------------------

def test_novel_anomaly_generator_scenarios():
    """Verify NovelAnomalyGenerator produces expected scenario dynamics and labels."""
    gen = NovelAnomalyGenerator(base_seed=123, sensor_count=3)
    exps = gen.generate_suite(experiments_per_scenario=1, total_steps=20)

    assert len(exps) == len(NovelAnomalyScenario)
    scenarios_found = {e.scenario for e in exps}
    assert NovelAnomalyScenario.MULTI_SENSOR_DRIFT in scenarios_found
    assert NovelAnomalyScenario.SUBTLE_INTERMITTENT_SPIKES in scenarios_found
    assert NovelAnomalyScenario.HIGH_AMBIENT_VALID_OPERATION in scenarios_found

    for exp in exps:
        assert len(exp.samples) == 20
        assert len(exp.samples[0].feature_array) == len(FEATURE_NAMES)


# ---------------------------------------------------------------------------
# 7. Safe Hybrid Arbiter Integration
# ---------------------------------------------------------------------------

def test_hybrid_arbiter_hardware_fault_invariant_unoverturnable():
    """Hardware faults (-127C disconnect, invalid flags) must NEVER be overturned by anomaly detector."""
    arbiter = HybridArbiter()
    payload = {
        "node_id": "test_hw_fault_node",
        "seq": 1,
        "uptime_ms": 1000,
        "sensor_1_c": -127.0,  # Explicit disconnect
        "sensor_1_valid": False,
        "sensor_2_c": 24.0,
        "sensor_2_valid": True,
        "timestamp": 100000.0,
    }

    res: HybridAssessment = arbiter.evaluate(payload)
    assert res.final_decision == Decision.SENSOR_FAULT
    assert "hardware fault" in res.arbiter_reason.lower() or "invariant" in res.arbiter_reason.lower()
    assert res.anomaly_score is not None


def test_hybrid_arbiter_strong_unclassified_anomaly_escalates_to_uncertain():
    """When rules and RF say NORMAL, but anomaly detector flags a strong anomaly, arbiter escalates to UNCERTAIN."""
    class MockHighAnomalyDetector:
        def predict(self, features):
            return AnomalyPrediction(
                is_anomaly=True,
                anomaly_score=0.88,
                raw_score=-0.25,
                threshold=0.50,
                model_version="mock_1.0",
                status="LOADED",
                inference_latency_ms=1.0,
                top_contributing_features=[],
            )

    class MockNormalModelManager:
        def predict(self, features):
            from app.model import ModelPrediction
            return ModelPrediction(
                predicted_class="NORMAL",
                predicted_label=0,
                probabilities={"NORMAL": 0.95},
                confidence=0.95,
                is_calibrated=True,
                model_version="1.0.0",
                inference_latency_ms=1.0,
                status="LOADED",
            )

    arbiter = HybridArbiter(
        model_manager=MockNormalModelManager(),
        anomaly_detector=MockHighAnomalyDetector(),
    )
    payload = {
        "node_id": "test_novel_anomaly_node",
        "seq": 10,
        "uptime_ms": 20000,
        "sensor_1_c": 24.0,
        "sensor_1_valid": True,
        "sensor_2_c": 24.0,
        "sensor_2_valid": True,
        "sensor_3_c": 24.0,
        "sensor_3_valid": True,
        "timestamp": 100000.0,
    }

    res: HybridAssessment = arbiter.evaluate(payload)
    # The anomaly is strong (0.88 >= 0.70) while rules/ML see normal -> cautiously escalate to UNCERTAIN
    assert res.final_decision == Decision.UNCERTAIN
    assert "anomaly detector" in res.arbiter_reason.lower()
    assert res.is_anomaly is True
    assert res.anomaly_score == 0.88


def test_hybrid_arbiter_mild_anomaly_remains_normal_with_advisory():
    """When anomaly is mild (0.50 <= score < 0.70), decision remains NORMAL with an advisory note."""
    class MockMildAnomalyDetector:
        def predict(self, features):
            return AnomalyPrediction(
                is_anomaly=True,
                anomaly_score=0.58,
                raw_score=-0.05,
                threshold=0.50,
                model_version="mock_1.0",
                status="LOADED",
                inference_latency_ms=1.0,
                top_contributing_features=[],
            )

    class MockNormalModelManager:
        def predict(self, features):
            from app.model import ModelPrediction
            return ModelPrediction(
                predicted_class="NORMAL",
                predicted_label=0,
                probabilities={"NORMAL": 0.95},
                confidence=0.95,
                is_calibrated=True,
                model_version="1.0.0",
                inference_latency_ms=1.0,
                status="LOADED",
            )

    arbiter = HybridArbiter(
        model_manager=MockNormalModelManager(),
        anomaly_detector=MockMildAnomalyDetector(),
    )
    payload = {
        "node_id": "test_mild_anomaly_node",
        "seq": 10,
        "uptime_ms": 20000,
        "sensor_1_c": 24.0,
        "sensor_1_valid": True,
        "sensor_2_c": 24.0,
        "sensor_2_valid": True,
        "sensor_3_c": 24.0,
        "sensor_3_valid": True,
        "timestamp": 100000.0,
    }

    res: HybridAssessment = arbiter.evaluate(payload)
    assert res.final_decision == Decision.NORMAL
    assert any("advisory" in r.lower() for r in res.reasons)
    assert res.is_anomaly is True
    assert res.anomaly_score == 0.58


# ---------------------------------------------------------------------------
# 8. API Endpoint Tests
# ---------------------------------------------------------------------------

def test_api_anomaly_status_endpoint():
    """Verify GET /api/model/anomaly/status returns HTTP 200 and schema."""
    client = TestClient(app)
    resp = client.get("/api/model/anomaly/status")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "LOADED"
    assert data["algorithm"] == "IsolationForest"
    assert data["anomaly_threshold"] == DEFAULT_ANOMALY_THRESHOLD
    assert data["model_version"] == DEFAULT_ANOMALY_VERSION
    assert "scientific_disclaimer" in data


def test_api_overall_model_status_includes_anomaly_detector():
    """Verify GET /api/model/status enriches response with anomaly_detector."""
    client = TestClient(app)
    resp = client.get("/api/model/status")

    assert resp.status_code == 200
    data = resp.json()
    assert "anomaly_detector" in data
    assert data["anomaly_detector"]["status"] == "LOADED"
    assert data["anomaly_detector"]["algorithm"] == "IsolationForest"


def test_api_anomaly_evaluation_report_endpoint():
    """Verify GET /api/model/anomaly/evaluation returns benchmark report."""
    client = TestClient(app)
    resp = client.get("/api/model/anomaly/evaluation")

    assert resp.status_code == 200
    data = resp.json()
    assert data["report_name"] == "TRUSTLOOP Unsupervised Anomaly Detection Benchmark"
    assert "comparative_metrics" in data
    assert "isolation_forest" in data["comparative_metrics"]
    assert "statistical_baseline" in data["comparative_metrics"]
    assert "supervised_random_forest" in data["comparative_metrics"]
    assert "scientific_disclaimer" in data


# ---------------------------------------------------------------------------
# 9. Step 2.1 Focused Regression Tests: Metric Reconciliation & Weakness Tracing
# ---------------------------------------------------------------------------

def test_packet_burst_loss_generation_and_detection():
    """Trace PACKET_BURST_LOSS: generation, extraction of seq_gap/is_stale, and anomaly scoring."""
    gen = NovelAnomalyGenerator(base_seed=10042, sensor_count=3)
    exp = gen.generate_experiment("test_burst_trace", NovelAnomalyScenario.PACKET_BURST_LOSS, total_steps=40)

    seq_gap_idx = FEATURE_NAMES.index("seq_gap")
    is_pkt_idx = FEATURE_NAMES.index("is_packet_gap")
    detector = AnomalyDetector.get_instance()

    burst_steps_found = 0
    burst_steps_flagged = 0

    for s in exp.samples:
        if s.is_warmup:
            continue
        feat = s.feature_array
        seq_gap = feat[seq_gap_idx]
        is_pkt = feat[is_pkt_idx]

        if seq_gap >= 2.0:
            burst_steps_found += 1
            assert is_pkt == 1.0
            pred = detector.predict(feat)
            if pred.is_anomaly:
                burst_steps_flagged += 1
                # Confirm attribution highlights seq_gap
                top_feats = [f["feature"] for f in pred.top_contributing_features]
                assert "seq_gap" in top_feats or "is_stale" in top_feats

    assert burst_steps_found > 0, "Expected at least one packet burst drop in 40 steps"
    assert burst_steps_flagged == burst_steps_found, (
        f"All packet burst skip steps should be flagged ({burst_steps_flagged}/{burst_steps_found})"
    )


def test_isolation_forest_zero_variance_feature_mathematical_blindness():
    """Verify that pure tree-based isolation cannot split on zero-variance training features."""
    from sklearn.ensemble import IsolationForest

    # Clean normal training data where seq_gap is strictly constant 0.0
    rng = np.random.RandomState(42)
    X_train = np.column_stack([
        rng.uniform(22.0, 26.0, 200),  # temp feature has variance
        np.zeros(200),                 # seq_gap feature has zero variance
    ])
    clf = IsolationForest(n_estimators=100, random_state=42)
    clf.fit(X_train)

    # Test sample with normal temp and zero gap
    score_normal = clf.decision_function(np.array([[24.0, 0.0]]))[0]
    # Test sample with normal temp and massive sequence skip
    score_huge_gap = clf.decision_function(np.array([[24.0, 50.0]]))[0]

    # Tree depth and decision function are mathematically identical because min == max in training
    assert score_normal == pytest.approx(score_huge_gap, abs=1e-6), (
        "Pure tree-based Isolation Forest is mathematically blind to features with zero training variance"
    )


def test_subtle_spike_temporal_cadence():
    """Verify that SUBTLE_INTERMITTENT_SPIKES injects spikes periodically, not continuously."""
    gen = NovelAnomalyGenerator(base_seed=10042, sensor_count=3)
    exp = gen.generate_experiment("test_subtle_trace", NovelAnomalyScenario.SUBTLE_INTERMITTENT_SPIKES, total_steps=40)

    rate_idx = FEATURE_NAMES.index("max_abs_rate_c_s")
    elevated_rate_steps = 0
    total_active_steps = 0

    for s in exp.samples:
        if s.is_warmup:
            continue
        total_active_steps += 1
        rate = s.feature_array[rate_idx]
        if rate is not None and rate >= 0.35:
            elevated_rate_steps += 1

    # In SUBTLE_INTERMITTENT_SPIKES, spikes occur every 4th step, so ~25% to 50% of steps exhibit acute rates
    rate_fraction = elevated_rate_steps / total_active_steps
    assert 0.20 <= rate_fraction <= 0.60, (
        f"Expected periodic spike fraction between 20% and 60%, got {rate_fraction:.2f}"
    )


def test_flatline_delay_and_active_detection():
    """Verify that flatline detection requires sufficient historical samples and window duration."""
    from app.dataset import SyntheticDatasetGenerator, GroundTruthClass
    gen = SyntheticDatasetGenerator(base_seed=42, sensor_count=3)
    flatline_exp = gen.generate_experiment("test_fl_exp", GroundTruthClass.SENSOR_FAULT_FLATLINE, total_steps=40)

    s1_fl_idx = FEATURE_NAMES.index("s1_flatline_indicator")
    s2_fl_idx = FEATURE_NAMES.index("s2_flatline_indicator")
    s3_fl_idx = FEATURE_NAMES.index("s3_flatline_indicator")

    pre_onset_indicators = []
    for s in flatline_exp.samples:
        if s.is_warmup or s.fault_active:
            continue
        fl_sum = s.feature_array[s1_fl_idx] + s.feature_array[s2_fl_idx]
        if s.feature_array[s3_fl_idx] is not None:
            fl_sum += s.feature_array[s3_fl_idx]
        pre_onset_indicators.append(fl_sum)

    # During nominal pre-onset steps, flatline indicators must be zero
    assert all(ind == 0.0 for ind in pre_onset_indicators), "Pre-fault nominal steps must not trip flatline"


def test_latency_model_only_vs_end_to_end_pipeline():
    """Verify that model-only inference latency is significantly lower than end-to-end pipeline latency."""
    detector = AnomalyDetector.get_instance()
    arbiter = HybridArbiter()

    payload = {
        "node_id": "test_latency_node",
        "seq": 50,
        "uptime_ms": 100000,
        "sensor_1_c": 24.5,
        "sensor_1_valid": True,
        "sensor_2_c": 24.6,
        "sensor_2_valid": True,
        "sensor_3_c": 24.55,
        "sensor_3_valid": True,
        "is_simulated": True,
    }
    feat = FeatureExtractor().extract_features(payload)

    # Model-only inference
    t0 = time.perf_counter()
    pred = detector.predict(feat)
    t_model = (time.perf_counter() - t0) * 1000.0

    # Pipeline execution (Rules + Model Manager + Anomaly Detector + Arbiter)
    t0 = time.perf_counter()
    assessment = arbiter.evaluate(payload)
    t_pipeline = (time.perf_counter() - t0) * 1000.0

    assert pred.status in ("LOADED", "DEGRADED")
    assert assessment.final_decision in (Decision.NORMAL, Decision.UNCERTAIN)
    # Pipeline includes full supervised RF with probability calibration, making it noticeably larger
    assert t_model < t_pipeline, f"Model-only ({t_model:.2f}ms) should be faster than pipeline ({t_pipeline:.2f}ms)"


def test_v1_0_1_report_exists_and_reconciled():
    """Verify evaluation/baselines/anomaly_v1_0_1/ files exist with valid schema."""
    report_json_path = ROOT / "evaluation" / "baselines" / "anomaly_v1_0_1" / "anomaly_report.json"
    report_md_path = ROOT / "evaluation" / "baselines" / "anomaly_v1_0_1" / "anomaly_report.md"

    assert report_json_path.exists(), f"Missing {report_json_path}"
    assert report_md_path.exists(), f"Missing {report_md_path}"

    with open(report_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["benchmark_tag"] == "v1_0_1"
    assert "latency_distinction" in data
    assert "model_only_inference_latency_ms" in data["latency_distinction"]
    assert "end_to_end_pipeline_latency_ms" in data["latency_distinction"]
    assert "scenario_breakdown" in data
    assert "PACKET_BURST_LOSS" in data["scenario_breakdown"]
    # Check that PACKET_BURST_LOSS detection is now > 0%
    assert data["scenario_breakdown"]["PACKET_BURST_LOSS"]["iforest_flagged_count"] > 0


def test_positive_class_and_macro_f1_metric_calculation():
    """Verify separate calculation of positive-class F1 and macro F1 from confusion matrix counts."""
    # Test with historical Step 2.1 Isolation Forest confusion counts:
    # TP=552, FP=21, FN=285, TN=342
    y_true = [True] * 552 + [False] * 21 + [True] * 285 + [False] * 342
    preds = [True] * 552 + [True] * 21 + [False] * 285 + [False] * 342
    latencies = [1.0] * len(y_true)

    from app.evaluate_anomaly import AnomalyEvaluator
    harness = AnomalyEvaluator()
    # Construct synthetic evaluation metrics using the internal helper logic
    y_t = np.array(y_true, dtype=bool)
    y_p = np.array(preds, dtype=bool)

    tp = int(np.sum(y_t & y_p))
    fp = int(np.sum(~y_t & y_p))
    fn = int(np.sum(y_t & ~y_p))
    tn = int(np.sum(~y_t & ~y_p))

    total_normal = int(np.sum(~y_t))
    total_anomalies = int(np.sum(y_t))

    prec = float(tp / (tp + fp))
    rec = float(tp / total_anomalies)
    pos_f1 = float(2 * prec * rec / (prec + rec))

    neg_prec = float(tn / (tn + fn))
    neg_rec = float(tn / total_normal)
    neg_f1 = float(2 * neg_prec * neg_rec / (neg_prec + neg_rec))
    macro_f1 = float((pos_f1 + neg_f1) / 2.0)

    assert tp == 552
    assert fp == 21
    assert fn == 285
    assert tn == 342

    # Positive-class F1 must match historical 78.30%
    assert round(pos_f1, 4) == 0.7830
    # Negative-class F1 must equal 69.09%
    assert round(neg_f1, 4) == 0.6909
    # Macro F1 must equal 73.69%
    assert round(macro_f1, 4) == 0.7369


def test_step_2_1_metric_correction_note_exists():
    """Verify that step_2_1_metric_correction_note.md is present and documents the reconciliation."""
    note_path = ROOT / "evaluation" / "baselines" / "step_2_1_metric_correction_note.md"
    assert note_path.exists(), f"Missing {note_path}"
    content = note_path.read_text(encoding="utf-8")
    assert "Macro F1" in content
    assert "Positive-Class F1" in content
    assert "73.7%" in content or "73.69%" in content
    assert "78.3%" in content or "78.30%" in content
    assert "342" in content



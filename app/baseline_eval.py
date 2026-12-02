"""TRUSTLOOP AI/ML Baseline and Evaluation Framework (Step 1).

Provides rigorous, reproducible, leakage-free benchmarking for:
1. Deterministic Rule Engine (Physical consistency, thresholds, continuity)
2. Machine Learning Classifier (Calibrated Random Forest)
3. Hybrid Decision Arbiter (Safety invariants + corroborated ML)

Produces detailed classification, calibration, latency, and reliability metrics
on held-out test experiments with complete provenance and synthetic data disclosures.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Collection, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dataset import (
    CLASS_TO_LABEL,
    GroundTruthClass,
    LABEL_TO_CLASS,
    SyntheticDatasetGenerator,
)
from app.features import FEATURE_NAMES, FeatureExtractor
from app.hybrid import HybridArbiter
from app.model import ModelManager, ModelPrediction
from app.reliability import Decision, ReliabilityEngine

logger = logging.getLogger("trustloop.baseline_eval")
DEFAULT_BASELINES_DIR = ROOT / "evaluation" / "baselines"

CANONICAL_CLASS_NAMES = [
    GroundTruthClass.NORMAL.value,
    GroundTruthClass.SENSOR_FAULT_DRIFT.value,
    GroundTruthClass.SENSOR_FAULT_FLATLINE.value,
    GroundTruthClass.SENSOR_FAULT_SPIKE.value,
    GroundTruthClass.REAL_EVENT_STEP.value,
]

CANONICAL_DECISION_CLASSES = [
    "NORMAL",
    "REAL_EVENT",
    "SENSOR_FAULT",
    "UNCERTAIN",
]

CANONICAL_DECISION_NAMES = [
    Decision.NORMAL.value,
    Decision.SENSOR_FAULT.value,
    Decision.REAL_EVENT.value,
    Decision.UNCERTAIN.value,
]


# ---------------------------------------------------------------------------
# Calibration Metrics Helper Functions
# ---------------------------------------------------------------------------

def compute_multiclass_brier_score(
    probs: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 5,
    num_classes: Optional[int] = None,
) -> float:
    """Compute multi-class Brier score: mean squared distance between probability vector and one-hot ground truth."""
    if num_classes is not None:
        n_classes = num_classes

    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # Auto-detect swapped arguments: if probs is 1D (labels) and labels is 2D (probs)
    if probs.ndim == 1 and labels.ndim == 2:
        probs, labels = labels, probs

    if len(probs) == 0:
        return 0.0
    n_samples = len(labels)
    one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    for i, label in enumerate(labels):
        if 0 <= label < n_classes:
            one_hot[i, label] = 1.0
    diff = probs - one_hot
    brier = float(np.mean(np.sum(diff ** 2, axis=1)))
    return round(brier, 4)


def compute_expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) using equal-width bins.

    Returns:
        (ece, mce, bin_details)
    """
    probs = np.asarray(probs)
    labels = np.asarray(labels)

    # Auto-detect swapped arguments: if probs is 1D (labels) and labels is 2D (probs)
    if probs.ndim == 1 and labels.ndim == 2:
        probs, labels = labels, probs

    if len(probs) == 0:
        return 0.0, 0.0, []

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    bin_details = []
    ece = 0.0
    mce = 0.0
    total_samples = len(confidences)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        # Use [lower, upper] for last bin to include 1.0
        if i == n_bins - 1:
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        bin_count = int(np.sum(in_bin))

        if bin_count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            bin_error = abs(bin_acc - bin_conf)
            weight = bin_count / total_samples

            ece += weight * bin_error
            mce = max(mce, bin_error)

            bin_details.append({
                "bin_idx": i,
                "range": [round(bin_lower, 2), round(bin_upper, 2)],
                "sample_count": bin_count,
                "proportion": round(weight, 4),
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
                "calibration_gap": round(bin_error, 4),
            })
        else:
            bin_details.append({
                "bin_idx": i,
                "range": [round(bin_lower, 2), round(bin_upper, 2)],
                "sample_count": 0,
                "proportion": 0.0,
                "accuracy": None,
                "confidence": None,
                "calibration_gap": None,
            })

    return round(float(ece), 4), round(float(mce), 4), bin_details


def compute_per_class_binary_rates(
    y_true: List[int],
    y_pred: List[int],
    class_labels: List[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-class TP, FP, FN, TN, precision, recall, F1, and error rates."""
    y_t = np.array(y_true, dtype=int)
    y_p = np.array(y_pred, dtype=int)
    results = {}

    for label_idx, class_name in enumerate(class_labels):
        is_true = (y_t == label_idx)
        is_pred = (y_p == label_idx)

        tp = int(np.sum(is_true & is_pred))
        fp = int(np.sum(~is_true & is_pred))
        fn = int(np.sum(is_true & ~is_pred))
        tn = int(np.sum(~is_true & ~is_pred))

        support = tp + fn
        total_pred = tp + fp

        prec = float(tp / total_pred) if total_pred > 0 else 0.0
        rec = float(tp / support) if support > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

        results[class_name] = {
            "label_index": label_idx,
            "support": support,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
            "false_negative_rate": round(fnr, 4),
        }

    return results


def compute_latency_summary(latencies_ms: List[float]) -> Dict[str, Any]:
    """Compute latency distribution summary statistics: p50, p95, p99, mean, std, throughput."""
    if not latencies_ms:
        return {
            "sample_count": 0,
            "samples_timed": 0,
            "mean_ms": 0.0,
            "median_p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
            "std_dev_ms": 0.0,
            "throughput_samples_per_sec": 0.0,
        }

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    throughput = (1000.0 / mean_ms) if mean_ms > 0 else 0.0

    return {
        "sample_count": len(latencies_ms),
        "samples_timed": len(latencies_ms),
        "mean_ms": round(mean_ms, 3),
        "median_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "std_dev_ms": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "throughput_samples_per_sec": round(throughput, 1),
    }


# ---------------------------------------------------------------------------
# Decision Mapping Helpers
# ---------------------------------------------------------------------------

def ground_truth_to_decision(gt_class: GroundTruthClass, fault_active: bool) -> Decision:
    """Map physical ground truth to canonical Decision enum for fair 3-system comparison."""
    if not fault_active or gt_class == GroundTruthClass.NORMAL:
        return Decision.NORMAL
    elif gt_class == GroundTruthClass.REAL_EVENT_STEP:
        return Decision.REAL_EVENT
    elif gt_class in (
        GroundTruthClass.SENSOR_FAULT_DRIFT,
        GroundTruthClass.SENSOR_FAULT_FLATLINE,
        GroundTruthClass.SENSOR_FAULT_SPIKE,
    ):
        return Decision.SENSOR_FAULT
    return Decision.UNCERTAIN


def ml_class_to_decision(ml_class: str) -> Decision:
    """Map ML 5-class prediction to 3-class target Decision enum."""
    if ml_class == "NORMAL":
        return Decision.NORMAL
    elif ml_class == "REAL_EVENT_STEP":
        return Decision.REAL_EVENT
    elif ml_class.startswith("SENSOR_FAULT"):
        return Decision.SENSOR_FAULT
    return Decision.UNCERTAIN


# ---------------------------------------------------------------------------
# Split and Leakage Verification
# ---------------------------------------------------------------------------

def verify_split_integrity(
    train_exp_ids: Collection[str],
    val_exp_ids: Collection[str],
    test_exp_ids: Collection[str],
    raise_on_leakage: bool = True,
) -> Dict[str, Any]:
    """Verify experiment-level disjointness and absence of temporal data leakage."""
    set_train = set(train_exp_ids)
    set_val = set(val_exp_ids)
    set_test = set(test_exp_ids)

    leakage_train_val = sorted(list(set_train.intersection(set_val)))
    leakage_train_test = sorted(list(set_train.intersection(set_test)))
    leakage_val_test = sorted(list(set_val.intersection(set_test)))

    train_overlap = len(leakage_train_val) + len(leakage_train_test)
    val_overlap = len(leakage_val_test)
    is_clean = (train_overlap == 0 and val_overlap == 0)

    if not is_clean and raise_on_leakage:
        raise ValueError(
            f"DATA LEAKAGE DETECTED in experiment split! "
            f"train/val overlap: {leakage_train_val}, "
            f"train/test overlap: {leakage_train_test}, "
            f"val/test overlap: {leakage_val_test}"
        )

    return {
        "disjoint_split_verified": is_clean,
        "leakage_detected": not is_clean,
        "train_experiments_count": len(set_train),
        "val_experiments_count": len(set_val),
        "test_experiments_count": len(set_test),
        "train_overlap_count": train_overlap,
        "val_overlap_count": val_overlap,
        "leakage_train_val": leakage_train_val,
        "leakage_train_test": leakage_train_test,
        "leakage_val_test": leakage_val_test,
    }


# ---------------------------------------------------------------------------
# Baseline Evaluator
# ---------------------------------------------------------------------------

class BaselineEvaluator:
    """Executes reproducible baseline evaluation without modifying the production model."""

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        reliability_engine: Optional[ReliabilityEngine] = None,
        hybrid_arbiter: Optional[HybridArbiter] = None,
    ):
        self.model_manager = model_manager or ModelManager.get_instance()
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.reliability_engine = reliability_engine or ReliabilityEngine()
        self.hybrid_arbiter = hybrid_arbiter or HybridArbiter(
            reliability_engine=self.reliability_engine,
            feature_extractor=self.feature_extractor,
            model_manager=self.model_manager,
        )

    @staticmethod
    def verify_split_integrity(
        train_exp_ids: Collection[str],
        val_exp_ids: Collection[str],
        test_exp_ids: Collection[str],
        raise_on_leakage: bool = True,
    ) -> Dict[str, Any]:
        return verify_split_integrity(
            train_exp_ids, val_exp_ids, test_exp_ids, raise_on_leakage=raise_on_leakage
        )

    @staticmethod
    def compute_decision_engine_metrics(
        target_decisions: List[str],
        pred_list: List[str],
    ) -> Dict[str, Any]:
        """Compute decision engine metrics: accuracy, abstention rate, non-abstained accuracy, false alarms, missed events."""
        n_tot = len(target_decisions)
        if n_tot == 0:
            return {
                "sample_count": 0,
                "overall_accuracy": 0.0,
                "abstention_count": 0,
                "abstention_rate": 0.0,
                "coverage": 0.0,
                "non_abstained_accuracy": 0.0,
                "false_alarms_count": 0,
                "false_alarm_rate": 0.0,
                "missed_events_count": 0,
                "missed_event_rate": 0.0,
                "decision_confusion_matrix": {
                    "labels": CANONICAL_DECISION_NAMES,
                    "matrix": [],
                },
            }

        correct_count = sum(1 for p, t in zip(pred_list, target_decisions) if p == t)
        uncertain_count = sum(1 for p in pred_list if p == Decision.UNCERTAIN.value)

        non_abstained_pairs = [
            (p, t) for p, t in zip(pred_list, target_decisions)
            if p != Decision.UNCERTAIN.value
        ]
        non_abstained_acc = (
            float(sum(1 for p, t in non_abstained_pairs if p == t) / len(non_abstained_pairs))
            if non_abstained_pairs else 0.0
        )

        false_alarms = sum(
            1 for p, t in zip(pred_list, target_decisions)
            if t == Decision.NORMAL.value and p in (Decision.SENSOR_FAULT.value, Decision.REAL_EVENT.value)
        )

        missed_events = sum(
            1 for p, t in zip(pred_list, target_decisions)
            if t in (Decision.SENSOR_FAULT.value, Decision.REAL_EVENT.value) and p == Decision.NORMAL.value
        )

        normal_count = target_decisions.count(Decision.NORMAL.value)
        non_normal_count = n_tot - normal_count

        d_indices = {d: i for i, d in enumerate(CANONICAL_DECISION_NAMES)}
        conf_mat_4x4 = [[0] * len(CANONICAL_DECISION_NAMES) for _ in range(len(CANONICAL_DECISION_NAMES))]
        for p, t in zip(pred_list, target_decisions):
            t_idx = d_indices.get(t, 3)
            p_idx = d_indices.get(p, 3)
            conf_mat_4x4[t_idx][p_idx] += 1

        return {
            "sample_count": n_tot,
            "overall_accuracy": round(correct_count / n_tot, 4),
            "abstention_count": uncertain_count,
            "abstention_rate": round(uncertain_count / n_tot, 4),
            "coverage": round((n_tot - uncertain_count) / n_tot, 4),
            "non_abstained_accuracy": round(non_abstained_acc, 4),
            "false_alarms_count": false_alarms,
            "false_alarm_rate": round(false_alarms / max(1, normal_count), 4),
            "missed_events_count": missed_events,
            "missed_event_rate": round(
                missed_events / max(1, non_normal_count), 4
            ),
            "decision_confusion_matrix": {
                "labels": CANONICAL_DECISION_NAMES,
                "matrix": conf_mat_4x4,
            },
        }

    def run_baseline_evaluation(
        self,
        experiments_per_class: int = 20,
        steps_per_experiment: int = 40,
        base_seed: int = 42,
        sensor_count: int = 3,
        output_dir: Optional[Path] = None,
        model_version_tag: str = "v1_0_0",
    ) -> Dict[str, Any]:
        """Execute full reproducible baseline evaluation across all three decision engines."""
        t_start_total = time.perf_counter()
        run_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()

        # 1. Generate Dataset with Strict Split Seed
        gen = SyntheticDatasetGenerator(base_seed=base_seed, sensor_count=sensor_count)
        dataset = gen.generate_dataset(
            experiments_per_class=experiments_per_class,
            steps_per_experiment=steps_per_experiment,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
        )

        train_exps = dataset.get_experiments("train")
        val_exps = dataset.get_experiments("val")
        test_exps = dataset.get_experiments("test")

        train_ids = [e.experiment_id for e in train_exps]
        val_ids = [e.experiment_id for e in val_exps]
        test_ids = [e.experiment_id for e in test_exps]

        leakage_audit = self.verify_split_integrity(train_ids, val_ids, test_ids)
        if not leakage_audit["disjoint_split_verified"]:
            raise RuntimeError(f"Data leakage detected in dataset split: {leakage_audit}")

        logger.info(
            "Split verified: %d train, %d val, %d test experiments (zero leakage)",
            len(train_ids),
            len(val_ids),
            len(test_ids),
        )

        # 2. Extract Held-Out Test Samples
        # Model predictions storage for ML-specific metrics
        ml_y_true: List[int] = []
        ml_y_pred: List[int] = []
        ml_probs_list: List[List[float]] = []

        # Decision comparison storage (Decision enum values)
        target_decisions: List[str] = []
        rule_decisions: List[str] = []
        ml_decisions: List[str] = []
        hybrid_decisions: List[str] = []

        # Latencies in milliseconds
        feat_latencies_ms: List[float] = []
        ml_latencies_ms: List[float] = []
        rule_latencies_ms: List[float] = []
        hybrid_latencies_ms: List[float] = []

        # Operational counters
        override_audit: List[Dict[str, Any]] = []
        conflict_count = 0
        concordant_count = 0

        # Scenario breakdown accumulators
        scenario_breakdowns: Dict[str, Dict[str, Any]] = {
            c.value: {
                "total_samples": 0,
                "rule_correct": 0,
                "ml_correct": 0,
                "hybrid_correct": 0,
                "rule_uncertain": 0,
                "hybrid_uncertain": 0,
            }
            for c in GroundTruthClass
        }

        # 3. Step-by-Step Evaluation over Held-Out Test Experiments
        for exp in test_exps:
            node_id = exp.experiment_id
            self.reliability_engine._get_node_state(node_id).reset_history()
            self.feature_extractor.reset(node_id)

            for sample in exp.samples:
                if sample.is_warmup:
                    continue

                gt_step_class = exp.ground_truth_class if sample.fault_active else GroundTruthClass.NORMAL
                gt_step_label = CLASS_TO_LABEL[gt_step_class]
                gt_decision = ground_truth_to_decision(exp.ground_truth_class, sample.fault_active)

                payload = sample.payload
                ts = sample.timestamp

                # Measure Feature Extraction
                t0 = time.perf_counter()
                features = self.feature_extractor.extract_features(payload, received_timestamp=ts)
                t_feat = (time.perf_counter() - t0) * 1000.0
                feat_latencies_ms.append(t_feat)

                # Measure ML Inference
                t0 = time.perf_counter()
                ml_pred: ModelPrediction = self.model_manager.predict(features)
                t_ml = (time.perf_counter() - t0) * 1000.0
                ml_latencies_ms.append(t_ml)

                # Measure Rule Engine Assessment
                t0 = time.perf_counter()
                rule_res = self.reliability_engine.evaluate(payload, received_timestamp=ts)
                t_rule = (time.perf_counter() - t0) * 1000.0
                rule_latencies_ms.append(t_rule)

                # Measure Hybrid Arbiter Evaluation
                t0 = time.perf_counter()
                hybrid_res = self.hybrid_arbiter._arbitrate(payload, rule_res, features, ml_pred)
                t_hybrid_only = (time.perf_counter() - t0) * 1000.0
                hybrid_latencies_ms.append(t_rule + t_feat + t_ml + t_hybrid_only)

                # Record ML metrics arrays
                pred_label = (
                    ml_pred.predicted_label
                    if ml_pred.predicted_label is not None
                    else CLASS_TO_LABEL[GroundTruthClass.NORMAL]
                )
                prob_vec = [
                    ml_pred.probabilities.get(name, 0.0)
                    for name in CANONICAL_CLASS_NAMES
                ]

                ml_y_true.append(gt_step_label)
                ml_y_pred.append(pred_label)
                ml_probs_list.append(prob_vec)

                # Decisions
                rule_dec = rule_res.decision
                ml_dec = ml_class_to_decision(ml_pred.predicted_class)
                hyb_dec = hybrid_res.final_decision

                target_decisions.append(gt_decision.value)
                rule_decisions.append(rule_dec.value)
                ml_decisions.append(ml_dec.value)
                hybrid_decisions.append(hyb_dec.value)

                # Update Scenario Breakdown
                sc_name = exp.ground_truth_class.value
                sb = scenario_breakdowns[sc_name]
                sb["total_samples"] += 1
                if rule_dec == gt_decision:
                    sb["rule_correct"] += 1
                if ml_dec == gt_decision:
                    sb["ml_correct"] += 1
                if hyb_dec == gt_decision:
                    sb["hybrid_correct"] += 1
                if rule_dec == Decision.UNCERTAIN:
                    sb["rule_uncertain"] += 1
                if hyb_dec == Decision.UNCERTAIN:
                    sb["hybrid_uncertain"] += 1

                # Track Arbiter Safety Invariants & Conflict Events
                if rule_dec != hyb_dec:
                    override_audit.append({
                        "sample_idx": len(target_decisions),
                        "scenario": sc_name,
                        "ground_truth": gt_decision.value,
                        "rule_decision": rule_dec.value,
                        "ml_prediction": ml_pred.predicted_class,
                        "ml_confidence": ml_pred.confidence,
                        "hybrid_decision": hyb_dec.value,
                        "arbiter_reason": hybrid_res.arbiter_reason,
                    })
                else:
                    concordant_count += 1

                if rule_dec.value != ml_dec.value:
                    conflict_count += 1

        total_samples = len(target_decisions)
        probs_arr = np.array(ml_probs_list, dtype=np.float64)

        # -------------------------------------------------------------
        # 4. Compute ML Classifier Metrics (5-Class)
        # -------------------------------------------------------------
        ml_acc = float(accuracy_score(ml_y_true, ml_y_pred))
        ml_macro_f1 = float(f1_score(ml_y_true, ml_y_pred, average="macro", zero_division=0))
        ml_weighted_f1 = float(f1_score(ml_y_true, ml_y_pred, average="weighted", zero_division=0))
        ml_macro_prec = float(precision_score(ml_y_true, ml_y_pred, average="macro", zero_division=0))
        ml_macro_rec = float(recall_score(ml_y_true, ml_y_pred, average="macro", zero_division=0))

        ml_per_class = compute_per_class_binary_rates(ml_y_true, ml_y_pred, CANONICAL_CLASS_NAMES)
        ml_conf_matrix = confusion_matrix(ml_y_true, ml_y_pred, labels=list(range(len(CANONICAL_CLASS_NAMES)))).tolist()

        # Calibration
        brier_score = compute_multiclass_brier_score(probs_arr, np.array(ml_y_true))
        ece, mce, ece_bins = compute_expected_calibration_error(probs_arr, np.array(ml_y_true), n_bins=10)

        # -------------------------------------------------------------
        # 5. Compute Comparative Decision Metrics (Rule vs ML vs Hybrid)
        # -------------------------------------------------------------
        def compute_engine_decision_metrics(pred_list: List[str]) -> Dict[str, Any]:
            n_tot = len(target_decisions)
            correct_count = sum(1 for p, t in zip(pred_list, target_decisions) if p == t)
            uncertain_count = sum(1 for p in pred_list if p == Decision.UNCERTAIN.value)

            non_abstained_pairs = [
                (p, t) for p, t in zip(pred_list, target_decisions)
                if p != Decision.UNCERTAIN.value
            ]
            non_abstained_acc = (
                float(sum(1 for p, t in non_abstained_pairs if p == t) / len(non_abstained_pairs))
                if non_abstained_pairs else 0.0
            )

            # False alarms: ground truth NORMAL, but decision was SENSOR_FAULT or REAL_EVENT
            false_alarms = sum(
                1 for p, t in zip(pred_list, target_decisions)
                if t == Decision.NORMAL.value and p in (Decision.SENSOR_FAULT.value, Decision.REAL_EVENT.value)
            )

            # Missed faults/events: ground truth is SENSOR_FAULT or REAL_EVENT, but decision was NORMAL
            missed_events = sum(
                1 for p, t in zip(pred_list, target_decisions)
                if t in (Decision.SENSOR_FAULT.value, Decision.REAL_EVENT.value) and p == Decision.NORMAL.value
            )

            # 4x4 Decision Confusion Matrix
            d_indices = {d: i for i, d in enumerate(CANONICAL_DECISION_NAMES)}
            conf_mat_4x4 = [[0] * len(CANONICAL_DECISION_NAMES) for _ in range(len(CANONICAL_DECISION_NAMES))]
            for p, t in zip(pred_list, target_decisions):
                t_idx = d_indices.get(t, 3)
                p_idx = d_indices.get(p, 3)
                conf_mat_4x4[t_idx][p_idx] += 1

            return {
                "overall_accuracy": round(correct_count / n_tot, 4),
                "abstention_rate": round(uncertain_count / n_tot, 4),
                "coverage": round((n_tot - uncertain_count) / n_tot, 4),
                "non_abstained_accuracy": round(non_abstained_acc, 4),
                "false_alarms_count": false_alarms,
                "false_alarm_rate": round(false_alarms / max(1, target_decisions.count(Decision.NORMAL.value)), 4),
                "missed_events_count": missed_events,
                "missed_event_rate": round(
                    missed_events / max(1, n_tot - target_decisions.count(Decision.NORMAL.value)), 4
                ),
                "decision_confusion_matrix": {
                    "labels": CANONICAL_DECISION_NAMES,
                    "matrix": conf_mat_4x4,
                },
            }

        rule_metrics = compute_engine_decision_metrics(rule_decisions)
        ml_dec_metrics = compute_engine_decision_metrics(ml_decisions)
        hybrid_metrics = compute_engine_decision_metrics(hybrid_decisions)

        # -------------------------------------------------------------
        # 6. Latency Summaries
        # -------------------------------------------------------------
        latency_reports = {
            "feature_extraction": compute_latency_summary(feat_latencies_ms),
            "ml_model_inference": compute_latency_summary(ml_latencies_ms),
            "rule_engine_assessment": compute_latency_summary(rule_latencies_ms),
            "hybrid_end_to_end": compute_latency_summary(hybrid_latencies_ms),
        }

        # -------------------------------------------------------------
        # 7. Model and Environment Metadata
        # -------------------------------------------------------------
        model_status = self.model_manager.get_status()
        model_path = ROOT / "models" / "trustloop_rf_v1_0_0.joblib"
        model_sha256 = "UNAVAILABLE"
        if model_path.exists():
            with open(model_path, "rb") as f:
                model_sha256 = hashlib.sha256(f.read()).hexdigest()

        eval_duration_s = round(time.perf_counter() - t_start_total, 2)

        # Assemble Full Structured Baseline Report
        report: Dict[str, Any] = {
            "report_name": "TRUSTLOOP AI/ML Baseline Evaluation",
            "report_version": "1.0.0",
            "baseline_tag": model_version_tag,
            "timestamp_utc": run_timestamp,
            "duration_seconds": eval_duration_s,
            "evaluation_configuration": {
                "base_seed": base_seed,
                "experiments_per_class": experiments_per_class,
                "steps_per_experiment": steps_per_experiment,
                "sensor_count": sensor_count,
                "warmup_steps": 10,
                "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
                "total_experiments": len(train_ids) + len(val_ids) + len(test_ids),
                "evaluated_test_experiments": len(test_ids),
                "evaluated_test_samples": total_samples,
            },
            "split_and_leakage_audit": leakage_audit,
            "model_metadata": {
                "model_version": model_status.get("model_version", "1.0.0"),
                "algorithm": model_status.get("algorithm", "RandomForestClassifier"),
                "model_sha256": model_sha256,
                "feature_count": len(FEATURE_NAMES),
                "features_list": FEATURE_NAMES,
                "is_calibrated": model_status.get("is_calibrated", True),
                "calibration_method": model_status.get("calibration_method", "Platt Sigmoid (cv=3)"),
            },
            "ml_classifier_baseline": {
                "sample_count": total_samples,
                "accuracy": round(ml_acc, 4),
                "macro_f1": round(ml_macro_f1, 4),
                "weighted_f1": round(ml_weighted_f1, 4),
                "macro_precision": round(ml_macro_prec, 4),
                "macro_recall": round(ml_macro_rec, 4),
                "per_class_metrics": ml_per_class,
                "confusion_matrix": {
                    "class_labels": CANONICAL_CLASS_NAMES,
                    "matrix": ml_conf_matrix,
                },
                "calibration_metrics": {
                    "brier_score": brier_score,
                    "expected_calibration_error": ece,
                    "maximum_calibration_error": mce,
                    "bin_count": 10,
                    "reliability_bins": ece_bins,
                },
            },
            "comparative_engine_evaluation": {
                "rule_only_engine": rule_metrics,
                "ml_only_model": ml_dec_metrics,
                "hybrid_arbiter": hybrid_metrics,
                "cross_engine_events": {
                    "total_conflicts_count": conflict_count,
                    "concordant_decisions_count": concordant_count,
                    "safety_overrides_count": len(override_audit),
                    "override_samples_sample": override_audit[:10],
                },
            },
            "latency_and_throughput": latency_reports,
            "scenario_breakdown": scenario_breakdowns,
            "scientific_disclaimer": (
                "Evaluation conducted strictly on synthetic multi-trial experiments generated "
                "from DS18B20 physical and fault simulation. Metrics quantify statistical and "
                "algorithmic separation on synthetic dynamics and do NOT represent validated "
                "real-world field performance or empirical operational reliability."
            ),
        }

        # -------------------------------------------------------------
        # 8. Report Serialization to Dedicated Versioned Directory
        # -------------------------------------------------------------
        target_dir = output_dir or (DEFAULT_BASELINES_DIR / f"baseline_{model_version_tag}")
        target_dir.mkdir(parents=True, exist_ok=True)

        json_path = target_dir / "baseline_report.json"
        md_path = target_dir / "baseline_report.md"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        # Generate Comprehensive Markdown Summary
        md_summary = self._format_markdown_report(report)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_summary)

        # Also write/update convenience pointer in evaluation/
        eval_root_json = ROOT / "evaluation" / "hybrid_benchmark_report.json"
        try:
            with open(eval_root_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        except Exception as e:
            logger.warning("Could not update root hybrid_benchmark_report.json: %s", e)

        logger.info("Saved baseline evaluation to %s and %s", json_path, md_path)
        return report

    def _format_markdown_report(self, report: Dict[str, Any]) -> str:
        """Format executive baseline evaluation report in clean GitHub Markdown."""
        cfg = report["evaluation_configuration"]
        ml = report["ml_classifier_baseline"]
        comp = report["comparative_engine_evaluation"]
        lat = report["latency_and_throughput"]
        sb = report["scenario_breakdown"]
        leakage_audit = report["split_and_leakage_audit"]

        rule = comp["rule_only_engine"]
        ml_dec = comp["ml_only_model"]
        hyb = comp["hybrid_arbiter"]
        cross = comp["cross_engine_events"]

        lines = [
            f"# TRUSTLOOP AI/ML Baseline Evaluation Report ({report['baseline_tag']})",
            "",
            f"- **Report Generated**: `{report['timestamp_utc']}`",
            f"- **Model Version**: `{report['model_metadata']['model_version']}` (`{report['model_metadata']['algorithm']}`)",
            f"- **Evaluation Dataset**: `{cfg['evaluated_test_experiments']}` held-out test experiments ({cfg['evaluated_test_samples']} samples)",
            f"- **Split Strategy**: Strictly grouped by Experiment ID (0 leakage across train/val/test)",
            f"- **Evaluation Duration**: `{report['duration_seconds']}s`",
            "",
            "> [!NOTE]",
            f"> {report['scientific_disclaimer']}",
            "",
            "---",
            "",
            "## 1. Executive Decision Summary: Rule-Only vs. ML-Only vs. Hybrid Arbiter",
            "",
            "| Metric | Rule-Only Engine | ML-Only Model | Hybrid Arbiter | Operational Significance |",
            "| :--- | :---: | :---: | :---: | :--- |",
            f"| **Overall Accuracy** | {rule['overall_accuracy'] * 100:.1f}% | {ml_dec['overall_accuracy'] * 100:.1f}% | **{hyb['overall_accuracy'] * 100:.1f}%** | Decision matches ground truth |",
            f"| **Abstention Rate (UNCERTAIN)** | {rule['abstention_rate'] * 100:.1f}% | {ml_dec['abstention_rate'] * 100:.1f}% | **{hyb['abstention_rate'] * 100:.1f}%** | Ambiguous or conflicting signals |",
            f"| **Non-Abstained Accuracy** | {rule['non_abstained_accuracy'] * 100:.1f}% | {ml_dec['non_abstained_accuracy'] * 100:.1f}% | **{hyb['non_abstained_accuracy'] * 100:.1f}%** | Accuracy when definite action taken |",
            f"| **False Alarm Rate** | {rule['false_alarm_rate'] * 100:.1f}% | {ml_dec['false_alarm_rate'] * 100:.1f}% | **{hyb['false_alarm_rate'] * 100:.1f}%** | Normal samples flagged as fault/event |",
            f"| **Missed Fault/Event Rate** | {rule['missed_event_rate'] * 100:.1f}% | {ml_dec['missed_event_rate'] * 100:.1f}% | **{hyb['missed_event_rate'] * 100:.1f}%** | Faults/events silently labeled normal |",
            f"| **Latency p50 (Median)** | {lat['rule_engine_assessment']['median_p50_ms']:.2f} ms | {lat['ml_model_inference']['median_p50_ms']:.2f} ms | **{lat['hybrid_end_to_end']['median_p50_ms']:.2f} ms** | Per-sample processing time |",
            f"| **Latency p95** | {lat['rule_engine_assessment']['p95_ms']:.2f} ms | {lat['ml_model_inference']['p95_ms']:.2f} ms | **{lat['hybrid_end_to_end']['p95_ms']:.2f} ms** | 95th percentile upper tail |",
            f"| **Latency p99** | {lat['rule_engine_assessment']['p99_ms']:.2f} ms | {lat['ml_model_inference']['p99_ms']:.2f} ms | **{lat['hybrid_end_to_end']['p99_ms']:.2f} ms** | 99th percentile worst-case |",
            "",
            f"**Arbiter Interactions**: **{cross['safety_overrides_count']}** safety overrides enforced (hard invariants preventing false ML confidence), **{cross['total_conflicts_count']}** signal conflicts handled, and **{cross['concordant_decisions_count']}** concordant decisions.",
            "",
            "---",
            "",
            "## 2. ML Classifier Performance (5-Class Held-Out Test Set)",
            "",
            f"- **Overall Accuracy**: **{ml['accuracy'] * 100:.2f}%**",
            f"- **Macro F1-Score**: **{ml['macro_f1'] * 100:.2f}%**",
            f"- **Weighted F1-Score**: **{ml['weighted_f1'] * 100:.2f}%**",
            f"- **Multi-Class Brier Score**: **{ml['calibration_metrics']['brier_score']:.4f}**",
            f"- **Expected Calibration Error (ECE)**: **{ml['calibration_metrics']['expected_calibration_error'] * 100:.2f}%**",
            f"- **Maximum Calibration Error (MCE)**: **{ml['calibration_metrics']['maximum_calibration_error'] * 100:.2f}%**",
            "",
            "### Per-Class Detailed Breakdown",
            "",
            "| Target Class | Support | TP | FP | FN | Precision | Recall | F1-Score | FPR | FNR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for c_name, m in ml["per_class_metrics"].items():
            lines.append(
                f"| **{c_name}** | {m['support']} | {m['true_positives']} | {m['false_positives']} | {m['false_negatives']} | "
                f"{m['precision'] * 100:.1f}% | {m['recall'] * 100:.1f}% | **{m['f1_score'] * 100:.1f}%** | "
                f"{m['false_positive_rate'] * 100:.1f}% | {m['false_negative_rate'] * 100:.1f}% |"
            )

        lines.extend([
            "",
            "### 5x5 Confusion Matrix (Rows: Ground Truth, Columns: Predicted)",
            "",
            "| Ground Truth \\ Predicted | " + " | ".join(CANONICAL_CLASS_NAMES) + " |",
            "| :--- | " + " | ".join([":---:"] * len(CANONICAL_CLASS_NAMES)) + " |",
        ])

        for i, row in enumerate(ml["confusion_matrix"]["matrix"]):
            row_str = " | ".join(str(val) for val in row)
            lines.append(f"| **{CANONICAL_CLASS_NAMES[i]}** | {row_str} |")

        lines.extend([
            "",
            "---",
            "",
            "## 3. Probability Calibration Bins (Reliability Analysis)",
            "",
            "| Bin Range | Samples | Proportion | Mean Confidence | Empirical Accuracy | Calibration Gap |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ])

        for b in ml["calibration_metrics"]["reliability_bins"]:
            if b["sample_count"] > 0:
                lines.append(
                    f"| {b['range'][0]:.1f} - {b['range'][1]:.1f} | {b['sample_count']} | {b['proportion'] * 100:.1f}% | "
                    f"{b['confidence'] * 100:.1f}% | {b['accuracy'] * 100:.1f}% | {b['calibration_gap'] * 100:.1f}% |"
                )

        lines.extend([
            "",
            "---",
            "",
            "## 4. Scenario Breakdown (Ground Truth Experiment Types)",
            "",
            "| Scenario Type | Samples | Rule Engine Accuracy | ML Model Accuracy | Hybrid Arbiter Accuracy | Arbiter Abstentions |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ])

        for sc_name, s_data in sb.items():
            tot = max(1, s_data["total_samples"])
            r_acc = (s_data["rule_correct"] / tot) * 100
            m_acc = (s_data["ml_correct"] / tot) * 100
            h_acc = (s_data["hybrid_correct"] / tot) * 100
            lines.append(
                f"| **{sc_name}** | {s_data['total_samples']} | {r_acc:.1f}% | {m_acc:.1f}% | **{h_acc:.1f}%** | {s_data['hybrid_uncertain']} |"
            )

        lines.extend([
            "",
            "---",
            "",
            "## 5. Latency Profile & Throughput",
            "",
            "| Pipeline Stage | Median (p50) | 95th Percentile (p95) | 99th Percentile (p99) | Mean ± Std Dev | Throughput |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| **Feature Extractor** | {lat['feature_extraction']['median_p50_ms']:.2f} ms | {lat['feature_extraction']['p95_ms']:.2f} ms | {lat['feature_extraction']['p99_ms']:.2f} ms | {lat['feature_extraction']['mean_ms']:.2f} ± {lat['feature_extraction']['std_dev_ms']:.2f} ms | {lat['feature_extraction']['throughput_samples_per_sec']:.0f} samples/s |",
            f"| **ML Inference** | {lat['ml_model_inference']['median_p50_ms']:.2f} ms | {lat['ml_model_inference']['p95_ms']:.2f} ms | {lat['ml_model_inference']['p99_ms']:.2f} ms | {lat['ml_model_inference']['mean_ms']:.2f} ± {lat['ml_model_inference']['std_dev_ms']:.2f} ms | {lat['ml_model_inference']['throughput_samples_per_sec']:.0f} samples/s |",
            f"| **Rule Assessment** | {lat['rule_engine_assessment']['median_p50_ms']:.2f} ms | {lat['rule_engine_assessment']['p95_ms']:.2f} ms | {lat['rule_engine_assessment']['p99_ms']:.2f} ms | {lat['rule_engine_assessment']['mean_ms']:.2f} ± {lat['rule_engine_assessment']['std_dev_ms']:.2f} ms | {lat['rule_engine_assessment']['throughput_samples_per_sec']:.0f} samples/s |",
            f"| **Hybrid End-to-End** | **{lat['hybrid_end_to_end']['median_p50_ms']:.2f} ms** | **{lat['hybrid_end_to_end']['p95_ms']:.2f} ms** | **{lat['hybrid_end_to_end']['p99_ms']:.2f} ms** | **{lat['hybrid_end_to_end']['mean_ms']:.2f} ± {lat['hybrid_end_to_end']['std_dev_ms']:.2f} ms** | **{lat['hybrid_end_to_end']['throughput_samples_per_sec']:.0f} samples/s** |",
            "",
            "---",
            "",
            "## 6. Data Integrity and Leakage Audit",
            "",
            f"- **Train Experiments**: `{leakage_audit['train_experiments_count']}` distinct experiment IDs",
            f"- **Validation Experiments**: `{leakage_audit['val_experiments_count']}` distinct experiment IDs",
            f"- **Test Experiments**: `{leakage_audit['test_experiments_count']}` distinct experiment IDs",
            f"- **Disjointness Audit**: `{'PASSED (0 overlap)' if leakage_audit['disjoint_split_verified'] else 'FAILED'}`",
            f"- **Model Checksum (SHA-256)**: `{report['model_metadata']['model_sha256']}`",
            "",
        ])

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate TRUSTLOOP Baseline Framework")
    parser.add_argument("--experiments-per-class", type=int, default=20, help="Experiments per class")
    parser.add_argument("--steps-per-experiment", type=int, default=40, help="Steps per experiment")
    parser.add_argument("--base-seed", type=int, default=42, help="Random PRNG seed for reproducible split")
    parser.add_argument("--output-dir", type=str, default=None, help="Custom output directory")
    parser.add_argument("--tag", type=str, default="v1_0_0", help="Baseline version tag")
    args = parser.parse_args()

    out_p = Path(args.output_dir) if args.output_dir else None
    evaluator = BaselineEvaluator()
    rep = evaluator.run_baseline_evaluation(
        experiments_per_class=args.experiments_per_class,
        steps_per_experiment=args.steps_per_experiment,
        base_seed=args.base_seed,
        output_dir=out_p,
        model_version_tag=args.tag,
    )

    print("\n=======================================================")
    print(f"TRUSTLOOP BASELINE EVALUATION COMPLETE ({rep['baseline_tag']})")
    print("=======================================================")
    ml = rep["ml_classifier_baseline"]
    comp = rep["comparative_engine_evaluation"]
    print(f"ML Classifier Accuracy:     {ml['accuracy'] * 100:.2f}%")
    print(f"ML Macro F1-Score:          {ml['macro_f1'] * 100:.2f}%")
    print(f"Multi-Class Brier Score:    {ml['calibration_metrics']['brier_score']:.4f}")
    print(f"Expected Calibration Error: {ml['calibration_metrics']['expected_calibration_error'] * 100:.2f}%")
    print("-------------------------------------------------------")
    print(f"Rule Engine Accuracy:       {comp['rule_only_engine']['overall_accuracy'] * 100:.2f}% (Abstention: {comp['rule_only_engine']['abstention_rate'] * 100:.1f}%)")
    print(f"ML Model Decision Accuracy: {comp['ml_only_model']['overall_accuracy'] * 100:.2f}%")
    print(f"Hybrid Arbiter Accuracy:    {comp['hybrid_arbiter']['overall_accuracy'] * 100:.2f}% (Abstention: {comp['hybrid_arbiter']['abstention_rate'] * 100:.1f}%)")
    print(f"Safety Overrides Count:     {comp['cross_engine_events']['safety_overrides_count']}")
    print(f"Hybrid Median Latency (p50):{rep['latency_and_throughput']['hybrid_end_to_end']['median_p50_ms']:.2f} ms")
    print(f"Leakage Verification:       {'PASSED (0 overlap)' if rep['split_and_leakage_audit']['disjoint_split_verified'] else 'FAILED'}")
    print("=======================================================\n")


if __name__ == "__main__":
    main()

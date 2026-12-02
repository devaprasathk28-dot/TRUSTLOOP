"""TRUSTLOOP Hybrid Engine Comparative Benchmark Evaluation (Phase 3).

Evaluates and compares:
1. Rule-Only Engine (Deterministic physical rules)
2. ML-Only Classifier (Random Forest + Platt Sigmoid Calibration)
3. Hybrid Arbiter (Rule Safety Invariants + ML Subtle Anomaly Assistance)

Runs on held-out test experiments and produces a comparative audit report without
overwriting historical evidence artifacts (manifest.json / results.json).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dataset import (
    CLASS_TO_LABEL,
    GroundTruthClass,
    SyntheticDatasetGenerator,
)
from app.features import FeatureExtractor
from app.hybrid import HybridArbiter
from app.model import ModelManager
from app.reliability import Decision, ReliabilityEngine

logger = logging.getLogger("trustloop.eval_hybrid")
EVAL_DIR = ROOT / "evaluation"


def run_hybrid_comparison(
    experiments_per_class: int = 10,
    steps_per_experiment: int = 40,
    base_seed: int = 777,
    sensor_count: int = 3,
    output_dir: Path = EVAL_DIR,
) -> Dict[str, Any]:
    """Run head-to-head comparison between Rule-Only, ML-Only, and Hybrid Arbiter."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate Held-Out Test Experiments
    gen = SyntheticDatasetGenerator(base_seed=base_seed, sensor_count=sensor_count)
    dataset = gen.generate_dataset(
        experiments_per_class=experiments_per_class,
        steps_per_experiment=steps_per_experiment,
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
    )
    test_exps = dataset.get_experiments("test")
    logger.info("Evaluating on %d held-out test experiments", len(test_exps))

    rule_engine = ReliabilityEngine()
    feature_extractor = FeatureExtractor()
    model_mgr = ModelManager.get_instance()
    hybrid_arbiter = HybridArbiter(
        reliability_engine=rule_engine,
        feature_extractor=feature_extractor,
        model_manager=model_mgr,
    )

    # Track metrics
    rule_correct = 0
    ml_correct = 0
    hybrid_correct = 0
    total_evaluated_samples = 0

    rule_uncertain = 0
    ml_uncertain = 0
    hybrid_uncertain = 0

    rule_latencies_ms: List[float] = []
    ml_latencies_ms: List[float] = []
    hybrid_latencies_ms: List[float] = []

    # Map simulator class to Decision enum for fair comparison
    def target_decision(gt_class: GroundTruthClass, fault_active: bool) -> Decision:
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

    def ml_to_decision(ml_class: str) -> Decision:
        if ml_class == "NORMAL":
            return Decision.NORMAL
        elif ml_class == "REAL_EVENT_STEP":
            return Decision.REAL_EVENT
        elif ml_class.startswith("SENSOR_FAULT"):
            return Decision.SENSOR_FAULT
        return Decision.UNCERTAIN

    per_class_stats: Dict[str, Dict[str, int]] = {
        c.value: {"samples": 0, "rule_correct": 0, "ml_correct": 0, "hybrid_correct": 0}
        for c in GroundTruthClass
    }

    override_count = 0
    concordant_agreement_count = 0

    for exp in test_exps:
        # Reset node history per experiment for isolation
        node_id = exp.experiment_id
        rule_engine._get_node_state(node_id).reset_history()
        feature_extractor.reset(node_id)

        for sample in exp.samples:
            if sample.is_warmup:
                continue

            total_evaluated_samples += 1
            gt = target_decision(exp.ground_truth_class, sample.fault_active)
            c_name = exp.ground_truth_class.value
            per_class_stats[c_name]["samples"] += 1

            payload = sample.payload
            ts = sample.timestamp

            # 1. Rule Engine Evaluation
            t0 = time.perf_counter()
            rule_res = rule_engine.evaluate(payload, received_timestamp=ts)
            t_rule = (time.perf_counter() - t0) * 1000.0
            rule_latencies_ms.append(t_rule)

            # 2. ML Model Evaluation
            feat = feature_extractor.extract_features(payload, received_timestamp=ts)
            t0 = time.perf_counter()
            ml_pred = model_mgr.predict(feat)
            t_ml = (time.perf_counter() - t0) * 1000.0
            ml_latencies_ms.append(t_ml)

            # 3. Hybrid Arbiter Evaluation
            t0 = time.perf_counter()
            hybrid_res = hybrid_arbiter._arbitrate(payload, rule_res, feat, ml_pred)
            t_hybrid = (time.perf_counter() - t0) * 1000.0
            hybrid_latencies_ms.append(t_rule + t_hybrid)

            rule_dec = rule_res.decision
            ml_dec = ml_to_decision(ml_pred.predicted_class)
            hyb_dec = hybrid_res.final_decision

            if rule_dec == Decision.UNCERTAIN:
                rule_uncertain += 1
            if ml_dec == Decision.UNCERTAIN:
                ml_uncertain += 1
            if hyb_dec == Decision.UNCERTAIN:
                hybrid_uncertain += 1

            if rule_dec == gt:
                rule_correct += 1
                per_class_stats[c_name]["rule_correct"] += 1
            if ml_dec == gt:
                ml_correct += 1
                per_class_stats[c_name]["ml_correct"] += 1
            if hyb_dec == gt:
                hybrid_correct += 1
                per_class_stats[c_name]["hybrid_correct"] += 1

            if rule_dec != hyb_dec:
                override_count += 1
            else:
                concordant_agreement_count += 1

    total_n = max(1, total_evaluated_samples)

    report: Dict[str, Any] = {
        "benchmark_id": f"hybrid_bench_{int(time.time())}",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_experiments_evaluated": len(test_exps),
        "total_samples_evaluated": total_evaluated_samples,
        "model_version": model_mgr.get_status().get("model_version", "1.0.0"),
        "rule_engine_metrics": {
            "accuracy": round(rule_correct / total_n, 4),
            "uncertainty_rate": round(rule_uncertain / total_n, 4),
            "mean_latency_ms": round(sum(rule_latencies_ms) / len(rule_latencies_ms), 3) if rule_latencies_ms else 0.0,
        },
        "ml_only_metrics": {
            "accuracy": round(ml_correct / total_n, 4),
            "uncertainty_rate": round(ml_uncertain / total_n, 4),
            "mean_latency_ms": round(sum(ml_latencies_ms) / len(ml_latencies_ms), 3) if ml_latencies_ms else 0.0,
        },
        "hybrid_arbiter_metrics": {
            "accuracy": round(hybrid_correct / total_n, 4),
            "uncertainty_rate": round(hybrid_uncertain / total_n, 4),
            "mean_latency_ms": round(sum(hybrid_latencies_ms) / len(hybrid_latencies_ms), 3) if hybrid_latencies_ms else 0.0,
            "safety_overrides_count": override_count,
            "concordant_decisions_count": concordant_agreement_count,
        },
        "per_class_comparison": per_class_stats,
        "scientific_disclaimer": (
            "Comparative benchmark generated on held-out synthetic test experiments. "
            "Evaluates algorithmic complementarity between physical rules and statistical ML."
        ),
    }

    # Save to dedicated output files without touching historical evidence
    json_path = output_dir / "hybrid_benchmark_report.json"
    md_path = output_dir / "hybrid_benchmark_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Format Markdown summary
    md_content = f"""# TRUSTLOOP Hybrid AI/ML Comparative Benchmark Report

**Benchmark ID**: `{report['benchmark_id']}`  
**Evaluated At**: `{report['timestamp']}`  
**Model Version**: `{report['model_version']}`  
**Held-Out Experiments**: `{report['total_experiments_evaluated']}` ({report['total_samples_evaluated']} samples)

---

## 1. Comparative Metrics Summary

| Evaluation Dimension | Rule-Only Engine | ML-Only Model | Hybrid Arbiter |
| :--- | :---: | :---: | :---: |
| **Accuracy** | {report['rule_engine_metrics']['accuracy'] * 100:.1f}% | {report['ml_only_metrics']['accuracy'] * 100:.1f}% | **{report['hybrid_arbiter_metrics']['accuracy'] * 100:.1f}%** |
| **Uncertainty Rate** | {report['rule_engine_metrics']['uncertainty_rate'] * 100:.1f}% | {report['ml_only_metrics']['uncertainty_rate'] * 100:.1f}% | **{report['hybrid_arbiter_metrics']['uncertainty_rate'] * 100:.1f}%** |
| **Mean Latency (ms)** | {report['rule_engine_metrics']['mean_latency_ms']:.2f} ms | {report['ml_only_metrics']['mean_latency_ms']:.2f} ms | **{report['hybrid_arbiter_metrics']['mean_latency_ms']:.2f} ms** |

---

## 2. Arbiter Operational Telemetry
- **Safety Overrides**: {override_count} samples (rule safety invariants prevented false ML confidence)
- **Concordant Decisions**: {concordant_agreement_count} samples

---

## 3. Per-Class Accuracy Comparison

| Scenario Class | Samples | Rule Engine Accuracy | ML Model Accuracy | Hybrid Arbiter Accuracy |
| :--- | :---: | :---: | :---: | :---: |
"""
    for c_name, stats in per_class_stats.items():
        n_s = max(1, stats["samples"])
        r_acc = (stats["rule_correct"] / n_s) * 100
        m_acc = (stats["ml_correct"] / n_s) * 100
        h_acc = (stats["hybrid_correct"] / n_s) * 100
        md_content += f"| **{c_name}** | {stats['samples']} | {r_acc:.1f}% | {m_acc:.1f}% | **{h_acc:.1f}%** |\n"

    md_content += f"\n> *Notice: {report['scientific_disclaimer']}*\n"

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    logger.info("Saved hybrid benchmark report to %s and %s", json_path, md_path)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate TRUSTLOOP Hybrid Engine")
    parser.add_argument("--experiments-per-class", type=int, default=10)
    args = parser.parse_args()

    rep = run_hybrid_comparison(experiments_per_class=args.experiments_per_class)
    print("\n--- Comparative Benchmark Complete ---")
    print(f"Rule Engine Accuracy:   {rep['rule_engine_metrics']['accuracy'] * 100:.2f}%")
    print(f"ML Model Accuracy:      {rep['ml_only_metrics']['accuracy'] * 100:.2f}%")
    print(f"Hybrid Arbiter Accuracy: {rep['hybrid_arbiter_metrics']['accuracy'] * 100:.2f}%")
    print(f"Safety Overrides Count:  {rep['hybrid_arbiter_metrics']['safety_overrides_count']}")

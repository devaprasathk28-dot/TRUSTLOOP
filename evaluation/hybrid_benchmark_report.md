# TRUSTLOOP Hybrid AI/ML Comparative Benchmark Report

**Benchmark ID**: `hybrid_bench_1792975154`  
**Evaluated At**: `2026-10-26T00:39:14.289102+00:00`  
**Model Version**: `1.0.0`  
**Held-Out Experiments**: `10` (300 samples)

---

## 1. Comparative Metrics Summary

| Evaluation Dimension | Rule-Only Engine | ML-Only Model | Hybrid Arbiter |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 63.7% | 81.0% | **81.0%** |
| **Uncertainty Rate** | 8.0% | 0.0% | **10.0%** |
| **Mean Latency (ms)** | 0.24 ms | 169.92 ms | **0.33 ms** |

---

## 2. Arbiter Operational Telemetry
- **Safety Overrides**: 85 samples (rule safety invariants prevented false ML confidence)
- **Concordant Decisions**: 215 samples

---

## 3. Per-Class Accuracy Comparison

| Scenario Class | Samples | Rule Engine Accuracy | ML Model Accuracy | Hybrid Arbiter Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **NORMAL** | 60 | 100.0% | 85.0% | **96.7%** |
| **SENSOR_FAULT_DRIFT** | 60 | 58.3% | 88.3% | **95.0%** |
| **SENSOR_FAULT_FLATLINE** | 60 | 56.7% | 63.3% | **56.7%** |
| **SENSOR_FAULT_SPIKE** | 60 | 68.3% | 95.0% | **100.0%** |
| **REAL_EVENT_STEP** | 60 | 35.0% | 73.3% | **56.7%** |

> *Notice: Comparative benchmark generated on held-out synthetic test experiments. Evaluates algorithmic complementarity between physical rules and statistical ML.*

# TRUSTLOOP AI/ML Baseline Evaluation Report (v1_0_0)

- **Report Generated**: `2026-10-26T10:54:29.423174+00:00`
- **Model Version**: `1.0.0` (`RandomForestClassifier + Platt Sigmoid Calibration`)
- **Evaluation Dataset**: `15` held-out test experiments (450 samples)
- **Split Strategy**: Strictly grouped by Experiment ID (0 leakage across train/val/test)
- **Evaluation Duration**: `149.39s`

> [!NOTE]
> Evaluation conducted strictly on synthetic multi-trial experiments generated from DS18B20 physical and fault simulation. Metrics quantify statistical and algorithmic separation on synthetic dynamics and do NOT represent validated real-world field performance or empirical operational reliability.

---

## 1. Executive Decision Summary: Rule-Only vs. ML-Only vs. Hybrid Arbiter

| Metric | Rule-Only Engine | ML-Only Model | Hybrid Arbiter | Operational Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Overall Accuracy** | 51.8% | 83.3% | **72.7%** | Decision matches ground truth |
| **Abstention Rate (UNCERTAIN)** | 18.9% | 0.0% | **20.9%** | Ambiguous or conflicting signals |
| **Non-Abstained Accuracy** | 63.8% | 83.3% | **91.8%** | Accuracy when definite action taken |
| **False Alarm Rate** | 0.0% | 21.1% | **0.0%** | Normal samples flagged as fault/event |
| **Missed Fault/Event Rate** | 55.7% | 12.7% | **12.2%** | Faults/events silently labeled normal |
| **Latency p50 (Median)** | 0.21 ms | 315.35 ms | **315.77 ms** | Per-sample processing time |
| **Latency p95** | 0.37 ms | 580.54 ms | **580.96 ms** | 95th percentile upper tail |
| **Latency p99** | 0.46 ms | 636.92 ms | **637.38 ms** | 99th percentile worst-case |

**Arbiter Interactions**: **184** safety overrides enforced (hard invariants preventing false ML confidence), **234** signal conflicts handled, and **266** concordant decisions.

---

## 2. ML Classifier Performance (5-Class Held-Out Test Set)

- **Overall Accuracy**: **82.67%**
- **Macro F1-Score**: **83.64%**
- **Weighted F1-Score**: **83.39%**
- **Multi-Class Brier Score**: **0.2726**
- **Expected Calibration Error (ECE)**: **5.39%**
- **Maximum Calibration Error (MCE)**: **10.63%**

### Per-Class Detailed Breakdown

| Target Class | Support | TP | FP | FN | Precision | Recall | F1-Score | FPR | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | 213 | 168 | 30 | 45 | 84.9% | 78.9% | **81.8%** | 12.7% | 21.1% |
| **SENSOR_FAULT_DRIFT** | 67 | 63 | 3 | 4 | 95.5% | 94.0% | **94.7%** | 0.8% | 6.0% |
| **SENSOR_FAULT_FLATLINE** | 56 | 29 | 44 | 27 | 39.7% | 51.8% | **45.0%** | 11.2% | 48.2% |
| **SENSOR_FAULT_SPIKE** | 47 | 45 | 1 | 2 | 97.8% | 95.7% | **96.8%** | 0.2% | 4.3% |
| **REAL_EVENT_STEP** | 67 | 67 | 0 | 0 | 100.0% | 100.0% | **100.0%** | 0.0% | 0.0% |

### 5x5 Confusion Matrix (Rows: Ground Truth, Columns: Predicted)

| Ground Truth \ Predicted | NORMAL | SENSOR_FAULT_DRIFT | SENSOR_FAULT_FLATLINE | SENSOR_FAULT_SPIKE | REAL_EVENT_STEP |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | 168 | 1 | 44 | 0 | 0 |
| **SENSOR_FAULT_DRIFT** | 3 | 63 | 0 | 1 | 0 |
| **SENSOR_FAULT_FLATLINE** | 27 | 0 | 29 | 0 | 0 |
| **SENSOR_FAULT_SPIKE** | 0 | 2 | 0 | 45 | 0 |
| **REAL_EVENT_STEP** | 0 | 0 | 0 | 0 | 67 |

---

## 3. Probability Calibration Bins (Reliability Analysis)

| Bin Range | Samples | Proportion | Mean Confidence | Empirical Accuracy | Calibration Gap |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.4 - 0.5 | 6 | 1.3% | 47.9% | 50.0% | 2.1% |
| 0.5 - 0.6 | 32 | 7.1% | 55.5% | 50.0% | 5.5% |
| 0.6 - 0.7 | 36 | 8.0% | 64.4% | 75.0% | 10.6% |
| 0.7 - 0.8 | 46 | 10.2% | 75.5% | 84.8% | 9.3% |
| 0.8 - 0.9 | 95 | 21.1% | 86.2% | 83.2% | 3.1% |
| 0.9 - 1.0 | 235 | 52.2% | 93.3% | 88.5% | 4.8% |

---

## 4. Scenario Breakdown (Ground Truth Experiment Types)

| Scenario Type | Samples | Rule Engine Accuracy | ML Model Accuracy | Hybrid Arbiter Accuracy | Arbiter Abstentions |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | 90 | 100.0% | 91.1% | **98.9%** | 1 |
| **SENSOR_FAULT_DRIFT** | 90 | 25.6% | 83.3% | **61.1%** | 32 |
| **SENSOR_FAULT_FLATLINE** | 90 | 60.0% | 58.9% | **56.7%** | 13 |
| **SENSOR_FAULT_SPIKE** | 90 | 47.8% | 93.3% | **93.3%** | 6 |
| **REAL_EVENT_STEP** | 90 | 25.6% | 90.0% | **53.3%** | 42 |

---

## 5. Latency Profile & Throughput

| Pipeline Stage | Median (p50) | 95th Percentile (p95) | 99th Percentile (p99) | Mean ± Std Dev | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Feature Extractor** | 0.11 ms | 0.18 ms | 0.23 ms | 0.12 ± 0.04 ms | 8446 samples/s |
| **ML Inference** | 315.35 ms | 580.54 ms | 636.92 ms | 330.49 ± 155.06 ms | 3 samples/s |
| **Rule Assessment** | 0.21 ms | 0.37 ms | 0.46 ms | 0.23 ± 0.08 ms | 4290 samples/s |
| **Hybrid End-to-End** | **315.77 ms** | **580.96 ms** | **637.38 ms** | **330.92 ± 155.08 ms** | **3 samples/s** |

---

## 6. Data Integrity and Leakage Audit

- **Train Experiments**: `70` distinct experiment IDs
- **Validation Experiments**: `15` distinct experiment IDs
- **Test Experiments**: `15` distinct experiment IDs
- **Disjointness Audit**: `PASSED (0 overlap)`
- **Model Checksum (SHA-256)**: `0c078d1df9151932a41d29c6cb245df3055656ae0941857af842fabca2f2b6f8`

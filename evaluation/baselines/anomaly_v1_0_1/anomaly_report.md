# TRUSTLOOP Unsupervised Anomaly Detection Benchmark (v1_0_1)

- **Report Generated**: `2026-10-29T17:17:35.348377+00:00`
- **Algorithm Under Test**: `Isolation Forest` (Unsupervised)
- **Comparative Baselines**: `Statistical Robust Z-Score` and `Supervised Random Forest`
- **Total Test Samples**: `1200` (450 standard held-out + 750 novel challenges)
- **Evaluation Duration**: `258.12s`

> [!NOTE]
> Unsupervised anomaly detection evaluated on synthetic multi-sensor scenarios including simulated novel dynamics. Results demonstrate algorithmic separation against controlled synthetic baselines and do NOT represent validated real-world novelty detection or empirical field performance.

---

## 1. Comparative Performance: Isolation Forest vs. Statistical Baseline vs. Supervised RF

| Evaluation Metric | Isolation Forest (Unsupervised) | Statistical Baseline (Z-Score) | Supervised RF (5-Class) | Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Detection Rate (Recall)** | **66.0%** | 93.8% | 67.5% | Percentage of true anomalies caught |
| **Precision** | **96.3%** | 81.0% | 78.7% | Correctness when flagging suspicious |
| **F1-Score** | **78.3%** | 86.9% | 72.7% | Harmonic balance of recall & precision |
| **False Alarm Rate (FPR)** | **5.8%** | 50.7% | 42.1% | Normal operations mistakenly flagged |
| **Latency p50 (Median)** | **11.90 ms** | 0.09 ms | 136.79 ms | Median per-sample inference time |
| **Latency p95** | **50.56 ms** | 0.19 ms | 359.67 ms | Upper-tail inference latency |
| **Throughput** | **52 samples/s** | 9032 samples/s | 6 samples/s | Processing capacity |

---

## 2. Generalization on Novel & Unseen Challenges

Performance on the 25 novel challenge trials (unseen multi-sensor drift, micro-spikes, high ambient, erratic noise, burst drops):

| Detector | Challenge Detection Rate | Challenge False Alarm Rate | Challenge F1-Score |
| :--- | :---: | :---: | :---: |
| **Isolation Forest (Unsupervised)** | **62.0%** | **0.0%** | **76.5%** |
| **Supervised Random Forest** | 59.7% | 100.0% | 64.6% |

---

## 3. Scenario-by-Scenario Detection & False Alarm Dissection

| Scenario Name | Samples | Scenario Nature | IF Flagged Total | IF Active Recall | IF Pre-Fault FPR | Supervised RF Flagged |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **ERRATIC_SENSOR_NOISE** | 150 | `Simulated Novel Anomaly` | **76.0%** (114/150) | 76.0% | N/A | 86.0% (129/150) |
| **HIGH_AMBIENT_VALID_OPERATION** | 150 | `Benign High Temp (Valid)` | **0.0%** (0/150) | N/A | 0.0% | 100.0% (150/150) |
| **MULTI_SENSOR_DRIFT** | 150 | `Simulated Novel Anomaly` | **94.7%** (142/150) | 94.7% | N/A | 94.0% (141/150) |
| **NORMAL** | 90 | `Nominal Baseline (Valid)` | **15.6%** (14/90) | N/A | 15.6% | 1.1% (1/90) |
| **PACKET_BURST_LOSS** | 150 | `Simulated Novel Anomaly` | **20.7%** (31/150) | 20.7% | N/A | 2.7% (4/150) |
| **REAL_EVENT_STEP** | 90 | `Simulated Real Event` | **77.8%** (70/90) | 100.0% | 13.0% | 74.4% (67/90) |
| **SENSOR_FAULT_DRIFT** | 90 | `Simulated Sensor Fault` | **72.2%** (65/90) | 97.0% | 0.0% | 71.1% (64/90) |
| **SENSOR_FAULT_FLATLINE** | 90 | `Simulated Sensor Fault` | **8.9%** (8/90) | 10.7% | 5.9% | 32.2% (29/90) |
| **SENSOR_FAULT_SPIKE** | 90 | `Simulated Sensor Fault` | **48.9%** (44/90) | 89.4% | 4.7% | 54.4% (49/90) |
| **SUBTLE_INTERMITTENT_SPIKES** | 150 | `Simulated Novel Anomaly` | **56.7%** (85/150) | 56.7% | N/A | 56.0% (84/150) |

---

## 4. Latency Distinction: Model-Only Inference vs. End-to-End Pipeline

| Execution Boundary | Median (p50) | 95th Percentile (p95) | 99th Percentile (p99) | Description |
| :--- | :---: | :---: | :---: | :--- |
| **Model-Only Inference** | **11.90 ms** | **50.56 ms** | **66.30 ms** | Isolated `AnomalyDetector.predict()` execution |
| **End-to-End Pipeline** | **322.12 ms** | **572.92 ms** | **634.00 ms** | Full `HybridArbiter.evaluate()` (Rules + Feature Extractor + RF + Anomaly) |

---

## 5. False Alarm & Confusion Denominator Reconciliation

- **Standard NORMAL Scenario FPR**: 14 flagged out of 90 nominal test samples = **15.6%**.
- **Standard Pre-Fault Nominal Steps FPR**: 7 flagged out of 123 pre-fault steps across fault scenarios = **5.7%**.
- **Standard Combined Benign FPR**: (14 + 7) / (90 + 123) = 21 / 213 = **9.9%**.
- **Novel Challenge Benign (HIGH_AMBIENT_VALID_OPERATION) FPR**: 0 flagged out of 150 samples = **0.0%**.
- **Global Combined Benign FPR**: 21 false alarms across all 363 benign test samples (213 standard + 150 novel) = **5.8%**.

> The reported 0.0% novel false alarm rate reflects the detector's physics-informed invariance to concordant thermal shifts, while standard NORMAL false alarms (15.6%) reflect edge-of-envelope boundary behavior near the calibrated 5% contamination threshold.
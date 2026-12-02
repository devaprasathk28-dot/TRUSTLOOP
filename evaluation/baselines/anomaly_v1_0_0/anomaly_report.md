# TRUSTLOOP Unsupervised Anomaly Detection Benchmark (v1_0_0)

- **Report Generated**: `2026-10-26T17:30:22.407455+00:00`
- **Algorithm Under Test**: `Isolation Forest` (Unsupervised)
- **Comparative Baselines**: `Statistical Robust Z-Score` and `Supervised Random Forest`
- **Total Test Samples**: `1200` (450 standard held-out + 750 novel challenges)
- **Evaluation Duration**: `78.84s`

> [!NOTE]
> Unsupervised anomaly detection evaluated on synthetic multi-sensor scenarios including simulated novel dynamics. Results demonstrate algorithmic separation against controlled synthetic baselines and do NOT represent validated real-world novelty detection or empirical field performance.

---

## 1. Comparative Performance: Isolation Forest vs. Statistical Baseline vs. Supervised RF

| Evaluation Metric | Isolation Forest (Unsupervised) | Statistical Baseline (Z-Score) | Supervised RF (5-Class) | Significance |
| :--- | :---: | :---: | :---: | :--- |
| **Detection Rate (Recall)** | **58.7%** | 93.8% | 67.5% | Percentage of true anomalies caught |
| **Precision** | **95.9%** | 81.0% | 78.7% | Correctness when flagging suspicious |
| **F1-Score** | **72.8%** | 86.9% | 72.7% | Harmonic balance of recall & precision |
| **False Alarm Rate (FPR)** | **5.8%** | 50.7% | 42.1% | Normal operations mistakenly flagged |
| **Latency p50 (Median)** | **6.40 ms** | 0.04 ms | 55.77 ms | Median per-sample inference time |
| **Latency p95** | **9.39 ms** | 0.06 ms | 75.52 ms | Upper-tail inference latency |
| **Throughput** | **146 samples/s** | 20616 samples/s | 17 samples/s | Processing capacity |

---

## 2. Generalization on Novel & Unseen Challenges

Performance on the 25 novel challenge trials (unseen multi-sensor drift, micro-spikes, high ambient, erratic noise, burst drops):

| Detector | Challenge Detection Rate | Challenge False Alarm Rate | Challenge F1-Score |
| :--- | :---: | :---: | :---: |
| **Isolation Forest (Unsupervised)** | **51.8%** | **0.0%** | **68.3%** |
| **Supervised Random Forest** | 59.7% | 100.0% | 64.6% |

---

## 3. Scenario-by-Scenario Detection Breakdown

| Scenario Name | Samples | Ground Truth State | Isolation Forest Flagged | Supervised RF Flagged |
| :--- | :---: | :---: | :---: | :---: |
| **ERRATIC_SENSOR_NOISE** | 150 | `ANOMALY` | **74.0%** (111/150) | 86.0% (129/150) |
| **HIGH_AMBIENT_VALID_OPERATION** | 150 | `NORMAL (Valid)` | **0.0%** (0/150) | 100.0% (150/150) |
| **MULTI_SENSOR_DRIFT** | 150 | `ANOMALY` | **94.7%** (142/150) | 94.0% (141/150) |
| **NORMAL** | 90 | `NORMAL (Valid)` | **15.6%** (14/90) | 1.1% (1/90) |
| **PACKET_BURST_LOSS** | 150 | `ANOMALY` | **0.0%** (0/150) | 2.7% (4/150) |
| **REAL_EVENT_STEP** | 90 | `NORMAL (Valid)` | **77.8%** (70/90) | 74.4% (67/90) |
| **SENSOR_FAULT_DRIFT** | 90 | `NORMAL (Valid)` | **72.2%** (65/90) | 71.1% (64/90) |
| **SENSOR_FAULT_FLATLINE** | 90 | `NORMAL (Valid)` | **8.9%** (8/90) | 32.2% (29/90) |
| **SENSOR_FAULT_SPIKE** | 90 | `NORMAL (Valid)` | **48.9%** (44/90) | 54.4% (49/90) |
| **SUBTLE_INTERMITTENT_SPIKES** | 150 | `ANOMALY` | **38.7%** (58/150) | 56.0% (84/150) |
# TRUSTLOOP Step 2.1 Metric Correction Note

- **Date**: `2026-10-30`
- **Subject**: Clarification and Correction of F1-Score Metric Semantics in Step 2.1 Benchmark Report (`anomaly_v1_0_1`)
- **Status**: Formally Adopted

---

## 1. Executive Summary & Problem Statement

In the Step 2.1 Unsupervised Anomaly Detection report (`evaluation/baselines/anomaly_v1_0_1/anomaly_report.md` and `anomaly_report.json`), the metric column labeled **"F1-Score"** reported **78.3%** for the Isolation Forest detector.

Audit of the calculation routine in `app/evaluate_anomaly.py` confirms that this number was calculated using the standard single-class formulation:
$$\text{F1} = \frac{2 \times \text{TP}}{2 \times \text{TP} + \text{FP} + \text{FN}}$$

Where:
- $\text{TP}$ = Anomalies correctly flagged (552)
- $\text{FP}$ = Normal operations mistakenly flagged (21)
- $\text{FN}$ = Anomalies missed (285)
- $\text{TN}$ = Normal operations correctly unflagged (342)

This yields $\frac{1104}{1410} = 78.298\% \approx 78.3\%$.

While mathematically valid as the **Positive-Class F1 Score** (measuring performance specifically on anomalous events), labeling it simply as "F1-Score" creates ambiguity regarding whether it represents positive-class F1 or **Macro F1** across both classes (Normal and Anomaly).

This note formally documents the breakdown of both classes, calculates Macro F1 across all three systems evaluated in Step 2.1, and establishes regression tests to enforce this distinction in all future benchmarks.

---

## 2. Mathematical Reconciliation from Raw Confusion Counts

Total test set: **1200 samples** (837 anomalous, 363 benign normal).

### A. Isolation Forest (Unsupervised)
- **Raw Counts**: $\text{TP} = 552$, $\text{FP} = 21$, $\text{FN} = 285$, $\text{TN} = 342$
- **Positive Class (Anomaly)**:
  - Precision: $552 / (552 + 21) = 96.34\%$
  - Recall: $552 / (552 + 285) = 65.95\%$
  - $\text{F1}_{\text{pos}} = 2 \times 0.9634 \times 0.6595 / (0.9634 + 0.6595) = \mathbf{78.30\%}$
- **Negative Class (Normal / Benign)**:
  - Precision: $342 / (342 + 285) = 54.55\%$
  - Recall: $342 / (342 + 21) = 94.21\%$
  - $\text{F1}_{\text{neg}} = 2 \times 342 / (2 \times 342 + 285 + 21) = 684 / 990 = \mathbf{69.09\%}$
- **Macro F1 (Unweighted Average)**:
  $$\text{Macro F1} = \frac{\text{F1}_{\text{pos}} + \text{F1}_{\text{neg}}}{2} = \frac{78.30\% + 69.09\%}{2} = \mathbf{73.69\%} \approx \mathbf{73.7\%}$$

---

### B. Statistical Baseline (Multivariate Robust Z-Score)
- **Raw Counts**: $\text{TP} = 785$, $\text{FP} = 184$, $\text{FN} = 52$, $\text{TN} = 179$
- **Positive Class (Anomaly)**:
  - Precision: $785 / (785 + 184) = 81.01\%$
  - Recall: $785 / (785 + 52) = 93.79\%$
  - $\text{F1}_{\text{pos}} = \mathbf{86.93\%}$
- **Negative Class (Normal / Benign)**:
  - Precision: $179 / (179 + 52) = 77.49\%$
  - Recall: $179 / (179 + 184) = 49.31\%$
  - $\text{F1}_{\text{neg}} = 2 \times 179 / (2 \times 179 + 184 + 52) = 358 / 594 = \mathbf{60.27\%}$
- **Macro F1 (Unweighted Average)**:
  $$\text{Macro F1} = \frac{86.93\% + 60.27\%}{2} = \mathbf{73.60\%} \approx \mathbf{73.6\%}$$

---

### C. Supervised Random Forest (5-Class mapped to binary anomaly)
- **Raw Counts**: $\text{TP} = 565$, $\text{FP} = 153$, $\text{FN} = 272$, $\text{TN} = 210$
- **Positive Class (Anomaly)**:
  - Precision: $565 / (565 + 153) = 78.69\%$
  - Recall: $565 / (565 + 272) = 67.50\%$
  - $\text{F1}_{\text{pos}} = \mathbf{72.67\%}$
- **Negative Class (Normal / Benign)**:
  - Precision: $210 / (210 + 272) = 43.57\%$
  - Recall: $210 / (210 + 153) = 57.85\%$
  - $\text{F1}_{\text{neg}} = 2 \times 210 / (2 \times 210 + 153 + 272) = 420 / 845 = \mathbf{49.70\%}$
- **Macro F1 (Unweighted Average)**:
  $$\text{Macro F1} = \frac{72.67\% + 49.70\%}{2} = \mathbf{61.19\%} \approx \mathbf{61.2\%}$$

---

## 3. Comparative Summary Table (Corrected Metric Labels)

| Model | Positive-Class Recall | Positive-Class Precision | Positive-Class F1 ($2TP/(2TP+FP+FN)$) | Negative-Class F1 | Macro F1 (Both Classes) | False-Positive Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (Unsupervised)** | **66.0%** | **96.3%** | **78.3%** | **69.1%** | **73.7%** | **5.8%** |
| **Statistical Baseline (Z-Score)** | 93.8% | 81.0% | 86.9% | 60.3% | 73.6% | 50.7% |
| **Supervised Random Forest** | 67.5% | 78.7% | 72.7% | 49.7% | 61.2% | 42.1% |

Notice that Isolation Forest still achieves the highest Macro F1 (**73.7%** vs 73.6% for Z-Score and 61.2% for Supervised RF), while having an order-of-magnitude lower false alarm rate (**5.8%** vs 50.7% and 42.1%).

---

## 4. Preservation & Implementation Action Plan

1. **Preservation**: The historical baseline reports (`evaluation/baselines/anomaly_v1_0_1/anomaly_report.md` and `.json`) and the frozen manifest (`evaluation/manifest.json`) are preserved untouched without retroactive modification.
2. **Harness Code Update**: `app/evaluate_anomaly.py` is updated to systematically calculate and output:
   - `positive_class_f1`
   - `negative_class_f1`
   - `macro_f1`
   - while preserving `f1_score` as an alias for `positive_class_f1` for backward compatibility.
3. **Regression Tests**: Added in `tests/test_anomaly.py` verifying mathematical reconciliation of `positive_class_f1` and `macro_f1` from confusion counts.


# TRUSTLOOP Reliability Engine — Formal Evaluation Report

> **Notice: Synthetic Simulator Evaluation**
> This report reflects controlled software-in-the-loop simulation testing of dual DS18B20 temperature sensors.
> Results benchmark deterministic rule behavior, threshold crossings, and latency bounds under synthetic fault injection,
> and do not claim uncalibrated real-world empirical field reliability.

## 1. Executive Suite Summary & Configuration

- **Evaluation Version**: `1.2.1` (Metric Semantics Audit)
- **Timestamp (UTC)**: `2026-10-24T08:45:01.739505+00:00`
- **Total Scenarios Evaluated**: `5`
- **Total Independent Trials**: `25` (5 trials/scenario)
- **Total Telemetry Samples**: `500` (20 samples/trial)
- **Sampling Period**: `2.0s` per telemetry step
- **Random PRNG Seed**: `42` (deterministic per-trial derivation: `seed + trial * 1000`)
- **Database Isolation**: `Isolated Temporary SQLite` (zero modifications to `data/trustloop.db`)

### Suite-Level Overall Decision Breakdown
- **NORMAL Samples**: `224` (44.8%)
- **UNCERTAIN Samples**: `196` (39.2%)
- **SENSOR FAULT Samples**: `80` (16.0%)

## 2. Summary of Scenario Performance

| Scenario | Samples (Trials) | NORMAL | UNCERTAIN | SENSOR FAULT | Non-NORMAL Alert Rate | Confirmed Fault Detection Rate | False Positive Rate | Time to First Alert | Time to SENSOR FAULT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | 100 (5) | 100 | 0 | 0 | — | N/A | 0.0% (100) | N/A | N/A |
| **Drift** | 100 (5) | 29 | 71 | 0 | **100.0%** (71) | **0.0%** (71) | 0.0% (29) | 5.8 steps (11.6s) * | N/A *(Never declared)* |
| **Flatline** | 100 (5) | 45 | 0 | 55 | **100.0%** (55) | **100.0%** (5) | — | 9.0 steps (18.0s) | 9.0 steps (18.0s) |
| **Missing** | 100 (5) | 50 | 25 | 25 | — | **100.0%** (15) | — | Immediate (0.0s) | Immediate (0.0s) |
| **Disagreement** | 100 (5) | 0 | 100 | 0 | **100.0%** (100) | N/A | — | 0.0 steps (0.0s) | N/A *(Policy)* |

*\* Note on Drift Time to First Alert: Measured from injected drift onset (Step 1). Latency from threshold crossing (|S1 - S2| > 2.0°C) is 0.0 steps (0.0s).* 

---

## 3. Trial-Level Variation & Latency Statistics

Cross-trial dispersion and latency distribution across independent stochastic trials.
*(Note: Standard deviation calculation strictly uses sample standard deviation with Bessel's correction $N - 1$: $s = \sqrt{\frac{1}{N-1}\sum (x_i - \bar{x})^2}$)*

| Scenario | Evaluated Metric | Trials ($N$) | Mean | Median | Sample Std Dev ($s$) | Min | Max | Unit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Normal** | False Alarms | 5 | 0.0 | 0.0 | 0.00 | 0.0 | 0.0 | count |
| **Drift** | Latency from Injection Onset | 5 | 11.6s | 12.0s | 0.89s | 10.0s | 12.0s | seconds |
| **Drift** | Latency from Threshold Breach | 5 | 0.0s | 0.0s | 0.00s | 0.0s | 0.0s | seconds |
| **Flatline** | Latency to SENSOR FAULT | 5 | 18.0s | 18.0s | 0.00s | 18.0s | 18.0s | seconds |
| **Missing** | Disconnect Latency | 5 | 0.0s | 0.0s | 0.00s | 0.0s | 0.0s | seconds |
| **Disagreement** | Alert Latency | 5 | 0.0s | 0.0s | 0.00s | 0.0s | 0.0s | seconds |

### Detailed Trial-by-Trial Outcomes

#### Scenario: `normal` (5 independent trials)
| Trial # | Samples | NORMAL | UNCERTAIN | SENSOR FAULT | First Alert Step (Time) | First Fault Step (Time) | Missed Alert? | Missed Fault? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trial 1 | 20 | 20 | 0 | 0 | — | — | No | No |
| Trial 2 | 20 | 20 | 0 | 0 | — | — | No | No |
| Trial 3 | 20 | 20 | 0 | 0 | — | — | No | No |
| Trial 4 | 20 | 20 | 0 | 0 | — | — | No | No |
| Trial 5 | 20 | 20 | 0 | 0 | — | — | No | No |

#### Scenario: `drift` (5 independent trials)
| Trial # | Samples | NORMAL | UNCERTAIN | SENSOR FAULT | First Alert Step (Time) | First Fault Step (Time) | Missed Alert? | Missed Fault? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trial 1 | 20 | 6 | 14 | 0 | Step 7 (12.0s) | — | No | No |
| Trial 2 | 20 | 6 | 14 | 0 | Step 7 (12.0s) | — | No | No |
| Trial 3 | 20 | 6 | 14 | 0 | Step 7 (12.0s) | — | No | No |
| Trial 4 | 20 | 5 | 15 | 0 | Step 6 (10.0s) | — | No | No |
| Trial 5 | 20 | 6 | 14 | 0 | Step 7 (12.0s) | — | No | No |

#### Scenario: `flatline` (5 independent trials)
| Trial # | Samples | NORMAL | UNCERTAIN | SENSOR FAULT | First Alert Step (Time) | First Fault Step (Time) | Missed Alert? | Missed Fault? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trial 1 | 20 | 9 | 0 | 11 | Step 10 (18.0s) | Step 10 (18.0s) | No | No |
| Trial 2 | 20 | 9 | 0 | 11 | Step 10 (18.0s) | Step 10 (18.0s) | No | No |
| Trial 3 | 20 | 9 | 0 | 11 | Step 10 (18.0s) | Step 10 (18.0s) | No | No |
| Trial 4 | 20 | 9 | 0 | 11 | Step 10 (18.0s) | Step 10 (18.0s) | No | No |
| Trial 5 | 20 | 9 | 0 | 11 | Step 10 (18.0s) | Step 10 (18.0s) | No | No |

#### Scenario: `missing` (5 independent trials)
| Trial # | Samples | NORMAL | UNCERTAIN | SENSOR FAULT | First Alert Step (Time) | First Fault Step (Time) | Missed Alert? | Missed Fault? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trial 1 | 20 | 10 | 5 | 5 | Step 3 | Step 5 | No | No |
| Trial 2 | 20 | 10 | 5 | 5 | Step 3 | Step 5 | No | No |
| Trial 3 | 20 | 10 | 5 | 5 | Step 3 | Step 5 | No | No |
| Trial 4 | 20 | 10 | 5 | 5 | Step 3 | Step 5 | No | No |
| Trial 5 | 20 | 10 | 5 | 5 | Step 3 | Step 5 | No | No |

#### Scenario: `disagreement` (5 independent trials)
| Trial # | Samples | NORMAL | UNCERTAIN | SENSOR FAULT | First Alert Step (Time) | First Fault Step (Time) | Missed Alert? | Missed Fault? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Trial 1 | 20 | 0 | 20 | 0 | Step 1 | — | No | No |
| Trial 2 | 20 | 0 | 20 | 0 | Step 1 | — | No | No |
| Trial 3 | 20 | 0 | 20 | 0 | Step 1 | — | No | No |
| Trial 4 | 20 | 0 | 20 | 0 | Step 1 | — | No | No |
| Trial 5 | 20 | 0 | 20 | 0 | Step 1 | — | No | No |

---

## 4. Scenario-by-Scenario Detailed Diagnostic Analysis

### A. Normal Baseline (`normal`)
- **Ground Truth**: Pure nominal dual-sensor agreement within expected ambient tolerance ($\pm 0.15^\circ\text{C}$), sequential packet numbers, steady monotonic uptime.
- **Non-NORMAL Alert Rate**: **0.00%** (0/100 samples; operational definition counts any decision other than NORMAL as an alert false alarm).
- **Confirmed Fault False-Positive Rate**: **0.00%** (0/100 samples; counts confirmed SENSOR FAULT decisions).
- **Confirmed Fault Detection Rate**: `N/A` (No faults are injected during normal baseline operation).
- **Latency**: `N/A` (No fault onset exists).

### B. Gradual Sensor Drift (`drift`)
- **Ground Truth Definition**: Sensor 1 deviates by $+0.40°C/step starting at Step 1, while Sensor 2 tracks reference ambient temperature. Physical divergence exceeds threshold (|S1 - S2| > 2.0°C) at Step 6.
- **Pre-Fault False Alarm Rate**: **0.0%** (0/29 samples during Steps 1–5).
- **Non-NORMAL Alert Rate**: **100.0%** (71/71 active-divergence samples flagged).
- **Confirmed SENSOR FAULT Detection Rate**: **0.0%** (0/71 confirmed fault decisions).
- **Drift Latency Breakdown**:
  - **From Injection Onset (Step 1) to First Alert**: **5.8 steps (11.6s)** (Sample standard deviation s = 0.89s, N = 5 trials).
  - **From Threshold Crossing (|S1 - S2| > 2.0°C, Step 6) to First Alert**: **0.0 steps (0.0s)** (s = 0.00s).
  - **From Injection Onset to Confirmed SENSOR FAULT**: `N/A` *(A confirmed SENSOR FAULT is never declared; dual-sensor divergence triggers UNCERTAIN by design).* 
- **Attribution Rationale**: The engine flags `UNCERTAIN` (reliability score 60.0) upon cross-sensor divergence because dual-sensor discrepancy alone cannot identify which thermistor is drifting without independent reference ground truth.

### C. Asymmetric Frozen Sensor (`flatline`)
- **Ground Truth Definition**: Sensor 1 is electrically frozen at 25.0°C from Step 1 (t = 0.0s) while Sensor 2 exhibits ambient environmental variance.
- **Physical Rule Requirement**: Declaring a frozen thermistor requires accumulating N >= 10 samples over T >= 15.0s with standard deviation < 0.02°C to mathematically separate legitimate thermal equilibrium from a frozen ADC latchup.
- **Confirmed Fault Detection Rate**: **100.0%** (5/5 trials detected).
- **Non-NORMAL Alert Rate**: **100.0%** across all post-onset fault samples.
- **Mean Latency to SENSOR FAULT**: **9.0 steps (18.0s)** from trial onset (derived from simulated timestamps at 2.0s intervals; sample standard deviation s = 0.00s).
- **Missed Detections**: `0` across all trials.

### D. Missing Telemetry & Disconnection (`missing`)
- **Distinct Subgroup Analysis**:

  1. **Transport Packet Continuity Gaps** (`seq` jumps by +3 every 3rd step):
     - **Metric**: Packet-Gap Handling Rate: **83.3%**
     - **Numerator / Denominator**: `25 / 30`
     - **Actual Decision Distribution**: `{"UNCERTAIN": 25, "SENSOR FAULT": 5}`
     - **Missed Cases**: `5` cases where packet gap did not trigger UNCERTAIN.
     - **Diagnostic Interaction Note**: The 5 non-UNCERTAIN cases were classified as `SENSOR FAULT` because Step 6 immediately followed Step 5's -127°C disconnect; the rapid recovery to room temp triggered the higher-priority rate-of-change check.

  2. **Sensor Hardware Disconnects** (Sensor 1 reports `-127.0°C` and `valid=False` every 5th step):
     - **Metric**: Hardware Disconnect Detection Rate: **100.0%**
     - **Numerator / Denominator**: `15 / 15`
     - **Actual Decision Distribution**: `{"SENSOR FAULT": 15}`
     - **Missed Cases**: `0` (100% of electrical disconnects identified immediately).

### E. Dual Sensor Disagreement (`disagreement`)
- **Ground Truth Definition**: Sensors immediately diverge by 5.5°C from Step 1. Both sensors report electrical validity flags.
- **Uncertainty Policy Adherence**: **100.0%** (`100` of `100` samples).
- **Confirmed Fault Detection Rate**: `N/A - Attribution Ambiguity`.
- **Diagnostic Rationale**: Dual sensor disagreement without third-sensor voting or ground-truth instrumentation cannot attribute failure to either specific sensor. Arbitrarily penalizing one sensor would be unprovable; the engine rigorously enforces explainable uncertainty.

---

## 5. Formal Mathematical Metric Specifications

Every reported metric defines its numerator, denominator, stored decimal value, displayed percentage, formula, unit, and eligibility condition:

| Metric Name | Numerator | Denominator | Stored Decimal Value | Displayed Percentage | Formula | Unit | Eligibility Condition | Status |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- | :---: |
| **Normal Baseline Non-NORMAL Alert Rate (normal)** | `0` | `100` | `0.0000` | 0.00% | `count(decision != NORMAL) / total_normal_samples` | `ratio` | Nominal baseline samples; operational definition counts any decision other than NORMAL as an alert false alarm | `MEASURED` |
| **Confirmed Fault False-Positive Rate (normal)** | `0` | `100` | `0.0000` | 0.00% | `count(decision == confirmed SENSOR FAULT) / total_normal_samples` | `ratio` | Nominal baseline samples; operational definition counts only confirmed SENSOR FAULT as a false positive | `MEASURED` |
| **False-Positive Rate (Operational: Any Non-NORMAL Alert) (normal)** | `0` | `100` | `0.0000` | 0.00% | `count(decision != NORMAL) / total_normal_samples` | `ratio` | Nominal baseline samples; operational definition treats any non-NORMAL decision (UNCERTAIN or SENSOR FAULT) as a false alarm | `MEASURED` |
| **Confirmed Fault Detection Rate (normal)** | `—` | `—` | — | N/A (No faults injected during normal baseline) | `count(decision == SENSOR FAULT) / injected_fault_samples` | `ratio` | Samples with active injected fault | `N/A` |
| **Non-NORMAL Alert Rate (drift)** | `71` | `71` | `1.0000` | 100.0% | `count(decision != NORMAL during |S1 - S2| > 2.0 C) / active_drift_samples` | `ratio` | Active divergence samples where physical divergence exceeds concordance threshold (|S1 - S2| > 2.0 C) | `MEASURED` |
| **Confirmed Fault Detection Rate (drift)** | `0` | `71` | `0.0000` | 0.0% | `count(decision == SENSOR FAULT during |S1 - S2| > 2.0 C) / active_drift_samples` | `ratio` | Active divergence samples where physical divergence exceeds concordance threshold (|S1 - S2| > 2.0 C) | `MEASURED` |
| **Pre-Fault False Alarm Rate (drift)** | `0` | `29` | `0.0000` | 0.0% | `count(decision != NORMAL during |S1 - S2| <= 2.0 C) / prefault_drift_samples` | `ratio` | Pre-fault nominal samples prior to physical divergence exceeding 2.0 C | `MEASURED` |
| **Trial-Level Fault Detection Rate (flatline)** | `5` | `5` | `1.0000` | 100.0% | `count(trials declaring SENSOR FAULT) / total_flatline_trials` | `ratio` | Trials with asymmetric sensor lockup from Step 1 | `MEASURED` |
| **Overall Sample Fault Rate (flatline)** | `55` | `100` | `0.5500` | 55.0% | `count(decision == SENSOR FAULT) / total_flatline_samples` | `ratio` | Total flatline samples across all trials | `MEASURED` |
| **Packet-Gap Uncertainty Rate (missing)** | `25` | `30` | `0.8333` | 83.3% | `count(decision == UNCERTAIN on sequence gaps) / total_gap_samples` | `ratio` | Samples with sequence number continuity gaps (seq jump +3) | `MEASURED` |
| **Hardware Disconnect Detection Rate (missing)** | `15` | `15` | `1.0000` | 100.0% | `count(decision == SENSOR FAULT on -127 C flag) / total_disconnect_samples` | `ratio` | Samples reporting -127.0 C hardware error reading with valid=False | `MEASURED` |
| **Uncertainty Policy Adherence Rate (disagreement)** | `100` | `100` | `1.0000` | 100.0% | `count(decision == UNCERTAIN) / total_disagreement_samples` | `ratio` | Samples with dual-sensor divergence without individual electrical breakdown flags | `MEASURED` |
| **Confirmed Fault Detection Rate (disagreement)** | `—` | `—` | — | N/A (Attribution Ambiguity: Dual sensors diverge without hardware fault flags; assigning blame without reference is mathematically invalid) | `count(decision == SENSOR FAULT) / total_disagreement_samples` | `ratio` | Samples with attributed fault ground truth | `N/A` |

---

## 6. Statistical Limitations & Methodological Constraints

1. **Temporal Autocorrelation within Trials**: Samples within each trial are sequentially ordered time-series observations passing through an internal state machine (10-sample rolling windows, sequence continuity tracking, monotonic drift accumulation). They are **not independent and identically distributed (i.i.d.) statistical trials**. Consequently, reporting 71/71 alerts means 100% of active 2-second intervals were alerted within those continuous runs, rather than 71 independent fault occurrences.
2. **Pseudo-Random Seed Determinism vs. Statistical Independence**: Distinct PRNG seeds (`seed + trial * 1000`) ensure software reproducibility across execution environments. However, deterministic pseudo-random generators do not guarantee statistical independence in a formal experimental design sense. All findings, latencies, and variance estimates apply strictly to the five evaluated synthetic trial configurations.
3. **Trial-Level Independence**: Independent trials execute with distinct PRNG seeds (`seed + trial * 1000`). Flatline detection rate (5/5 trials) represents true independent validation across distinct stochastic initializations.
4. **Deterministic Synthetic Simulation**: The evaluation runs against synthetic simulated DS18B20 waveforms. Fault injections are mathematical (exact -127.0°C disconnect value, step-wise +0.40°C drift, rigid zero-variance flatline). These runs benchmark algorithm logic, thresholds, and latency bounds under controlled software conditions. They **do not prove real-world accuracy or uncalibrated field reliability**.
5. **Attribution Ambiguity**: In two-sensor setups without a third voting sensor or reference instrument, genuine sensor faults that manifest only as divergence cannot be confirmed as a fault on sensor 1 versus sensor 2. Classifying them as `UNCERTAIN` is an intentional architectural safety principle, not a detection failure.

---

## 7. How to Reproduce

Execute the evaluation harness directly via CLI:
```powershell
.venv\Scripts\python.exe app/evaluate.py --trials 5 --steps 20 --seed 42 --output-dir evaluation
```
Run the automated test suite:
```powershell
.venv\Scripts\python.exe -m pytest tests/test_evaluate.py tests/test_aggregate.py -v
```
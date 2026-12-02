# TRUSTLOOP

**Trustworthy IoT Telemetry & Hybrid AI/ML Sensor Reliability Platform**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-6.0-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![MQTT](https://img.shields.io/badge/Protocol-MQTT%20v3.1.1-660066?logo=eclipse-mosquitto&logoColor=white)](https://mosquitto.org/)
[![SQLite](https://img.shields.io/badge/Storage-SQLite%20WAL-003B57?logo=sqlite&logoColor=white)](https://www.sqlite.org/)

TRUSTLOOP is an industrial-grade IoT telemetry validation, fault-attribution, and hybrid AI/ML reliability platform for multi-sensor thermal monitoring nodes (ESP32 + 2–3 DS18B20 sensors). Rather than blindly accepting raw sensor streams or conflating hardware faults with transport drops and genuine environmental changes, TRUSTLOOP evaluates every incoming packet through deterministic physical invariants, temporal control charts, decoupled transport-health tracking, supervised calibrated classification, and unsupervised novelty detection.

---

## Table of Contents

1. [Decision Taxonomy](#decision-taxonomy)
2. [System Architecture](#system-architecture)
3. [Hybrid Arbitration & Safety Invariants](#hybrid-arbitration--safety-invariants)
4. [Edge Hardware & MQTT Telemetry Contract](#edge-hardware--mqtt-telemetry-contract)
5. [43-Feature Engineering & AI/ML Stack](#43-feature-engineering--aiml-stack)
6. [Database Schema & Read-Only Isolation](#database-schema--read-only-isolation)
7. [Verified Benchmarks & Scientific Evaluation](#verified-benchmarks--scientific-evaluation)
8. [Control Center Frontend](#control-center-frontend)
9. [REST API Reference](#rest-api-reference)
10. [Configuration & Environment Variables](#configuration--environment-variables)
11. [Installation & Running](#installation--running)
12. [Testing & Evidence Verification](#testing--evidence-verification)
13. [Repository Structure](#repository-structure)
14. [Security, Governance & Operational Limitations](#security-governance--operational-limitations)
15. [Troubleshooting](#troubleshooting)
16. [Contributing & Maintainer](#contributing--maintainer)

---

## Decision Taxonomy

Every telemetry frame ingested by TRUSTLOOP is assigned one of five explainable operational classifications along with diagnostic checks, an engineering reliability score (`0.0–100.0`), and calibrated ML metadata:

| Decision | Trigger Semantics & Operational Meaning |
| :--- | :--- |
| **`NORMAL`** | Packet satisfies schema checks, DS18B20 physical bounds (`[-55°C, 125°C]`), inter-sensor agreement (`≤ 2.0°C`), temporal stability, nominal ML profile, and healthy transport continuity. |
| **`REAL EVENT`** | Genuine physical thermal shift corroborated concordantly across multiple independent healthy sensors (never declared from a single-sensor excursion). |
| **`SENSOR FAULT`** | Confirmed hardware or sensing failure: `-127.0°C` disconnect, `85.0°C` power-on reset, out-of-range value, invalid sensor flag, unilateral ADC register lockup (flatline), persistent unilateral drift, or uncorroborated single-sensor spike. |
| **`NETWORK FAULT`** | Transport-layer degradation—sequence packet loss, burst drops (`seq_gap ≥ 2`), duplicate/out-of-order delivery, or stale telemetry (`> 5.0s`)—while underlying thermal sensors remain nominal or ambiguous. |
| **`UNCERTAIN`** | Conservative abstention when evidence is ambiguous, uncorroborated, rule and ML engines strongly diverge, or unsupervised Isolation Forest flags strong novel out-of-distribution behavior (`anomaly_score ≥ 0.70`). |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Edge["Edge Layer (ESP32 + DS18B20)"]
        S["2–3x DS18B20 Sensors<br/>OneWire GPIO 4"] --> MCU["ESP32 Firmware<br/>esp32_trustloop.ino"]
        MCU --> OLED["SSD1306 128x64 OLED<br/>I2C SDA=21 SCL=22 (0x3C)"]
        MCU -->|"MQTT QoS 0 every 2s<br/>trustloop/node-01/raw"| BROKER["Mosquitto Broker<br/>127.0.0.1:1883"]
    end

    subgraph Ingestion["Gateway & Hybrid Intelligence (Python)"]
        BROKER --> GW["MQTT Gateway<br/>app/gateway.py"]
        SIM["Hardware-Free Simulator<br/>app/simulate.py"] --> GW
        GW --> VAL["Schema & Bounds Validator"]
        VAL --> RULE["Deterministic Rule Engine<br/>app/reliability.py"]
        VAL --> FEAT["43-Feature Extractor<br/>app/features.py"]
        FEAT --> RF["Calibrated RF v1.0.0<br/>app/model.py"]
        FEAT --> IF["Isolation Forest v1.0.1<br/>app/anomaly.py"]
        VAL --> TEMP["Temporal Intelligence<br/>app/temporal.py"]
        VAL --> NET["Network Health Monitor<br/>app/network_health.py"]
        RULE & RF & IF & TEMP & NET --> ARB["Hybrid Decision Arbiter<br/>app/hybrid.py"]
        ARB --> DB[("SQLite WAL<br/>data/trustloop.db")]
    end

    subgraph ControlCenter["Control Center & API"]
        DB -->|"Read-Only (?mode=ro)"| API["FastAPI Backend<br/>app/api.py (:8000)"]
        SIM <-->|"Start / Stop / Step"| API
        API -->|"Vite Proxy /api/*"| UI["React 19 + TypeScript UI<br/>frontend/ (:5173)"]
    end
```

### Subsystem Responsibilities

| Layer | Module | Core Responsibilities |
| :--- | :--- | :--- |
| **Edge Firmware** | [`firmware/esp32_trustloop/esp32_trustloop.ino`](firmware/esp32_trustloop/esp32_trustloop.ino) | Samples 2–3 DS18B20 sensors (`2000 ms`), flags `-127°C` / `85°C` / out-of-range readings as JSON `null`, refreshes local OLED (`500 ms`), and manages non-blocking Wi-Fi & MQTT reconnection. |
| **Ingestion Gateway** | [`app/gateway.py`](app/gateway.py) | Subscribes to `trustloop/+/raw`, validates JSON schema and finite numbers, invokes `ReliabilityEngine` + `HybridArbiter`, and writes atomically to SQLite WAL (`sensor_messages`, `reliability_assessments`). |
| **Deterministic Rules** | [`app/reliability.py`](app/reliability.py) | Evaluates physical limits, pairwise concordance (`2.0°C`), rate bounds (`1.5°C/s`), flatline persistence (`≥ 10` samples & `≥ 15.0s`), and emits an explainable `0–100` penalty index (`calibrated_probability = None`). |
| **Feature Pipeline** | [`app/features.py`](app/features.py) | Stateful per-node rolling extractor computing 43 physical, differential, temporal, drift-slope, and continuity features with non-destructive missing-value handling. |
| **Supervised ML** | [`app/model.py`](app/model.py) | Thread-safe singleton (`ModelManager`) loading `models/latest_model.joblib` (`RandomForestClassifier` + validation-prefit Platt Sigmoid calibration, 5 classes). |
| **Unsupervised ML** | [`app/anomaly.py`](app/anomaly.py) | Thread-safe singleton (`AnomalyDetector`) loading `models/trustloop_iforest_v1_0_1.joblib` (`150` trees, `contamination=0.05`) with normalized `[0.0, 1.0]` scoring and per-feature standardized divergence attribution. |
| **Temporal Engine** | [`app/temporal.py`](app/temporal.py) | Computes EWMA baselines/residuals, two-sided CUSUM charts for gradual drift, windowed mean-shift change points, intermittent spike recurrence/recovery, and zero-variance lockups (`DS18B20_QUANTIZATION_C = 0.0625°C`). |
| **Network Monitor** | [`app/network_health.py`](app/network_health.py) | Decoupled transport diagnostics: sequence gap tracking, burst loss (`seq_gap ≥ 2`), duplicate/out-of-order detection, reboot-aware sequence reset handling, arrival jitter, stale detection (`> 5.0s`), and 10/30/60-sample packet loss rates. |
| **Hybrid Arbiter** | [`app/hybrid.py`](app/hybrid.py) | Safety-first fusion layer combining deterministic rules, ML predictions, anomaly scores, temporal alerts, and transport health with strict override protection and graceful rule-only fallback. |
| **Simulator** | [`app/simulate.py`](app/simulate.py) | Thread-safe software-only telemetry generator supporting 5 scenarios (`normal`, `drift`, `flatline`, `missing`, `disagreement`) routed through the exact production ingestion pipeline. |
| **REST API** | [`app/api.py`](app/api.py) | Read-only SQLite operational API (`1.0.0`), physical vs. simulated telemetry discrimination, simulator lifecycle endpoints, model/benchmark introspection, and static bundle serving. |
| **Frontend UI** | [`frontend/src/`](frontend/src/) | React 19 + TypeScript + Vite SPA with 6 views, live polling/refresh, dark/light theme persistence, and interactive simulator controls. |

---

## Hybrid Arbitration & Safety Invariants

TRUSTLOOP enforces a strict **safety-priority hierarchy** inside [`HybridArbiter._arbitrate()`](app/hybrid.py) so probabilistic ML outputs can never silence hard physical faults or fabricate corroborated physical events:

```mermaid
flowchart TD
    IN["Incoming Telemetry Frame"] --> INV1{"Invariant 1:<br/>Valid JSON & node_id?"}
    INV1 -- No --> U1["UNCERTAIN<br/>Structural Failure"]
    INV1 -- Yes --> INV2{"Invariant 2:<br/>-127°C / 85°C POR /<br/>[-55, 125]°C / invalid flag?"}
    INV2 -- Yes --> SF1["SENSOR FAULT (score ≤ 40)<br/>Never overridden by ML"]
    INV2 -- No --> INV3{"Invariant 3:<br/>Temporal zero-variance<br/>unilateral lockup?"}
    INV3 -- "Yes (Peers differ > 0.60°C)" --> SF2["SENSOR FAULT (score ≤ 45)<br/>ADC Register Lockup"]
    INV3 -- "No / Corroborated steady-state" --> INV4{"Invariant 4:<br/>Supervised RF Model<br/>status == LOADED?"}
    INV4 -- No --> FB["Deterministic Rule Fallback<br/>(+ CUSUM drift → UNCERTAIN)"]
    INV4 -- Yes --> FUSE["Hybrid Fusion<br/>Rules + RF + Isolation Forest + Temporal"]
    FUSE --> ANOM{"Rules & RF = NORMAL,<br/>but IF score ≥ 0.70?"}
    ANOM -- Yes --> U2["UNCERTAIN<br/>Novel OOD Escalation"]
    ANOM -- No --> NET{"Decision in NORMAL/UNCERTAIN<br/>& active transport fault?"}
    NET -- Yes --> NF["NETWORK FAULT (score ≤ 80)"]
    NET -- No --> OUT["Final HybridAssessment"]
```

### Key Safety Guarantees
- **Zero-Substitution Policy:** Missing, `NaN`, `inf`, or `-127.0°C` readings are explicitly preserved as `None` / `null` and flagged via boolean validity masks—never replaced with `0.0°C`.
- **Single-Sensor Corroboration Rule:** If ML predicts `REAL_EVENT_STEP` when only a single sensor changed without peer corroboration, the arbiter downgrades the decision to `UNCERTAIN` or `SENSOR FAULT`.
- **Symmetric Steady-State Protection:** Zero variance across `≥ 3` active sensors within `0.60°C` pairwise agreement is recognized as ultra-stable ambient equilibrium rather than a false flatline fault.
- **Namespace Isolation:** Simulated nodes (`sim*`, `demo*`, or `is_simulated: true`) maintain completely separate rolling state histories from physical hardware nodes.

---

## Edge Hardware & MQTT Telemetry Contract

### ESP32 Wiring & Firmware Configuration

| Peripheral | Interface | Pin / Address | Notes |
| :--- | :--- | :--- | :--- |
| **2–3× DS18B20 Temperature Sensors** | OneWire | `GPIO 4` | Shared bus; `4.7 kΩ` pull-up resistor to `3.3V`; `12-bit` resolution (`0.0625°C` quantization) |
| **SSD1306 OLED Display (128×64)** | I2C | `SDA = GPIO 21`, `SCL = GPIO 22`, Addr `0x3C` | Displays node ID, Wi-Fi/MQTT status, and sensor readings every `500 ms` |
| **Sampling / Publish Cadence** | MQTT | Topic: `trustloop/node-01/raw` | Publishes every `2000 ms`; Wi-Fi retry `5000 ms`, MQTT retry `3000 ms` |

### MQTT Payload Specification (`schema_version: 1`)

Subscribed topic pattern on the gateway: `trustloop/+/raw` (QoS `0`).

```json
{
  "schema_version": 1,
  "node_id": "node-01",
  "seq": 189,
  "uptime_ms": 378012,
  "sensor_count": 3,
  "sensor_1_c": 31.12,
  "sensor_1_valid": true,
  "sensor_2_c": 31.12,
  "sensor_2_valid": true,
  "sensor_3_c": null,
  "sensor_3_valid": false
}
```

- **Backward Compatibility:** Payloads from 2-sensor deployments (omitting `sensor_3_c` and `sensor_3_valid`) are validated and processed seamlessly.
- **Credentials Security:** Firmware reads Wi-Fi and MQTT credentials from a local git-ignored `secrets.h` (`#if __has_include("secrets.h")`).

---

## 43-Feature Engineering & AI/ML Stack

### Online Feature Vector (`FEATURE_NAMES`, 43 Dimensions)

Extracted deterministically per message in [`app/features.py`](app/features.py) over a sliding window (`DEFAULT_WINDOW_SIZE = 10`, `DEFAULT_EXPECTED_INTERVAL_S = 2.0s`):

| Feature Group | Count | Feature Names |
| :--- | :---: | :--- |
| **Sensor Presence & Validity** | 5 | `has_sensor_3`, `num_valid_sensors`, `s1_valid`, `s2_valid`, `s3_valid` |
| **Thermal Readings & Spatial Agreement** | 12 | `s1_temp_c`, `s2_temp_c`, `s3_temp_c`, `sensors_mean_c`, `sensors_median_c`, `sensors_span_c`, `diff_1_2_c`, `diff_1_3_c`, `diff_2_3_c`, `max_pairwise_diff_c`, `mean_pairwise_diff_c`, `exceeds_agreement_threshold` |
| **Instantaneous Dynamics** | 6 | `dt_s`, `s1_rate_c_s`, `s2_rate_c_s`, `s3_rate_c_s`, `max_abs_rate_c_s`, `rate_concordance` |
| **Rolling Window, Flatline & Drift** | 16 | `window_samples`, `window_duration_s`, `s1_rolling_mean_c`, `s2_rolling_mean_c`, `s3_rolling_mean_c`, `s1_rolling_std_c`, `s2_rolling_std_c`, `s3_rolling_std_c`, `s1_rolling_span_c`, `s2_rolling_span_c`, `s3_rolling_span_c`, `s1_flatline_indicator`, `s2_flatline_indicator`, `s3_flatline_indicator`, `drift_slope_1_2_c_s`, `drift_slope_max_c_s` |
| **Transport Continuity** | 4 | `seq_gap`, `is_packet_gap`, `is_reboot`, `is_stale` |

### Production & Research Model Artifacts

| Artifact | Algorithm / Role | Version | Key Parameters & Metadata |
| :--- | :--- | :---: | :--- |
| [`models/latest_model.joblib`](models/latest_model.joblib) / [`models/trustloop_rf_v1_0_0.joblib`](models/trustloop_rf_v1_0_0.joblib) | Supervised `RandomForestClassifier` + Platt Sigmoid Calibration | `1.0.0` | 43 features; 5 classes (`NORMAL`, `SENSOR_FAULT_DRIFT`, `SENSOR_FAULT_FLATLINE`, `SENSOR_FAULT_SPIKE`, `REAL_EVENT_STEP`); validation-prefit calibration; `seed = 42` |
| [`models/trustloop_iforest_v1_0_1.joblib`](models/trustloop_iforest_v1_0_1.joblib) | Unsupervised `IsolationForest` Novelty Detector | `1.0.1` | `n_estimators = 150`, `contamination = 0.05`, `anomaly_threshold = 0.50`, `raw_threshold_offset = -0.03343`, trained on `420` `NORMAL` samples |
| [`models/representation_baselines_v1_0_0/`](models/representation_baselines_v1_0_0/) | PCA (`D=4, 8, 16, 24`) & Statistical Scalers | `1.0.0` | Separate 2-sensor (`28D` statistical) and 3-sensor (`40D` statistical) baselines; `D=16` retains `99.95%` variance |
| [`models/ssl_tcn_v1_0_0/`](models/ssl_tcn_v1_0_0/) (`d4`, `d8`, `d8_balanced`, `d8_derivative`) | Self-Supervised Causal 1D TCN Autoencoder | `1.0.0` | Research-stage masked sequence autoencoders (`CausalConv1d` with zero future leakage); offline research only |

---

## Database Schema & Read-Only Isolation

Operational telemetry is stored in `data/trustloop.db` configured with `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=5000;` so concurrent gateway writes and FastAPI reads never lock.

- **`sensor_messages`:** Stores `id`, `received_at` (UTC ISO-8601), `topic`, `node_id`, `sequence_number`, `uptime_ms`, `sensor_1_c`, `sensor_1_valid`, `sensor_2_c`, `sensor_2_valid`, `sensor_3_c`, `sensor_3_valid`, `validation_status` (`VALID` | `WARNING` | `INVALID`), `validation_reason`, and `raw_payload`.
- **`reliability_assessments`:** Stores `id`, `message_id` (foreign key to `sensor_messages.id`), `received_at`, `node_id`, `decision`, `reliability_score`, `primary_reason`, `reasons` (JSON array), and `diagnostics_json` (complete nested snapshot of rule checks, hybrid arbitration, ML probabilities, anomaly score, temporal indicators, and network health metrics).
- **Read-Only Enforcement:** [`app/api.py`](app/api.py) connects exclusively via `sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)` and enforces `PRAGMA query_only = ON;` (simulator writes pass through [`app/gateway.py`](app/gateway.py) / [`app/simulate.py`](app/simulate.py)).
- **Physical vs. Simulated Isolation:** API queries expose a `source` filter (`physical` | `simulated` | `all`) discriminating simulated nodes (`sim`, `demo`, or `is_simulated: true`) from hardware nodes.

---

## Verified Benchmarks & Scientific Evaluation

> **Scientific Scope Notice:** All metrics reported below were measured offline on deterministic, leakage-free synthetic fault-injection benchmarks (isolated from `data/trustloop.db`). They benchmark algorithmic separation, threshold behavior, calibration, and latency bounds—not uncalibrated empirical field accuracy.

### 1. Deterministic Rule Engine Suite (`evaluation/results.json`, `v1.2.1`)
Evaluated across **5 scenarios × 5 independent trials × 20 steps = 500 samples** (`seed = 42`, `2.0s` step interval):

| Scenario | Samples (Trials) | `NORMAL` | `UNCERTAIN` | `SENSOR FAULT` | Alert Rate | Confirmed Fault Rate | Time to First Alert |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`normal`** | 100 (5) | 100 | 0 | 0 | — | 0.0% FPR (`0/100`) | — |
| **`drift`** | 100 (5) | 29 | 71 | 0 | **100.0%** (`71/71`) | `0.0%` *(attribution ambiguity policy)* | `11.6s` from onset (`0.0s` after `> 2.0°C` threshold) |
| **`flatline`** | 100 (5) | 45 | 0 | 55 | **100.0%** (`55/55`) | **100.0%** (`5/5` trials) | `18.0s` (`9.0` steps) |
| **`missing`** | 100 (5) | 50 | 25 | 25 | — | **100.0%** | `0.0s` (immediate) |
| **`disagreement`** | 100 (5) | 0 | 100 | 0 | **100.0%** (`100/100`) | N/A *(policy: `UNCERTAIN`)* | `0.0s` |

### 2. Supervised Random Forest & Hybrid Arbiter (`baseline_report.json`)
Evaluated on **15 disjoint held-out test experiments (450 post-warmup samples)** across 5 classes (`70/15/15` split, zero train/val/test experiment leakage):

- **Calibrated Random Forest (`v1.0.0`, [`models/model_metadata.json`](models/model_metadata.json)):**
  - Overall Test Accuracy: **`0.9200`** | Macro F1: **`0.9017`** | Weighted F1: **`0.9130`**
  - Per-class F1: `REAL_EVENT_STEP` **`1.0000`**, `SENSOR_FAULT_SPIKE` **`0.9677`**, `SENSOR_FAULT_DRIFT` **`0.9545`**, `NORMAL` **`0.9272`**, `SENSOR_FAULT_FLATLINE` **`0.6591`**
  - Calibration (`baseline_report.json`): Expected Calibration Error (ECE) = `0.0539`, Brier Score = `0.2726`
- **Comparative Engine Safety (450-sample held-out suite, `baseline_report.json`):**

| Engine | Overall Accuracy | Non-Abstained Accuracy | Coverage | False Alarm Rate | Missed Event Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Rule-Only Engine** | `0.5178` | `0.6384` | `0.8111` | **`0.0000`** (`0` FP) | `0.5570` (`132`) |
| **ML-Only Baseline** | `0.8333` | `0.8333` | `1.0000` | `0.2113` (`45` FP) | `0.1266` (`30`) |
| **Hybrid Arbiter** | `0.7267` | **`0.9185`** | `0.7911` | **`0.0000`** (`0` FP) | **`0.1224`** (`29`) |

### 3. Unsupervised Novelty & Anomaly Detection (`anomaly_report.json`, `v1.0.1`)
Evaluated on **1,200 test samples** (`450` standard held-out + `750` unseen novel challenge scenarios):

| Detector | Precision | Recall | F1 Score | False Alarm Rate | Latency (`p50` / `p95`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Isolation Forest (`v1.0.1`)** | **`0.9634`** | `0.6595` | `0.7830` | **`0.0579`** | `11.90 ms` / `50.56 ms` |
| **Classical Statistical Baseline** | `0.8101` | **`0.9379`** | **`0.8693`** | `0.5069` | `0.09 ms` / `0.19 ms` |
| **Supervised Random Forest** | `0.7869` | `0.6750` | `0.7267` | `0.4215` | `136.79 ms` / `359.67 ms` |

- **Novel Unseen Challenges Subset (`750` samples):** Isolation Forest achieved **`1.0000` precision** and **`0.0000` false alarm rate** on `HIGH_AMBIENT_VALID_OPERATION` (`0/150` false alarms, vs. `150/150` false alarms for the supervised RF classifier), plus `94.67%` recall on `MULTI_SENSOR_DRIFT` and `76.0%` recall on `ERRATIC_SENSOR_NOISE`.
- **Full End-to-End Hybrid Pipeline Latency:** `p50 = 322.12 ms`, `p95 = 572.92 ms` (parsing + validation + 43 features + rules + RF + Isolation Forest + arbitration—well within the `2000 ms` telemetry period).

### 4. Temporal Intelligence & Network Health Benchmark (`temporal_network_report.json`)
Evaluated across **8 scenarios × 5 trials × 30 steps = 1,200 samples** (including `PACKET_BURST_AND_IRREGULAR`, `HIGH_AMBIENT_VALID`, `FROZEN_SENSOR_FLATLINE`, `INTERMITTENT_SPIKES`, `GRADUAL_SENSOR_DRIFT`, and `CORROBORATED_REAL_EVENT`):

| System | Precision | Recall | Positive F1 | Negative F1 | Macro F1 | False Alarm Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Deterministic Rules Only** | `0.9474` | `0.2951` | `0.4500` | `0.8900` | `0.6700` | `0.0056` |
| **Supervised RF Only** | `0.3378` | `0.5836` | `0.4279` | `0.6964` | `0.5622` | `0.3899` |
| **Unsupervised Isolation Forest** | `0.6189` | `0.5803` | `0.5990` | `0.8690` | `0.7340` | `0.1218` |
| **Step 3 Temporal + Network Hybrid** | `0.5471` | **`0.8000`** | **`0.6498`** | `0.8405` | **`0.7452`** | `0.2257` |

### 5. Phase 4 Representation Learning Research (`stage3_evaluation_results.json`)
Offline comparative evaluation freezing representations from `PCA (16D)`, `Engineered Features (43D)`, `TCN-D16 (16D)`, and `TCN-D8 (8D)` under identical Random Forest classifiers on the **120-sample Track A 5-class synthetic test set**:

| Representation | Dimensions | Accuracy | Macro F1 | Brier Score | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **PCA (`Rep B`)** | 16 | **`0.7833`** | **`0.7855`** | `0.3354` | Best overall accuracy & macro F1; `100%` `REAL_EVENT` recall |
| **Engineered (`Rep A`)** | 43 | `0.7583` | `0.7557` | **`0.3100`** | Best probability calibration (Brier) & `91.67%` `UNCERTAIN` recall |
| **TCN-D16 (`Rep C`)** | 16 | `0.6083` | `0.6130` | `0.5147` | Underperforms conventional representations during rapid thermal transitions |
| **TCN-D8 (`Rep D`)** | 8 | `0.5750` | `0.5711` | `0.5629` | Retained as offline research baseline |

---

## Control Center Frontend

Built with **React 19**, **TypeScript**, **Vite 8**, and **Lucide Icons** ([`frontend/src/`](frontend/src/)). Hash-routed across six operational views:

| Tab / Route | View Component | Operational Features |
| :--- | :--- | :--- |
| **`#overview`** | [`OverviewPage.tsx`](frontend/src/pages/OverviewPage.tsx) | Fleet-wide KPIs, live gateway freshness indicator, 5-class assessment breakdown, average reliability score, physical vs. simulated counts, and latest incident banner. |
| **`#devices`** | [`DevicesPage.tsx`](frontend/src/pages/DevicesPage.tsx) | Per-node online/offline status (`TRUSTLOOP_ONLINE_THRESHOLD_S = 60s`), uptime, sequence counter, multi-sensor readings, and source badges (`Physical` vs. `Simulated`). |
| **`#telemetry`** | [`TelemetryPage.tsx`](frontend/src/pages/TelemetryPage.tsx) | Interactive multi-sensor `TimeSeriesChart` (`S1`, `S2`, `S3`), inter-sensor differential tracking, node/source filters, and packet-gap markers. |
| **`#reliability`** | [`ReliabilityPage.tsx`](frontend/src/pages/ReliabilityPage.tsx) | Detailed hybrid decision feed showing Rule Decision, ML Prediction & Calibrated Confidence, Isolation Forest Anomaly Score, Temporal/Network diagnostics, and Arbiter Rationale. |
| **`#events`** | [`EventsPage.tsx`](frontend/src/pages/EventsPage.tsx) | Searchable audit log of ingestion validation outcomes (`VALID`, `WARNING`, `INVALID`), raw MQTT JSON payloads, and decision filters. |
| **`#system-status`** | [`SettingsPage.tsx`](frontend/src/pages/SettingsPage.tsx) | SQLite database footprint, live Mosquitto broker reachability & latency probe, loaded model versions, and interactive [`SimulatorControlPanel.tsx`](frontend/src/components/simulator/SimulatorControlPanel.tsx). |

---

## REST API Reference

Base URL: `http://127.0.0.1:8000` (OpenAPI / Swagger UI at `/docs`). CORS is enabled for `localhost:5173`, `127.0.0.1:5173`, `localhost:3000`, and `127.0.0.1:3000`.

### Operational Telemetry & Health

| Method | Endpoint | Query / Body Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | — | Database connectivity probe, total message & assessment counts |
| `GET` | `/api/overview` | — | Gateway live status, device online/offline counts, decision distribution, latest incident, model metadata |
| `GET` | `/api/devices` | — | Summary status and latest reading for all discovered nodes |
| `GET` | `/api/devices/{node_id}` | `node_id` (path) | Single-node summary and freshness status |
| `GET` | `/api/telemetry` | `node_id`, `source` (`physical`\|`simulated`), `limit` (`1–1000`, default `100`) | Time-ordered multi-sensor telemetry series |
| `GET` | `/api/reliability/assessments` | `node_id`, `source`, `decision`, `limit` (`1–200`, default `50`) | Explainable diagnostic checks, rule scores, and hybrid ML/anomaly/temporal/network metadata |
| `GET` | `/api/events` | `node_id`, `source`, `validation_status`, `decision`, `search`, `limit` | Raw MQTT payload & validation audit history |
| `GET` | `/api/system/status` | — | Database size, MQTT host/port/topic, live broker TCP probe & latency |

### Hardware-Free Simulator Control

| Method | Endpoint | Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/simulator/status` | — | Current simulator state, scenario, step counter, and interval |
| `POST` | `/api/simulator/start` | `{ scenario, interval_s, count, node_id }` | Start background synthetic telemetry injection |
| `POST` | `/api/simulator/stop` | — | Stop background simulator loop |
| `POST` | `/api/simulator/step` | `{ scenario, node_id }` | Execute one synchronous simulation step and return payload + assessment |
| `POST` | `/api/simulator/reset` | — | Reset simulator sequence and scenario state |

### Model & Evaluation Introspection

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/model/status` | Runtime status, version, calibration flag, and test metrics for Supervised RF + Isolation Forest |
| `GET` | `/api/temporal/status` | Runtime configuration and tracked node count of `TemporalIntelligenceEngine` |
| `GET` | `/api/network/status` | Runtime configuration and tracked node count of `NetworkHealthMonitor` |
| `GET` | `/api/model/anomaly/status` | Unsupervised Isolation Forest threshold, version, and reference distribution status |
| `GET` | `/api/model/anomaly/evaluation` | Unsupervised anomaly benchmark report JSON |
| `GET` | `/api/model/evaluation` | Comparative hybrid benchmark report JSON |
| `GET` | `/api/model/baseline` | Leakage-free baseline evaluation report JSON (`baseline_v1_0_0`) |

---

## Configuration & Environment Variables

Copy [`.env.example`](.env.example) to `.env` in the repository root. `.env` is excluded from Git tracking via [`.gitignore`](.gitignore).

| Variable | Default | Used By | Description |
| :--- | :--- | :--- | :--- |
| `TRUSTLOOP_MQTT_HOST` | `127.0.0.1` | `gateway.py`, `api.py` | Mosquitto broker hostname or IP |
| `TRUSTLOOP_MQTT_PORT` | `1883` | `gateway.py`, `api.py` | Mosquitto broker TCP port |
| `TRUSTLOOP_MQTT_USER` | `trustloop` | `gateway.py` | MQTT username for broker authentication |
| `TRUSTLOOP_MQTT_PASSWORD` | `""` | `gateway.py` | MQTT password (stored only in `.env`) |
| `TRUSTLOOP_MQTT_CLIENT_ID` | `trustloop-python-gateway-<pid>` | `gateway.py` | Optional fixed MQTT client identifier |
| `TRUSTLOOP_ONLINE_THRESHOLD_S` | `60` | `api.py` | Freshness threshold (seconds) before a device is marked offline |

---

## Installation & Running

### Prerequisites
- **Python 3.11+** (verified on Python `3.14`)
- **Node.js 20+** and `npm`
- **Eclipse Mosquitto** *(optional—required only for live ESP32 hardware or MQTT streaming)*

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/devaprasathk28-dot/TRUSTLOOP.git
cd TRUSTLOOP

# Python backend & ML dependencies
pip install -r requirements.txt

# Environment configuration
cp .env.example .env
# Edit .env and set TRUSTLOOP_MQTT_PASSWORD

# Frontend dependencies
cd frontend
npm install
cd ..
```

### 2. Start Backend & Frontend (Development Mode)

Start the FastAPI backend (`:8000`):
```bash
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the Vite dev server (`:5173`):
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173/** in your browser (Swagger API docs: **http://127.0.0.1:8000/docs**).

### 3. Production Single-Server Build

If `frontend/dist/` exists, FastAPI automatically mounts and serves the static SPA at `/`:
```bash
cd frontend
npm run build
cd ..
python -m uvicorn app.api:app --host 0.0.0.0 --port 8000
```

### 4. Connect Live MQTT & ESP32 Hardware (Optional)

1. Start Mosquitto on port `1883` with credentials matching `.env`.
2. Start the Python MQTT ingestion gateway:
   ```bash
   python app/gateway.py
   ```
3. Create `firmware/esp32_trustloop/secrets.h` (git-ignored) with your Wi-Fi and MQTT broker credentials, then flash `firmware/esp32_trustloop/esp32_trustloop.ino` to your ESP32.

### 5. Run Hardware-Free Simulation (No Broker Needed)

Use the **System Status** panel in the dashboard or launch via CLI:
```bash
# Scenarios: normal | drift | flatline | missing | disagreement
python app/simulate.py --scenario drift --interval 2.0
```

---

## Testing & Evidence Verification

```bash
# Run full Python test suite
python -m pytest

# Lint & build frontend
cd frontend
npm run lint
npm run build
cd ..

# Verify cryptographic SHA-256 evidence manifest & deterministic evaluation rerun
python app/verify_evidence.py
```

> **Reproducibility Test Note:** `tests/test_ssl_baselines.py::test_8_database_integrity_unchanged` and `tests/test_ssl_dataset.py::test_11_source_database_unchanged` assert frozen offline-research baseline row counts (`31,327` or `31,737`) on `data/trustloop.db`. If you run live MQTT ingestion or simulator streams against `data/trustloop.db`, those two offline snapshot assertions will reflect the newly appended rows.

---

## Repository Structure

```text
TRUSTLOOP/
├── app/
│   ├── api.py                          # Read-only FastAPI backend & static frontend mount
│   ├── gateway.py                      # MQTT subscriber, validator, pipeline & SQLite writer
│   ├── reliability.py                  # Deterministic physical & sensor rule engine
│   ├── features.py                     # 43-feature online extraction engine
│   ├── model.py                        # Calibrated Random Forest inference manager
│   ├── anomaly.py                      # Isolation Forest unsupervised novelty detector
│   ├── temporal.py                     # EWMA, CUSUM, change-point & flatline temporal engine
│   ├── network_health.py               # Decoupled MQTT transport health monitor
│   ├── hybrid.py                       # Safety-first hybrid decision arbiter
│   ├── simulate.py                     # Hardware-free 5-scenario telemetry simulator
│   ├── dataset.py                      # Synthetic 3-sensor training/eval generator
│   ├── anomaly_dataset.py              # Unseen novel anomaly scenario generator
│   ├── ssl_dataset.py                  # Offline Phase 4 windowed dataset builder
│   ├── ssl_baselines.py                # PCA & statistical representation baselines
│   ├── ssl_tcn.py                      # Causal 1D TCN masked sequence autoencoder
│   ├── train.py                        # Supervised RF + Platt calibration training
│   ├── evaluate.py / baseline_eval.py  # Rule, RF & Hybrid evaluation harnesses
│   ├── evaluate_anomaly.py             # Unsupervised novelty benchmark harness
│   ├── evaluate_hybrid.py              # End-to-end hybrid benchmark harness
│   ├── evaluate_temporal_network.py    # Step 3 temporal + network evaluation harness
│   └── aggregate.py / evidence.py / verify_evidence.py
├── firmware/
│   └── esp32_trustloop/
│       └── esp32_trustloop.ino         # ESP32 + 2–3x DS18B20 + SSD1306 MQTT firmware
├── frontend/
│   ├── package.json                    # React 19, Vite 8, TypeScript, Lucide, Oxlint
│   ├── vite.config.ts                  # Dev proxy (/api -> 127.0.0.1:8000)
│   └── src/
│       ├── api/client.ts               # Typed API client
│       ├── components/                 # Shell, TimeSeriesChart, ReliabilityBadge, SimulatorPanel
│       └── pages/                      # Overview, Devices, Telemetry, Reliability, Events, Settings
├── models/                             # Serialized RF, Isolation Forest, PCA & TCN artifacts
├── evaluation/                         # Reproducible manifest, SHA-256 fingerprints & JSON reports
├── data/
│   └── processed/ssl_v1_0_0/           # Processed offline SSL windows & split manifests
├── scripts/                            # Audit, training, benchmark, USB & MQTT utilities
├── tests/                              # Comprehensive pytest & unittest verification suites
├── .env.example                        # MQTT environment configuration template
├── .gitignore                          # Excludes .env, local *.db, logs, backups & secrets.h
└── requirements.txt                    # Python package dependencies
```

---

## Security, Governance & Operational Limitations

- **Credential & Secret Isolation:** Broker passwords and Wi-Fi credentials belong strictly in `.env` and `firmware/esp32_trustloop/secrets.h` (both excluded in `.gitignore`). API endpoints expose only non-sensitive host/port status and are tested against secret leakage in `tests/test_api.py`.
- **Database Write Isolation:** Only [`app/gateway.py`](app/gateway.py) (and [`app/simulate.py`](app/simulate.py) via `ingest_payload`) writes to `data/trustloop.db`. All read endpoints in [`app/api.py`](app/api.py) open SQLite strictly with `?mode=ro` and `PRAGMA query_only = ON`.
- **Score vs. Probability Transparency:** Deterministic `reliability_score` (`0.0–100.0`) is an engineering penalty index (`calibrated_probability = None`), kept explicitly distinct from Platt-calibrated ML probabilities so operators never mistake heuristic scores for empirical likelihoods.
- **Empirical Field Scope:** Offline benchmarks verify deterministic rule behavior, safety invariants, calibration, and synthetic fault separation. Unlabeled physical captures are never evaluated against heuristic outputs to avoid circular ground-truth claims.
- **Graceful Degradation:** If model artifacts are missing or corrupted, `ModelManager` and `AnomalyDetector` transition to `UNAVAILABLE` and `HybridArbiter` seamlessly continues operating via deterministic physical rules.

---

## Troubleshooting

| Symptom | Likely Cause | Resolution |
| :--- | :--- | :--- |
| **`503` / Database missing on `/api/overview`** | Fresh clone without `data/trustloop.db` initialized yet | Run `python app/gateway.py` or trigger a step in the simulator (`python app/simulate.py --scenario normal --count 5`) to initialize SQLite tables. |
| **Frontend shows API offline / proxy `ECONNREFUSED`** | Vite (`:5173`) is running without FastAPI (`:8000`) | Start the backend via `python -m uvicorn app.api:app --host 127.0.0.1 --port 8000`. |
| **Gateway fails to connect to `127.0.0.1:1883`** | Mosquitto broker stopped or `.env` credentials mismatch | Start Mosquitto and verify `TRUSTLOOP_MQTT_USER` / `TRUSTLOOP_MQTT_PASSWORD` in `.env` match your broker password file. |
| **`InconsistentVersionWarning` from `scikit-learn`** | Serialized `1.9.1` model artifacts loaded under `scikit-learn==1.8.0` | Expected informational warning on startup; inference remains functional, or retrain locally via `python app/train.py` if exact runtime version parity is desired. |

---

## Contributing & Maintainer

Contributions, bug reports, and architecture improvements are welcome:

1. Fork the repository and create a feature branch (`git checkout -b feat/your-feature`).
2. Ensure all verification checks pass before submitting a pull request:
   - `python -m pytest`
   - `cd frontend && npm run lint && npm run build`
   - `python app/verify_evidence.py`
3. Keep `.env`, `secrets.h`, local `*.db`, and backup artifacts untracked.

**Maintainer:** DEVAPRASATH K ([devaprasathk28-dot](https://github.com/devaprasathk28-dot/TRUSTLOOP))

---

<div align="center">

**TRUSTLOOP** — Built for explainable, safety-first IoT telemetry reliability.

[Back to Top ↑](#trustloop)

</div>

"""Stage 3.1.2: Independent Confusion Matrix and Safety Metric Correction Script."""

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import joblib

STAGE3_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
REPRO_JSON = STAGE3_DIR / "stage3_1_reproduction_audit.json"
EXTRACTED_NPZ = STAGE3_DIR / "extracted_representations.npz"

CLASSES = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def audit_model_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray):
    # Ensure confusion matrix adheres to fixed class order:
    # 0: NORMAL, 1: REAL_EVENT, 2: SENSOR_FAULT, 3: NETWORK_FAULT, 4: UNCERTAIN
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    
    assert cm.sum() == 120, f"Confusion matrix total != 120 in {name}"
    row_sums = cm.sum(axis=1)
    for i, c in enumerate(CLASSES):
        assert row_sums[i] == 24, f"Row sum for class {c} is {row_sums[i]} != 24 in {name}"

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    # Per-class metrics
    per_class = {}
    for i, c in enumerate(CLASSES):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(120 - tp - fp - fn)
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / 24.0)
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[c] = {
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": 24,
        }

    # SAFETY METRIC RECONCILIATION
    # Row 0: NORMAL, Row 1: REAL_EVENT, Row 2: SENSOR_FAULT, Row 3: NETWORK_FAULT, Row 4: UNCERTAIN
    # Fault classes: SENSOR_FAULT (index 2) and NETWORK_FAULT (index 3)
    
    # 1. Sensor fault recall
    sensor_fault_tp = int(cm[2, 2])
    sensor_fault_recall = float(sensor_fault_tp / 24.0)
    missed_sensor_fault_count = int(24 - sensor_fault_tp)
    missed_sensor_fault_rate = float(missed_sensor_fault_count / 24.0)

    # 2. Network fault recall
    network_fault_tp = int(cm[3, 3])
    network_fault_recall = float(network_fault_tp / 24.0)
    missed_network_fault_count = int(24 - network_fault_tp)
    missed_network_fault_rate = float(missed_network_fault_count / 24.0)

    # 3. Combined fault true positives
    # Option A: Diagonal fault TP (Strict class-correct fault detection):
    combined_fault_tp_diagonal = sensor_fault_tp + network_fault_tp
    overall_fault_recall_diagonal = float(combined_fault_tp_diagonal / 48.0)

    # Option B: Any fault predicted as any fault (Binary Fault Detection):
    # SENSOR predicted as SENSOR or NETWORK: cm[2, 2] + cm[2, 3]
    # NETWORK predicted as SENSOR or NETWORK: cm[3, 2] + cm[3, 3]
    binary_fault_tp = int(cm[2:4, 2:4].sum())
    binary_fault_recall = float(binary_fault_tp / 48.0)

    # 4. Missed fault rate (Fault predicted as Non-Fault: NORMAL, REAL, or UNCERTAIN)
    # Fault rows are 2 and 3; Non-fault columns are 0, 1, 4
    fault_fn_non_fault = int(cm[2:4, [0, 1, 4]].sum())
    missed_fault_rate = float(fault_fn_non_fault / 48.0)

    # 5. False Real-Event Rate (Fault predicted specifically as REAL_EVENT)
    # Fault rows are 2 and 3; REAL_EVENT column is 1
    fault_to_real_event_count = int(cm[2:4, 1].sum())
    false_real_event_rate = float(fault_to_real_event_count / 48.0)

    # 6. Conventional Binary FPR (All 72 Non-Faults as Negative)
    # Non-fault rows are 0, 1, 4 (total 72 samples). Fault columns are 2, 3.
    binary_fp = int(cm[[0, 1, 4], :][:, [2, 3]].sum())
    binary_tn = int(cm[[0, 1, 4], :][:, [0, 1, 4]].sum())
    conventional_binary_fpr = float(binary_fp / 72.0)

    # 7. Benign False Alarm Rate (Only NORMAL and REAL_EVENT as Negative, total 48 samples)
    # Benign rows are 0, 1. Fault columns are 2, 3.
    benign_fp = int(cm[0:2, :][:, [2, 3]].sum())
    benign_false_alarm_rate = float(benign_fp / 48.0)

    # 8. Uncertain Class Recall
    uncertain_tp = int(cm[4, 4])
    uncertain_recall = float(uncertain_tp / 24.0)

    return {
        "confusion_matrix": cm.tolist(),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "safety_metrics": {
            "sensor_fault_recall": {
                "tp": sensor_fault_tp,
                "denom": 24,
                "value": round(sensor_fault_recall, 4),
                "fraction": f"{sensor_fault_tp}/24",
            },
            "network_fault_recall": {
                "tp": network_fault_tp,
                "denom": 24,
                "value": round(network_fault_recall, 4),
                "fraction": f"{network_fault_tp}/24",
            },
            "combined_fault_tp_diagonal": {
                "tp": combined_fault_tp_diagonal,
                "denom": 48,
                "value": round(overall_fault_recall_diagonal, 4),
                "fraction": f"{combined_fault_tp_diagonal}/48",
            },
            "binary_fault_tp_any_fault": {
                "tp": binary_fault_tp,
                "denom": 48,
                "value": round(binary_fault_recall, 4),
                "fraction": f"{binary_fault_tp}/48",
            },
            "missed_fault_rate": {
                "count": fault_fn_non_fault,
                "denom": 48,
                "value": round(missed_fault_rate, 4),
                "fraction": f"{fault_fn_non_fault}/48",
            },
            "false_real_event_rate": {
                "count": fault_to_real_event_count,
                "denom": 48,
                "value": round(false_real_event_rate, 4),
                "fraction": f"{fault_to_real_event_count}/48",
            },
            "conventional_binary_fpr": {
                "fp": binary_fp,
                "denom": 72,
                "value": round(conventional_binary_fpr, 4),
                "fraction": f"{binary_fp}/72",
            },
            "benign_false_alarm_rate": {
                "fp": benign_fp,
                "denom": 48,
                "value": round(benign_false_alarm_rate, 4),
                "fraction": f"{benign_fp}/48",
            },
            "uncertain_recall": {
                "tp": uncertain_tp,
                "denom": 24,
                "value": round(uncertain_recall, 4),
                "fraction": f"{uncertain_tp}/24",
            },
        },
    }


def main():
    print("=" * 80)
    print("STAGE 3.1.2: INDEPENDENT CONFUSION MATRIX & SAFETY METRIC RECONCILIATION")
    print("=" * 80)

    # 1. Load ground truth test labels
    rep_data = np.load(EXTRACTED_NPZ, allow_pickle=True)
    test_mask = (rep_data["splits"] == "test")
    raw_labels = rep_data["labels"][test_mask]
    y_true = np.array([CLASS_TO_IDX[l] for l in raw_labels])

    with open(REPRO_JSON, "r", encoding="utf-8") as f:
        repro = json.load(f)

    # Model prediction mapping
    # Note: In reproduction audit, LabelEncoder sorted alphabetically:
    # 0: NETWORK_FAULT, 1: NORMAL, 2: REAL_EVENT, 3: SENSOR_FAULT, 4: UNCERTAIN
    # We map predictions to our canonical index:
    # 0: NORMAL, 1: REAL_EVENT, 2: SENSOR_FAULT, 3: NETWORK_FAULT, 4: UNCERTAIN
    le = LabelEncoder()
    le.fit(CLASSES)
    # le.classes_ = ['NETWORK_FAULT', 'NORMAL', 'REAL_EVENT', 'SENSOR_FAULT', 'UNCERTAIN']
    le_to_canonical = {
        0: 3, # NETWORK_FAULT -> 3
        1: 0, # NORMAL -> 0
        2: 1, # REAL_EVENT -> 1
        3: 2, # SENSOR_FAULT -> 2
        4: 4, # UNCERTAIN -> 4
    }

    model_preds_raw = {
        "Engineered (43D)": np.array(repro["Rep A (Engineered)"]["y_pred"]),
        "PCA (16D)": np.array(repro["Rep B (PCA)"]["y_pred"]),
        "TCN-D16 (16D)": np.array(repro["Rep C (TCN-D16)"]["y_pred"]),
        "TCN-D8 (8D)": np.array(repro["Rep D (Original TCN-D8)"]["y_pred"]),
    }

    models_audited = {}
    for name, p_raw in model_preds_raw.items():
        y_p = p_raw  # Already in canonical order: 0:NORMAL, 1:REAL, 2:SENSOR, 3:NETWORK, 4:UNCERTAIN
        res = audit_model_metrics(name, y_true, y_p)
        models_audited[name] = res

    print("\nRECONSTRUCTED CONFUSION MATRICES (Canonical Order: NORMAL, REAL, SENSOR, NETWORK, UNCERTAIN):")
    for name, r in models_audited.items():
        print(f"\n--- {name} ---")
        cm = np.array(r["confusion_matrix"])
        print(cm)
        s = r["safety_metrics"]
        print(f"  Sensor Fault Recall      : {s['sensor_fault_recall']['fraction']} = {s['sensor_fault_recall']['value']*100:.2f}%")
        print(f"  Network Fault Recall     : {s['network_fault_recall']['fraction']} = {s['network_fault_recall']['value']*100:.2f}%")
        print(f"  Combined Diagonal TP     : {s['combined_fault_tp_diagonal']['fraction']} = {s['combined_fault_tp_diagonal']['value']*100:.2f}%")
        print(f"  Binary Fault TP          : {s['binary_fault_tp_any_fault']['fraction']} = {s['binary_fault_tp_any_fault']['value']*100:.2f}%")
        print(f"  Missed Fault Rate (to non): {s['missed_fault_rate']['fraction']} = {s['missed_fault_rate']['value']*100:.2f}%")
        print(f"  False Real Event Rate    : {s['false_real_event_rate']['fraction']} = {s['false_real_event_rate']['value']*100:.2f}%")
        print(f"  Conventional Binary FPR  : {s['conventional_binary_fpr']['fraction']} = {s['conventional_binary_fpr']['value']*100:.2f}%")
        print(f"  Benign False Alarm Rate  : {s['benign_false_alarm_rate']['fraction']} = {s['benign_false_alarm_rate']['value']*100:.2f}%")
        print(f"  Uncertain Recall         : {s['uncertain_recall']['fraction']} = {s['uncertain_recall']['value']*100:.2f}%")

    out_json = STAGE3_DIR / "stage3_1_2_corrected_safety_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(models_audited, f, indent=2)
    print(f"\nSaved corrected safety metrics to {out_json}")

    # Save CSV
    csv_rows = []
    for name, r in models_audited.items():
        s = r["safety_metrics"]
        csv_rows.append({
            "Representation": name,
            "Accuracy": r["accuracy"],
            "Macro_F1": r["macro_f1"],
            "Sensor_Fault_Recall": s["sensor_fault_recall"]["fraction"],
            "Network_Fault_Recall": s["network_fault_recall"]["fraction"],
            "Combined_Fault_Recall_Diagonal": s["combined_fault_tp_diagonal"]["fraction"],
            "Binary_Fault_Recall_Any": s["binary_fault_tp_any_fault"]["fraction"],
            "Missed_Fault_Rate": s["missed_fault_rate"]["fraction"],
            "False_Real_Event_Rate": s["false_real_event_rate"]["fraction"],
            "Conventional_Binary_FPR": s["conventional_binary_fpr"]["fraction"],
            "Benign_False_Alarm_Rate": s["benign_false_alarm_rate"]["fraction"],
            "Uncertain_Recall": s["uncertain_recall"]["fraction"],
        })
    df_csv = pd.DataFrame(csv_rows)
    out_csv = STAGE3_DIR / "stage3_1_2_confusion_matrices.csv"
    df_csv.to_csv(out_csv, index=False)
    print(f"Saved summary CSV to {out_csv}")


if __name__ == "__main__":
    main()

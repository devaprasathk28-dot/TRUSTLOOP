"""Stage 3 Downstream Representation Training and Evaluation Script.

Trains an identical downstream classifier on all 4 representations:
- Classifier: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, min_samples_leaf=2, max_depth=None, n_jobs=1)
- Preprocessing: StandardScaler fitted STRICTLY on the training split only.

Evaluates on the held-out test split (120 windows from disjoint experiments):
1. Primary: Accuracy, Macro F1, Weighted F1, Per-class Precision/Recall, Confusion Matrix
2. Reliability & Safety:
   - FPR (Normal/Real Event misclassified as Fault)
   - Missed sensor-fault rate (Sensor Fault predicted as Normal/Real)
   - Missed network-fault rate (Network Fault predicted as Normal/Real)
   - False real-event classification rate (Fault predicted as Real Event)
3. Probability Quality:
   - Multi-class Brier score
   - Expected Calibration Error (ECE)
4. Stratified Sub-analysis:
   - 3-sensor topology
   - 2-sensor topology
   - Bootstrap 95% Confidence Intervals
"""

import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder, StandardScaler

OUT_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
REP_FILE = OUT_DIR / "extracted_representations.npz"
RESULTS_JSON = OUT_DIR / "stage3_evaluation_results.json"


def compute_multiclass_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) for multi-class classification."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    N = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            avg_acc = np.mean(accuracies[in_bin])
            avg_conf = np.mean(confidences[in_bin])
            ece += np.abs(avg_acc - avg_conf) * (np.sum(in_bin) / N)

    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    """Multi-class Brier score."""
    y_onehot = np.zeros_like(probs)
    for i, label in enumerate(y_true):
        y_onehot[i, label] = 1.0
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def evaluate_classifier_performance(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    classes: list[str],
) -> dict:
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted"))

    prec_per_class = precision_score(y_test, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    rec_per_class = recall_score(y_test, y_pred, average=None, labels=range(len(classes)), zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=range(len(classes)))

    # Per-class breakdown
    per_class = {}
    for idx, cname in enumerate(classes):
        per_class[cname] = {
            "precision": round(float(prec_per_class[idx]), 4),
            "recall": round(float(rec_per_class[idx]), 4),
            "support": int((y_test == idx).sum()),
        }

    # Safety metrics
    # Fault classes: SENSOR_FAULT (idx 2), NETWORK_FAULT (idx 3)
    # Benign classes: NORMAL (idx 0), REAL_EVENT (idx 1)
    fault_mask = np.isin(y_test, [classes.index("SENSOR_FAULT"), classes.index("NETWORK_FAULT")])
    benign_mask = np.isin(y_test, [classes.index("NORMAL"), classes.index("REAL_EVENT")])
    pred_fault = np.isin(y_pred, [classes.index("SENSOR_FAULT"), classes.index("NETWORK_FAULT")])
    pred_benign = np.isin(y_pred, [classes.index("NORMAL"), classes.index("REAL_EVENT")])

    fpr = float(np.mean(pred_fault[benign_mask])) if benign_mask.sum() > 0 else 0.0
    fnr = float(np.mean(pred_benign[fault_mask])) if fault_mask.sum() > 0 else 0.0

    # Missed sensor fault: SENSOR_FAULT predicted as benign
    sf_idx = classes.index("SENSOR_FAULT")
    sf_mask = (y_test == sf_idx)
    missed_sf = float(np.mean(pred_benign[sf_mask])) if sf_mask.sum() > 0 else 0.0

    # Missed network fault: NETWORK_FAULT predicted as benign
    nf_idx = classes.index("NETWORK_FAULT")
    nf_mask = (y_test == nf_idx)
    missed_nf = float(np.mean(pred_benign[nf_mask])) if nf_mask.sum() > 0 else 0.0

    # False real-event rate: Faults predicted as REAL_EVENT
    re_idx = classes.index("REAL_EVENT")
    pred_re = (y_pred == re_idx)
    false_re = float(np.mean(pred_re[fault_mask])) if fault_mask.sum() > 0 else 0.0

    # Calibration & probability metrics
    brier = compute_multiclass_brier(y_prob, y_test, len(classes))
    ece = compute_multiclass_ece(y_prob, y_test)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "missed_sensor_fault_rate": round(missed_sf, 4),
        "missed_network_fault_rate": round(missed_nf, 4),
        "false_real_event_rate": round(false_re, 4),
        "brier_score": round(brier, 4),
        "expected_calibration_error": round(ece, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def run_bootstrap_ci(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> dict:
    rng = np.random.RandomState(seed)
    n = len(y_test)
    boot_acc = []
    boot_f1 = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        boot_acc.append(accuracy_score(y_test[idx], y_pred[idx]))
        boot_f1.append(f1_score(y_test[idx], y_pred[idx], average="macro", zero_division=0))

    return {
        "accuracy_ci_95": [round(float(np.percentile(boot_acc, 2.5)), 4), round(float(np.percentile(boot_acc, 97.5)), 4)],
        "macro_f1_ci_95": [round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)],
    }


def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 3: Downstream Representation Training & Evaluation")
    print("=" * 80)

    data = np.load(REP_FILE, allow_pickle=True)
    labels = data["labels"]
    splits = data["splits"]
    sensor_counts = data["sensor_counts"]
    exp_ids = data["experiment_ids"]

    le = LabelEncoder()
    # Explicit class order
    classes = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
    le.fit(classes)
    y_all = le.transform(labels)

    train_mask = (splits == "train")
    val_mask = (splits == "val")
    test_mask = (splits == "test")

    print(f"Data Partitions: Train={train_mask.sum()}, Val={val_mask.sum()}, Test={test_mask.sum()}")
    print("Classes:", classes)

    representations = {
        "Rep A (Engineered)": data["rep_a_engineered"],
        "Rep B (PCA)": data["rep_b_pca"],
        "Rep C (TCN-D16)": data["rep_c_tcn_d16"],
        "Rep D (Original TCN-D8)": data["rep_d_tcn_d8"],
    }

    results = {
        "overall_test": {},
        "three_sensor_test": {},
        "two_sensor_test": {},
        "bootstrap_ci": {},
        "models": {},
    }

    # Common classifier config
    clf_kwargs = {
        "n_estimators": 300,
        "class_weight": "balanced",
        "random_state": 42,
        "min_samples_leaf": 2,
        "max_depth": None,
        "n_jobs": 1,
    }

    for rep_name, X_full in representations.items():
        print(f"\nEvaluating {rep_name} (Dimensions: {X_full.shape[1]})...")
        X_tr = X_full[train_mask]
        y_tr = y_all[train_mask]

        X_te = X_full[test_mask]
        y_te = y_all[test_mask]
        sc_te = sensor_counts[test_mask]

        # Standardize using training data only
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

        # Train Random Forest
        t0 = time.perf_counter()
        clf = RandomForestClassifier(**clf_kwargs)
        clf.fit(X_tr_scaled, y_tr)
        train_duration = time.perf_counter() - t0

        # Predict on Test
        y_te_pred = clf.predict(X_te_scaled)
        y_te_prob = clf.predict_proba(X_te_scaled)

        # 1. Overall Test Metrics
        perf_overall = evaluate_classifier_performance(y_te, y_te_pred, y_te_prob, classes)
        results["overall_test"][rep_name] = perf_overall
        results["overall_test"][rep_name]["dimensions"] = X_full.shape[1]
        results["overall_test"][rep_name]["train_duration_s"] = round(train_duration, 3)

        # 2. Bootstrap CIs
        boot = run_bootstrap_ci(y_te, y_te_pred, n_bootstrap=500, seed=42)
        results["bootstrap_ci"][rep_name] = boot

        # 3. 3-Sensor Topology Subset
        m3_te = (sc_te == 3)
        perf_3s = evaluate_classifier_performance(y_te[m3_te], y_te_pred[m3_te], y_te_prob[m3_te], classes)
        results["three_sensor_test"][rep_name] = perf_3s

        # 4. 2-Sensor Topology Subset
        m2_te = (sc_te == 2)
        perf_2s = evaluate_classifier_performance(y_te[m2_te], y_te_pred[m2_te], y_te_prob[m2_te], classes)
        results["two_sensor_test"][rep_name] = perf_2s

        # Save model artifact
        model_save_path = OUT_DIR / f"rf_{rep_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib"
        joblib.dump({"classifier": clf, "scaler": scaler, "classes": classes}, model_save_path)
        print(f"  Accuracy:  {perf_overall['accuracy'] * 100:.2f}% (95% CI: [{boot['accuracy_ci_95'][0]*100:.1f}%, {boot['accuracy_ci_95'][1]*100:.1f}%])")
        print(f"  Macro F1:  {perf_overall['macro_f1']:.4f} (95% CI: [{boot['macro_f1_ci_95'][0]:.4f}, {boot['macro_f1_ci_95'][1]:.4f}])")
        print(f"  FPR:       {perf_overall['false_positive_rate'] * 100:.2f}% | Missed Faults (FNR): {perf_overall['false_negative_rate'] * 100:.2f}%")
        print(f"  Brier:     {perf_overall['brier_score']:.4f} | ECE: {perf_overall['expected_calibration_error']:.4f}")

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print Master Comparison Table
    print("\n" + "=" * 115)
    print("MASTER DOWNSTREAM REPRESENTATION COMPARISON (HELD-OUT TEST SET, N=120)")
    print("=" * 115)
    print(f"{'Representation':<25} | {'Dims':<5} | {'Accuracy':<9} | {'Macro F1':<9} | {'Wtd F1':<8} | {'Fault Recall':<13} | {'FPR':<7} | {'Brier':<7} | {'ECE':<7}")
    print("-" * 115)
    for rep_name in representations:
        r = results["overall_test"][rep_name]
        fault_rec = 1.0 - r["false_negative_rate"]
        print(
            f"{rep_name:<25} | {r['dimensions']:<5} | {r['accuracy']:<9.4f} | {r['macro_f1']:<9.4f} | {r['weighted_f1']:<8.4f} | {fault_rec:<13.4f} | {r['false_positive_rate']:<7.4f} | {r['brier_score']:<7.4f} | {r['expected_calibration_error']:<7.4f}"
        )
    print("=" * 115)


if __name__ == "__main__":
    main()


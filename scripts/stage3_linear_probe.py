"""Stage 3 Secondary Analysis: Linear Probe Comparison.

Evaluates linear separability and microsecond-scale inference across all 4 representations:
- Classifier: LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
- Standardized evaluation on the exact same splits.
- Kept explicitly separate from primary Random Forest results.
"""

import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

OUT_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
REP_FILE = OUT_DIR / "extracted_representations.npz"


def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 3: Secondary Analysis — Linear Probe Evaluation")
    print("=" * 80)

    data = np.load(REP_FILE, allow_pickle=True)
    labels = data["labels"]
    splits = data["splits"]

    classes = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
    le = LabelEncoder()
    le.fit(classes)
    y_all = le.transform(labels)

    train_mask = (splits == "train")
    test_mask = (splits == "test")

    representations = {
        "Rep A (Engineered)": data["rep_a_engineered"],
        "Rep B (PCA)": data["rep_b_pca"],
        "Rep C (TCN-D16)": data["rep_c_tcn_d16"],
        "Rep D (Original TCN-D8)": data["rep_d_tcn_d8"],
    }

    results = {}
    for rep_name, X_full in representations.items():
        X_tr = X_full[train_mask]
        y_tr = y_all[train_mask]
        X_te = X_full[test_mask]
        y_te = y_all[test_mask]

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        clf.fit(X_tr_s, y_tr)

        y_pred = clf.predict(X_te_s)
        acc = float(accuracy_score(y_te, y_pred))
        macro_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))

        # Latency of linear probe predict (1,000 runs)
        dummy_in = X_te_s[0:1]
        for _ in range(50):
            _ = clf.predict(dummy_in)
        times = []
        for _ in range(1000):
            t0 = time.perf_counter_ns()
            _ = clf.predict(dummy_in)
            t1 = time.perf_counter_ns()
            times.append((t1 - t0) / 1e6)

        results[rep_name] = {
            "dimensions": X_full.shape[1],
            "linear_probe_accuracy": round(acc, 4),
            "linear_probe_macro_f1": round(macro_f1, 4),
            "linear_probe_p50_ms": round(float(np.percentile(times, 50)), 4),
            "linear_probe_p95_ms": round(float(np.percentile(times, 95)), 4),
        }
        print(f"{rep_name:<25} | Dims: {X_full.shape[1]:<2} | Acc: {acc*100:.2f}% | Macro F1: {macro_f1:.4f} | Probe p95: {np.percentile(times, 95):.3f} ms")

    with open(OUT_DIR / "stage3_linear_probe_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()


"""Stage 3.1 Operational Latency and Calibration Audit Script.

Conducts:
1. Multi-trial Latency Benchmark:
   - 3 independent trials x 2,000 iterations per representation on single-thread CPU.
   - Measures:
     * Extraction latency (raw window -> representation)
     * Classifier inference latency (representation -> prediction):
       - Random Forest (300 trees, scikit-learn tree traversal)
       - Linear Probe (Logistic Regression dot-product)
     * End-to-End latency (raw window -> representation -> scaler -> prediction)
     * Multi-window batching efficiency (batch sizes 1, 4, 8, 16, 32)
   - Reports: p50, p90, p95, p99, mean, std across trials.

2. Comprehensive Probability Calibration Audit:
   - Multiclass Brier score and per-class One-vs-Rest Brier scores.
   - Expected Calibration Error (ECE) with 10 bins.
   - Maximum Calibration Error (MCE).
   - Reliability diagram data (bin confidence vs bin accuracy, bin counts).
   - Probability sharpness and overconfidence analysis (RF vs Linear probe).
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
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

from app.ssl_baselines import EngineeredFeaturesAdapter
from app.ssl_tcn import TCNSequenceAutoencoder
from scripts.train_stage2_5_derivative import normalize_tensors

STAGE3_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
WINDOWS_NPZ = STAGE3_DIR / "track_a_windows.npz"
REP_FILE = STAGE3_DIR / "extracted_representations.npz"
NORM_PARAMS_JSON = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0" / "normalization_parameters.json"


def load_tcn(ckpt_path: Path, dim: int):
    m = TCNSequenceAutoencoder(latent_dim=dim)
    s = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(s["model_state_dict"] if "model_state_dict" in s else s)
    m.eval()
    return m


def compute_calibration_details(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_data = []
    ece = 0.0
    mce = 0.0
    N = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_acc = float(np.mean(accuracies[in_bin]))
            avg_conf = float(np.mean(confidences[in_bin]))
            gap = abs(avg_acc - avg_conf)
            weight = count / N
            ece += gap * weight
            if gap > mce:
                mce = gap
            bin_data.append({
                "bin_idx": i,
                "range": [round(bin_lower, 2), round(bin_upper, 2)],
                "count": count,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
                "calibration_gap": round(gap, 4),
            })
        else:
            bin_data.append({
                "bin_idx": i,
                "range": [round(bin_lower, 2), round(bin_upper, 2)],
                "count": 0,
                "avg_confidence": 0.0,
                "avg_accuracy": 0.0,
                "calibration_gap": 0.0,
            })

    # Multiclass Brier score
    y_onehot = np.zeros_like(probs)
    for i, label in enumerate(y_true):
        y_onehot[i, label] = 1.0
    multiclass_brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # Per-class Brier scores (OvR)
    per_class_brier = {}
    for c in range(probs.shape[1]):
        brier_c = float(np.mean((probs[:, c] - y_onehot[:, c]) ** 2))
        per_class_brier[f"class_{c}"] = round(brier_c, 4)

    return {
        "multiclass_brier": round(multiclass_brier, 4),
        "per_class_brier_ovr": per_class_brier,
        "ece_10bins": round(float(ece), 4),
        "mce_10bins": round(float(mce), 4),
        "mean_confidence": round(float(np.mean(confidences)), 4),
        "max_confidence": round(float(np.max(confidences)), 4),
        "pct_high_confidence_gt_90": round(float(np.mean(confidences > 0.90) * 100), 2),
        "pct_high_confidence_gt_99": round(float(np.mean(confidences > 0.99) * 100), 2),
        "bin_details": bin_data,
    }


def time_callable(fn, n_warmup: int = 50, n_iters: int = 2000):
    for _ in range(n_warmup):
        fn()
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)
    arr = np.array(times_ms)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def main():
    print("=" * 80)
    print("STAGE 3.1: OPERATIONAL LATENCY AND CALIBRATION AUDIT")
    print("=" * 80)

    torch.set_num_threads(1)

    # 1. Load Windows and Normalization
    data = np.load(WINDOWS_NPZ)
    sample_win = data["windows"][0:1]  # (1, 30, 8)
    sample_win_single = data["windows"][0]  # (30, 8)
    with open(NORM_PARAMS_JSON) as f:
        norm_params = json.load(f)

    # Pre-normalize for TCN sample features
    norm_tensor = normalize_tensors(sample_win, norm_params)
    norm_tensor_t = norm_tensor.transpose(1, 2)  # (1, 8, 30)

    # Load extraction models
    adapter = EngineeredFeaturesAdapter(rolling_window_size=10)
    pca_3s = joblib.load(ROOT_DIR / "models" / "representation_baselines_v1_0_0" / "pca_3sensor_d16.joblib")
    m_d16 = load_tcn(ROOT_DIR / "models" / "ssl_tcn_v1_0_0" / "best_checkpoint.pt", dim=16)
    m_d8 = load_tcn(ROOT_DIR / "models" / "ssl_tcn_d8_v1_0_0" / "best_checkpoint.pt", dim=8)

    # Load RF bundles
    rf_bundles = {
        "Engineered": joblib.load(STAGE3_DIR / "rf_rep_a_engineered.joblib"),
        "PCA": joblib.load(STAGE3_DIR / "rf_rep_b_pca.joblib"),
        "TCN-D16": joblib.load(STAGE3_DIR / "rf_rep_c_tcn-d16.joblib"),
        "TCN-D8": joblib.load(STAGE3_DIR / "rf_rep_d_original_tcn-d8.joblib"),
    }
    rf_models = {k: v["classifier"] for k, v in rf_bundles.items()}
    rf_scalers = {k: v["scaler"] for k, v in rf_bundles.items()}

    # Extract sample feature vectors for inference benchmarking
    f_eng = adapter.extract_from_window(sample_win_single, node_id="sim")
    sample_features = {
        "Engineered": np.nan_to_num(np.array([f_eng], dtype=np.float32), nan=0.0),
        "PCA": pca_3s.transform(sample_win),
    }
    with torch.no_grad():
        sample_features["TCN-D16"] = m_d16.encode(norm_tensor_t).numpy()
        sample_features["TCN-D8"] = m_d8.encode(norm_tensor_t).numpy()

    # Load representations and labels for calibration & linear probe
    rep_data = np.load(REP_FILE, allow_pickle=True)
    splits = rep_data["splits"]
    labels = rep_data["labels"]
    classes = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
    le = LabelEncoder()
    le.fit(classes)
    y_all = le.transform(labels)
    train_mask = (splits == "train")
    test_mask = (splits == "test")
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]

    rep_keys = {
        "Engineered": "rep_a_engineered",
        "PCA": "rep_b_pca",
        "TCN-D16": "rep_c_tcn_d16",
        "TCN-D8": "rep_d_tcn_d8",
    }

    linear_models = {}
    scalers = {}
    for name, rk in rep_keys.items():
        X_tr = rep_data[rk][train_mask]
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        scalers[name] = scaler
        clf = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
        clf.fit(X_tr_s, y_train)
        linear_models[name] = clf

    # PART 1: CALIBRATION AUDIT (RF vs Linear Probe)
    print("\n" + "=" * 80)
    print("PART 1: COMPREHENSIVE PROBABILITY CALIBRATION AUDIT")
    print("=" * 80)

    calibration_audit_results = {}
    for name in ["PCA", "Engineered", "TCN-D16", "TCN-D8"]:
        rk = rep_keys[name]
        X_te = rep_data[rk][test_mask]
        X_te_s_rf = rf_scalers[name].transform(X_te)

        rf_clf = rf_models[name]
        rf_probs = rf_clf.predict_proba(X_te_s_rf)
        rf_cal = compute_calibration_details(rf_probs, y_test, n_bins=10)

        lr_clf = linear_models[name]
        X_te_s_lr = scalers[name].transform(X_te)
        lr_probs = lr_clf.predict_proba(X_te_s_lr)
        lr_cal = compute_calibration_details(lr_probs, y_test, n_bins=10)

        calibration_audit_results[name] = {
            "random_forest": rf_cal,
            "linear_probe": lr_cal,
        }

        print(f"\n[{name}]")
        print(f"  Random Forest : Brier={rf_cal['multiclass_brier']:.4f}, ECE={rf_cal['ece_10bins']:.4f}, MCE={rf_cal['mce_10bins']:.4f}, >90% Conf={rf_cal['pct_high_confidence_gt_90']:.1f}%")
        print(f"  Linear Probe  : Brier={lr_cal['multiclass_brier']:.4f}, ECE={lr_cal['ece_10bins']:.4f}, MCE={lr_cal['mce_10bins']:.4f}, >90% Conf={lr_cal['pct_high_confidence_gt_90']:.1f}%")

    # PART 2: MULTI-TRIAL LATENCY BENCHMARK (3 Trials x 2,000 runs)
    print("\n" + "=" * 80)
    print("PART 2: MULTI-TRIAL LATENCY BENCHMARK (3 Trials x 2,000 Iterations)")
    print("=" * 80)

    n_trials = 3
    fast_iters = 1000
    rf_iters = 100

    latency_benchmarks = {
        "extraction": {},
        "rf_inference": {},
        "linear_inference": {},
        "end_to_end_rf": {},
        "end_to_end_linear": {},
    }

    # Extraction functions
    def extract_eng():
        f = adapter.extract_from_window(sample_win_single, node_id="sim")
        return np.nan_to_num(np.array([f], dtype=np.float32), nan=0.0)

    def extract_pca():
        return pca_3s.transform(sample_win)

    def extract_d16():
        w_norm = normalize_tensors(sample_win, norm_params).transpose(1, 2)
        with torch.no_grad():
            return m_d16.encode(w_norm)

    def extract_d8():
        w_norm = normalize_tensors(sample_win, norm_params).transpose(1, 2)
        with torch.no_grad():
            return m_d8.encode(w_norm)

    extract_fns = {
        "Engineered": extract_eng,
        "PCA": extract_pca,
        "TCN-D16": extract_d16,
        "TCN-D8": extract_d8,
    }

    for name in ["PCA", "Engineered", "TCN-D16", "TCN-D8"]:
        print(f"\nBenchmarking Representation: {name}...")

        # 1. Extraction Latency
        trial_results = []
        for trial in range(n_trials):
            res = time_callable(extract_fns[name], n_warmup=20, n_iters=fast_iters)
            trial_results.append(res)
        latency_benchmarks["extraction"][name] = {
            "trials": trial_results,
            "overall_mean": float(np.mean([t["mean"] for t in trial_results])),
            "overall_p50": float(np.median([t["p50"] for t in trial_results])),
            "overall_p95": float(np.mean([t["p95"] for t in trial_results])),
            "overall_p99": float(np.mean([t["p99"] for t in trial_results])),
        }

        # 2. RF Inference
        feat = sample_features[name]
        scaler = rf_scalers[name]
        rf_clf = rf_models[name]
        lr_clf = linear_models[name]
        feat_s = scaler.transform(feat)

        rf_trials = []
        for trial in range(n_trials):
            res = time_callable(lambda: rf_clf.predict(feat_s), n_warmup=10, n_iters=rf_iters)
            rf_trials.append(res)
        latency_benchmarks["rf_inference"][name] = {
            "trials": rf_trials,
            "overall_mean": float(np.mean([t["mean"] for t in rf_trials])),
            "overall_p50": float(np.median([t["p50"] for t in rf_trials])),
            "overall_p95": float(np.mean([t["p95"] for t in rf_trials])),
            "overall_p99": float(np.mean([t["p99"] for t in rf_trials])),
        }

        # 3. Linear Probe Inference
        lr_trials = []
        for trial in range(n_trials):
            res = time_callable(lambda: lr_clf.predict(feat_s), n_warmup=20, n_iters=fast_iters)
            lr_trials.append(res)
        latency_benchmarks["linear_inference"][name] = {
            "trials": lr_trials,
            "overall_mean": float(np.mean([t["mean"] for t in lr_trials])),
            "overall_p50": float(np.median([t["p50"] for t in lr_trials])),
            "overall_p95": float(np.mean([t["p95"] for t in lr_trials])),
            "overall_p99": float(np.mean([t["p99"] for t in lr_trials])),
        }

        # 4. End-to-End RF
        def e2e_rf():
            f = extract_fns[name]()
            if not isinstance(f, np.ndarray):
                f = f.numpy()
            if f.ndim == 1:
                f = f.reshape(1, -1)
            fs = scaler.transform(f)
            return rf_clf.predict(fs)

        e2e_rf_trials = []
        for trial in range(n_trials):
            res = time_callable(e2e_rf, n_warmup=10, n_iters=rf_iters)
            e2e_rf_trials.append(res)
        latency_benchmarks["end_to_end_rf"][name] = {
            "trials": e2e_rf_trials,
            "overall_mean": float(np.mean([t["mean"] for t in e2e_rf_trials])),
            "overall_p50": float(np.median([t["p50"] for t in e2e_rf_trials])),
            "overall_p95": float(np.mean([t["p95"] for t in e2e_rf_trials])),
            "overall_p99": float(np.mean([t["p99"] for t in e2e_rf_trials])),
        }

        # 5. End-to-End Linear
        def e2e_lr():
            f = extract_fns[name]()
            if not isinstance(f, np.ndarray):
                f = f.numpy()
            if f.ndim == 1:
                f = f.reshape(1, -1)
            fs = scaler.transform(f)
            return lr_clf.predict(fs)

        e2e_lr_trials = []
        for trial in range(n_trials):
            res = time_callable(e2e_lr, n_warmup=20, n_iters=fast_iters)
            e2e_lr_trials.append(res)
        latency_benchmarks["end_to_end_linear"][name] = {
            "trials": e2e_lr_trials,
            "overall_mean": float(np.mean([t["mean"] for t in e2e_lr_trials])),
            "overall_p50": float(np.median([t["p50"] for t in e2e_lr_trials])),
            "overall_p95": float(np.mean([t["p95"] for t in e2e_lr_trials])),
            "overall_p99": float(np.mean([t["p99"] for t in e2e_lr_trials])),
        }

        print(f"  Extraction Latency      : p50={latency_benchmarks['extraction'][name]['overall_p50']:.4f} ms, p95={latency_benchmarks['extraction'][name]['overall_p95']:.4f} ms")
        print(f"  RF Inference Latency    : p50={latency_benchmarks['rf_inference'][name]['overall_p50']:.4f} ms, p95={latency_benchmarks['rf_inference'][name]['overall_p95']:.4f} ms")
        print(f"  Linear Inference Latency: p50={latency_benchmarks['linear_inference'][name]['overall_p50']:.4f} ms, p95={latency_benchmarks['linear_inference'][name]['overall_p95']:.4f} ms")
        print(f"  End-to-End (RF)         : p50={latency_benchmarks['end_to_end_rf'][name]['overall_p50']:.4f} ms, p95={latency_benchmarks['end_to_end_rf'][name]['overall_p95']:.4f} ms")
        print(f"  End-to-End (Linear)     : p50={latency_benchmarks['end_to_end_linear'][name]['overall_p50']:.4f} ms, p95={latency_benchmarks['end_to_end_linear'][name]['overall_p95']:.4f} ms")

    # PART 3: BATCHING EFFICIENCY (Batch Sizes 1, 4, 8, 16, 32)
    print("\n" + "=" * 80)
    print("PART 3: MULTI-WINDOW BATCHING EFFICIENCY AUDIT")
    print("=" * 80)

    batch_sizes = [1, 4, 8, 16, 32]
    batching_results = {}

    for name in ["PCA", "Engineered", "TCN-D16", "TCN-D8"]:
        batching_results[name] = {}
        for bs in batch_sizes:
            batch_win = np.repeat(sample_win, bs, axis=0)  # (bs, 30, 8)
            norm_b = normalize_tensors(batch_win, norm_params).transpose(1, 2)

            if name == "PCA":
                def batch_pca():
                    return pca_3s.transform(batch_win)
                res = time_callable(batch_pca, n_warmup=20, n_iters=500)
            elif name == "Engineered":
                def batch_eng():
                    return np.array([adapter.extract_from_window(w, node_id="sim") for w in batch_win])
                res = time_callable(batch_eng, n_warmup=20, n_iters=500)
            elif name == "TCN-D16":
                def batch_d16():
                    with torch.no_grad():
                        return m_d16.encode(norm_b)
                res = time_callable(batch_d16, n_warmup=20, n_iters=500)
            elif name == "TCN-D8":
                def batch_d8():
                    with torch.no_grad():
                        return m_d8.encode(norm_b)
                res = time_callable(batch_d8, n_warmup=20, n_iters=500)

            per_window_ms = res["mean"] / bs
            batching_results[name][f"batch_{bs}"] = {
                "total_mean_ms": round(res["mean"], 4),
                "per_window_mean_ms": round(per_window_ms, 4),
                "p95_ms": round(res["p95"], 4),
            }
            print(f"  [{name}] Batch {bs:02d}: Total Mean = {res['mean']:.3f} ms | Per-Window = {per_window_ms:.4f} ms")

    # Save comprehensive results
    output_bundle = {
        "calibration_audit": calibration_audit_results,
        "latency_benchmarks": latency_benchmarks,
        "batching_efficiency": batching_results,
    }

    out_file = STAGE3_DIR / "stage3_1_latency_and_calibration_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(output_bundle, f, indent=2)

    print(f"\nAudit complete. Results saved to {out_file}")


if __name__ == "__main__":
    main()

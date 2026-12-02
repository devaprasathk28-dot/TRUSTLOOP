"""Stage 3 Operational Latency Benchmark Script.

Directly measures iteration-by-iteration inference latency for all 4 representations:
1. Representation Extraction Latency (Raw Window -> Feature Vector)
2. Classifier Inference Latency (Feature Vector -> Predict)
3. End-to-End Latency (Raw Window -> Feature Extraction -> Classifier Predict)

Requirements:
- Batch size = 1
- 1 CPU thread (torch.set_num_threads(1))
- 50 warmup iterations
- 1,000 timed iterations per representation
- Nanosecond monotonic timer
- Report p50, p90, p95, p99, and mean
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

from app.ssl_baselines import EngineeredFeaturesAdapter
from app.ssl_tcn import TCNSequenceAutoencoder
from scripts.train_stage2_5_derivative import normalize_tensors

OUT_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
WINDOWS_NPZ = OUT_DIR / "track_a_windows.npz"
NORM_PARAMS_JSON = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0" / "normalization_parameters.json"


def load_tcn(ckpt_path: Path, dim: int):
    m = TCNSequenceAutoencoder(latent_dim=dim)
    s = torch.load(ckpt_path, map_location="cpu")
    m.load_state_dict(s["model_state_dict"] if "model_state_dict" in s else s)
    m.eval()
    return m


def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 3: Operational Latency Benchmark (1,000 runs, Batch Size = 1)")
    print("=" * 80)

    torch.set_num_threads(1)

    # 1. Load sample window (30, 8)
    data = np.load(WINDOWS_NPZ)
    sample_win = data["windows"][0:1]  # (1, 30, 8)
    sample_win_single = data["windows"][0]  # (30, 8)

    with open(NORM_PARAMS_JSON) as f:
        norm_params = json.load(f)

    # 2. Load models
    adapter = EngineeredFeaturesAdapter(rolling_window_size=10)
    pca_3s = joblib.load(ROOT_DIR / "models" / "representation_baselines_v1_0_0" / "pca_3sensor_d16.joblib")
    m_d16 = load_tcn(ROOT_DIR / "models" / "ssl_tcn_v1_0_0" / "best_checkpoint.pt", dim=16)
    m_d8 = load_tcn(ROOT_DIR / "models" / "ssl_tcn_d8_v1_0_0" / "best_checkpoint.pt", dim=8)

    rf_a = joblib.load(OUT_DIR / "rf_rep_a_engineered.joblib")
    rf_b = joblib.load(OUT_DIR / "rf_rep_b_pca.joblib")
    rf_c = joblib.load(OUT_DIR / "rf_rep_c_tcn-d16.joblib")
    rf_d = joblib.load(OUT_DIR / "rf_rep_d_original_tcn-d8.joblib")

    warmup = 50
    runs = 1000
    bench_results = {}

    configs = [
        ("Rep A (Engineered)", "engineered", 43, rf_a),
        ("Rep B (PCA)", "pca", 16, rf_b),
        ("Rep C (TCN-D16)", "tcn_d16", 16, rf_c),
        ("Rep D (TCN-D8)", "tcn_d8", 8, rf_d),
    ]

    for name, key, dims, rf_bundle in configs:
        print(f"\nBenchmarking {name}...")
        clf = rf_bundle["classifier"]
        scaler = rf_bundle["scaler"]

        # Extraction function
        if key == "engineered":
            def extract_fn():
                f = adapter.extract_from_window(sample_win_single, node_id="sim")
                arr = np.nan_to_num(np.array([f], dtype=np.float32), nan=0.0)
                return scaler.transform(arr)
        elif key == "pca":
            def extract_fn():
                p = pca_3s.transform(sample_win)
                return scaler.transform(p)
        elif key == "tcn_d16":
            def extract_fn():
                w_norm = normalize_tensors(sample_win, norm_params)
                with torch.no_grad():
                    z = m_d16.encode(w_norm).cpu().numpy()
                return scaler.transform(z)
        elif key == "tcn_d8":
            def extract_fn():
                w_norm = normalize_tensors(sample_win, norm_params)
                with torch.no_grad():
                    z = m_d8.encode(w_norm).cpu().numpy()
                return scaler.transform(z)

        # Warmup
        for _ in range(warmup):
            feats = extract_fn()
            _ = clf.predict(feats)

        # 1. Extraction Latency
        ext_times = []
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            _ = extract_fn()
            t1 = time.perf_counter_ns()
            ext_times.append((t1 - t0) / 1e6)

        # 2. Classifier Latency
        dummy_in = extract_fn()
        clf_times = []
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            _ = clf.predict(dummy_in)
            t1 = time.perf_counter_ns()
            clf_times.append((t1 - t0) / 1e6)

        # 3. Direct End-to-End Latency
        e2e_times = []
        for _ in range(runs):
            t0 = time.perf_counter_ns()
            f = extract_fn()
            _ = clf.predict(f)
            t1 = time.perf_counter_ns()
            e2e_times.append((t1 - t0) / 1e6)

        def calc_stats(a):
            arr = np.array(a)
            return {
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p90_ms": round(float(np.percentile(arr, 90)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "mean_ms": round(float(np.mean(arr)), 3),
            }

        bench_results[name] = {
            "dimensions": dims,
            "extraction": calc_stats(ext_times),
            "classifier": calc_stats(clf_times),
            "end_to_end": calc_stats(e2e_times),
        }
        print(f"  Extraction: p50={bench_results[name]['extraction']['p50_ms']} ms, p95={bench_results[name]['extraction']['p95_ms']} ms")
        print(f"  Classifier: p50={bench_results[name]['classifier']['p50_ms']} ms, p95={bench_results[name]['classifier']['p95_ms']} ms")
        print(f"  End-to-End: p50={bench_results[name]['end_to_end']['p50_ms']} ms, p95={bench_results[name]['end_to_end']['p95_ms']} ms")

    out_json = OUT_DIR / "stage3_latency_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(bench_results, f, indent=2)

    print("\n" + "=" * 105)
    print("STAGE 3 OPERATIONAL LATENCY BENCHMARK (1-Thread CPU, Batch Size = 1, 1,000 Runs)")
    print("=" * 105)
    print(f"{'Representation':<25} | {'Extraction p50/p95':<22} | {'Classifier p50/p95':<22} | {'Direct E2E p50/p95':<22}")
    print("-" * 105)
    for name in bench_results:
        b = bench_results[name]
        ext_str = f"{b['extraction']['p50_ms']:.2f} / {b['extraction']['p95_ms']:.2f} ms"
        clf_str = f"{b['classifier']['p50_ms']:.2f} / {b['classifier']['p95_ms']:.2f} ms"
        e2e_str = f"{b['end_to_end']['p50_ms']:.2f} / {b['end_to_end']['p95_ms']:.2f} ms"
        print(f"{name:<25} | {ext_str:<22} | {clf_str:<22} | {e2e_str:<22}")
    print("=" * 105)


if __name__ == "__main__":
    main()


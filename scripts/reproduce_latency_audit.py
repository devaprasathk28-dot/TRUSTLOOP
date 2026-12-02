"""Stage 2.5.1 Latency Benchmark and Reproducibility Script.

Measures inference latency for:
1. Reference TCN-D16
2. Original TCN-D8
3. Balanced TCN-D8
4. Derivative-Head TCN-D8

Measures separate stages:
- Preprocessing
- Encoder-only
- Decoder-only
- Full Autoencoder

Evaluates across:
- Fixed 1 thread (single-thread real-time inference)
- Multi-thread (4 threads and 8 threads) to explain historical measurements.
"""

import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from app.ssl_tcn import TCNSequenceAutoencoder
from scripts.train_stage2_5_derivative import DualHeadTCNSequenceAutoencoder, normalize_tensors

def load_models():
    def load_orig(path, dim=8):
        m = TCNSequenceAutoencoder(latent_dim=dim)
        s = torch.load(path, map_location="cpu")
        m.load_state_dict(s["model_state_dict"] if "model_state_dict" in s else s)
        m.eval()
        return m

    m_d16 = load_orig("models/ssl_tcn_v1_0_0/best_checkpoint.pt", dim=16)
    m_orig = load_orig("models/ssl_tcn_d8_v1_0_0/best_checkpoint.pt", dim=8)
    m_bal = load_orig("models/ssl_tcn_d8_balanced_v1_0_0/best_checkpoint.pt", dim=8)
    
    m_deriv = DualHeadTCNSequenceAutoencoder(latent_dim=8)
    s_deriv = torch.load("models/ssl_tcn_d8_derivative_v1_0_0/best_checkpoint.pt", map_location="cpu")
    m_deriv.load_state_dict(s_deriv["model_state_dict"] if "model_state_dict" in s_deriv else s_deriv)
    m_deriv.eval()

    return {
        "Reference D16": (m_d16, False, 16),
        "Original D8": (m_orig, False, 8),
        "Balanced D8": (m_bal, False, 8),
        "Derivative D8": (m_deriv, True, 8),
    }

def benchmark_pipeline(models, raw_sample, norm_params, runs=1000, warmup=50):
    std_c = norm_params["global_temperature"]["std_c"]
    mean_c = norm_params["global_temperature"]["mean_c"]

    # 1. Preprocessing Benchmark (1-thread)
    torch.set_num_threads(1)
    for _ in range(warmup):
        _ = normalize_tensors(raw_sample, norm_params)
    
    pre_times = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        normed = normalize_tensors(raw_sample, norm_params)
        t1 = time.perf_counter_ns()
        pre_times.append((t1 - t0) / 1e6)
    
    sample_tensor = normalize_tensors(raw_sample, norm_params)

    bench_results = {
        "preprocessing": {
            "p50_ms": round(float(np.percentile(pre_times, 50)), 4),
            "p90_ms": round(float(np.percentile(pre_times, 90)), 4),
            "p95_ms": round(float(np.percentile(pre_times, 95)), 4),
            "p99_ms": round(float(np.percentile(pre_times, 99)), 4),
            "mean_ms": round(float(np.mean(pre_times)), 4),
        },
        "models": {},
    }

    thread_configs = [1, 4, 8]

    for model_name, (model, is_dual, lat_dim) in models.items():
        bench_results["models"][model_name] = {}
        for num_threads in thread_configs:
            torch.set_num_threads(num_threads)
            
            # Warmup
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(sample_tensor)
                    _ = model.encode(sample_tensor)

            # Encoder-only
            enc_times = []
            for _ in range(runs):
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    z = model.encode(sample_tensor)
                t1 = time.perf_counter_ns()
                enc_times.append((t1 - t0) / 1e6)

            # Decoder-only
            dec_times = []
            dummy_z = torch.randn(1, lat_dim)
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model.decoder(dummy_z)
            for _ in range(runs):
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    _ = model.decoder(dummy_z)
                t1 = time.perf_counter_ns()
                dec_times.append((t1 - t0) / 1e6)

            # Full autoencoder
            full_times = []
            with torch.no_grad():
                for _ in range(warmup):
                    _ = model(sample_tensor)
            for _ in range(runs):
                t0 = time.perf_counter_ns()
                with torch.no_grad():
                    _ = model(sample_tensor)
                t1 = time.perf_counter_ns()
                full_times.append((t1 - t0) / 1e6)

            bench_results["models"][model_name][f"{num_threads}_thread"] = {
                "encoder_only": {
                    "p50_ms": round(float(np.percentile(enc_times, 50)), 4),
                    "p90_ms": round(float(np.percentile(enc_times, 90)), 4),
                    "p95_ms": round(float(np.percentile(enc_times, 95)), 4),
                    "p99_ms": round(float(np.percentile(enc_times, 99)), 4),
                    "mean_ms": round(float(np.mean(enc_times)), 4),
                },
                "decoder_only": {
                    "p50_ms": round(float(np.percentile(dec_times, 50)), 4),
                    "p90_ms": round(float(np.percentile(dec_times, 90)), 4),
                    "p95_ms": round(float(np.percentile(dec_times, 95)), 4),
                    "p99_ms": round(float(np.percentile(dec_times, 99)), 4),
                    "mean_ms": round(float(np.mean(dec_times)), 4),
                },
                "full_autoencoder": {
                    "p50_ms": round(float(np.percentile(full_times, 50)), 4),
                    "p90_ms": round(float(np.percentile(full_times, 90)), 4),
                    "p95_ms": round(float(np.percentile(full_times, 95)), 4),
                    "p99_ms": round(float(np.percentile(full_times, 99)), 4),
                    "mean_ms": round(float(np.mean(full_times)), 4),
                },
            }

    return bench_results

def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 2.5.1 Latency Benchmark & Reproducibility Audit")
    print("=" * 80)

    processed_dir = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
    with open(processed_dir / "normalization_parameters.json") as f:
        norm_params = json.load(f)

    comb = np.load(processed_dir / "windows_combined.npz")
    val_raw = comb["X"][comb["val_mask"]]
    sample_raw = val_raw[:1] # (1, 30, 8)

    models = load_models()
    print("Loaded all 4 models successfully.")
    print("Running 1,000 iterations per component (warmup=50)...")

    results = benchmark_pipeline(models, sample_raw, norm_params, runs=1000, warmup=50)

    out_file = ROOT_DIR / "evaluation" / "stage2_5_1_latency_benchmark.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 95)
    print("LATENCY BENCHMARK RESULTS (1-THREAD, BATCH SIZE = 1, 1,000 RUNS)")
    print("=" * 95)
    print(f"{'Component / Model':<30} | {'p50 (ms)':<10} | {'p90 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'Mean (ms)':<10}")
    print("-" * 95)
    
    p = results["preprocessing"]
    print(f"{'Preprocessing (Raw -> Tensor)':<30} | {p['p50_ms']:<10.3f} | {p['p90_ms']:<10.3f} | {p['p95_ms']:<10.3f} | {p['p99_ms']:<10.3f} | {p['mean_ms']:<10.3f}")
    
    for m_name in results["models"]:
        m_1t = results["models"][m_name]["1_thread"]
        enc = m_1t["encoder_only"]
        dec = m_1t["decoder_only"]
        full = m_1t["full_autoencoder"]
        print(f"{m_name + ' [Encoder]':<30} | {enc['p50_ms']:<10.3f} | {enc['p90_ms']:<10.3f} | {enc['p95_ms']:<10.3f} | {enc['p99_ms']:<10.3f} | {enc['mean_ms']:<10.3f}")
        print(f"{m_name + ' [Decoder]':<30} | {dec['p50_ms']:<10.3f} | {dec['p90_ms']:<10.3f} | {dec['p95_ms']:<10.3f} | {dec['p99_ms']:<10.3f} | {dec['mean_ms']:<10.3f}")
        print(f"{m_name + ' [Full AE]':<30} | {full['p50_ms']:<10.3f} | {full['p90_ms']:<10.3f} | {full['p95_ms']:<10.3f} | {full['p99_ms']:<10.3f} | {full['mean_ms']:<10.3f}")
        print("-" * 95)

    print("\nMULTI-THREAD COMPARISON (Full Autoencoder p50 / p95 in ms):")
    print(f"{'Model':<20} | {'1 Thread (p50/p95)':<22} | {'4 Threads (p50/p95)':<22} | {'8 Threads (p50/p95)':<22}")
    print("-" * 90)
    for m_name in results["models"]:
        m_res = results["models"][m_name]
        t1 = f"{m_res['1_thread']['full_autoencoder']['p50_ms']:.2f} / {m_res['1_thread']['full_autoencoder']['p95_ms']:.2f}"
        t4 = f"{m_res['4_thread']['full_autoencoder']['p50_ms']:.2f} / {m_res['4_thread']['full_autoencoder']['p95_ms']:.2f}"
        t8 = f"{m_res['8_thread']['full_autoencoder']['p50_ms']:.2f} / {m_res['8_thread']['full_autoencoder']['p95_ms']:.2f}"
        print(f"{m_name:<20} | {t1:<22} | {t4:<22} | {t8:<22}")

if __name__ == '__main__':
    main()


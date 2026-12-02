"""Stage 2.5.2 Operational Latency Verification Script.

Executes direct end-to-end latency measurement for TRUSTLOOP Stage 2.5.2.
Measures:
1. Raw input to normalized tensor preprocessing
2. Encoder-only inference
3. Decoder-only inference
4. Full autoencoder inference
5. Complete preprocessing + encoder pipeline (TIMED DIRECTLY ITERATION BY ITERATION)

Requirements:
- Batch size = 1
- One CPU thread (torch.set_num_threads(1))
- 50 warmup iterations
- 2,000 measured iterations per run
- Repeated across 3 independent trial runs to evaluate run-to-run stability
- Nanosecond monotonic timer (time.perf_counter_ns)
- Tracks CPU utilization and competing process activity
"""

import json
import os
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import psutil
import torch
from scripts.train_stage2_5_derivative import (
    DualHeadTCNSequenceAutoencoder,
    normalize_tensors,
)

DERIV_CHECKPOINT = ROOT_DIR / "models" / "ssl_tcn_d8_derivative_v1_0_0" / "best_checkpoint.pt"
OUTPUT_JSON = ROOT_DIR / "evaluation" / "stage2_5_2_operational_latency.json"


def load_model() -> DualHeadTCNSequenceAutoencoder:
    model = DualHeadTCNSequenceAutoencoder(latent_dim=8)
    state = torch.load(DERIV_CHECKPOINT, map_location="cpu")
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.eval()
    return model


def run_benchmark_trial(
    model: DualHeadTCNSequenceAutoencoder,
    raw_window_np: np.ndarray,
    norm_params: dict,
    trial_id: int,
    iterations: int = 2000,
    warmup: int = 50,
) -> dict:
    torch.set_num_threads(1)
    
    cpu_before = psutil.cpu_percent(interval=0.2)
    process = psutil.Process(os.getpid())
    proc_cpu_before = process.cpu_percent()

    # Pre-create normalized tensor for isolated encoder / decoder / full passes
    normed_tensor = normalize_tensors(raw_window_np, norm_params)
    dummy_z = torch.randn(1, 8)

    # -------------------------------------------------------------
    # 0. Warmup (all branches)
    # -------------------------------------------------------------
    with torch.no_grad():
        for _ in range(warmup):
            _ = normalize_tensors(raw_window_np, norm_params)
            _ = model.encode(normed_tensor)
            _ = model.decoder(dummy_z)
            _ = model(normed_tensor)
            # Full pipeline warmup
            w = normalize_tensors(raw_window_np, norm_params)
            _ = model.encode(w)

    # -------------------------------------------------------------
    # 1. Preprocessing Only (Raw Numpy -> Normalized Torch Tensor)
    # -------------------------------------------------------------
    prep_times = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        _ = normalize_tensors(raw_window_np, norm_params)
        t1 = time.perf_counter_ns()
        prep_times.append((t1 - t0) / 1e6)

    # -------------------------------------------------------------
    # 2. Encoder-Only Inference (Normalized Tensor -> 8D Latent z)
    # -------------------------------------------------------------
    enc_times = []
    with torch.no_grad():
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            _ = model.encode(normed_tensor)
            t1 = time.perf_counter_ns()
            enc_times.append((t1 - t0) / 1e6)

    # -------------------------------------------------------------
    # 3. Decoder-Only Inference (8D Latent z -> Dual Output Heads)
    # -------------------------------------------------------------
    dec_times = []
    with torch.no_grad():
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            _ = model.decoder(dummy_z)
            t1 = time.perf_counter_ns()
            dec_times.append((t1 - t0) / 1e6)

    # -------------------------------------------------------------
    # 4. Full Autoencoder (Normalized Tensor -> Heads + Latent)
    # -------------------------------------------------------------
    full_times = []
    with torch.no_grad():
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            _ = model(normed_tensor)
            t1 = time.perf_counter_ns()
            full_times.append((t1 - t0) / 1e6)

    # -------------------------------------------------------------
    # 5. Complete Direct Pipeline (Raw Numpy -> Preprocessing -> Encoder z)
    # DIRECT ITERATION-BY-ITERATION MEASUREMENT
    # -------------------------------------------------------------
    pipeline_times = []
    with torch.no_grad():
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            w_norm = normalize_tensors(raw_window_np, norm_params)
            _ = model.encode(w_norm)
            t1 = time.perf_counter_ns()
            pipeline_times.append((t1 - t0) / 1e6)

    cpu_after = psutil.cpu_percent(interval=0.2)

    def calc_stats(arr: list[float]) -> dict:
        a = np.array(arr)
        return {
            "p50_ms": round(float(np.percentile(a, 50)), 4),
            "p90_ms": round(float(np.percentile(a, 90)), 4),
            "p95_ms": round(float(np.percentile(a, 95)), 4),
            "p99_ms": round(float(np.percentile(a, 99)), 4),
            "mean_ms": round(float(np.mean(a)), 4),
            "min_ms": round(float(np.min(a)), 4),
            "max_ms": round(float(np.max(a)), 4),
            "std_ms": round(float(np.std(a)), 4),
        }

    return {
        "trial_id": trial_id,
        "iterations": iterations,
        "warmup": warmup,
        "cpu_utilization_start_pct": cpu_before,
        "cpu_utilization_end_pct": cpu_after,
        "metrics": {
            "preprocessing": calc_stats(prep_times),
            "encoder_only": calc_stats(enc_times),
            "decoder_only": calc_stats(dec_times),
            "full_autoencoder": calc_stats(full_times),
            "direct_pipeline_prep_plus_encoder": calc_stats(pipeline_times),
        },
    }


def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 2.5.2: Direct Operational Latency Verification")
    print("=" * 80)

    processed_dir = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
    with open(processed_dir / "normalization_parameters.json") as f:
        norm_params = json.load(f)

    comb = np.load(processed_dir / "windows_combined.npz")
    val_raw = comb["X"][comb["val_mask"]]
    sample_raw = val_raw[:1] # (1, 30, 8)

    model = load_model()
    print(f"Loaded Derivative Model: {model.count_parameters():,} parameters")
    print(f"Executing 3 independent trial runs of 2,000 iterations each (1 thread, batch=1)...")

    trials = []
    for t_id in range(1, 4):
        print(f"\nRunning Trial {t_id}/3 (2,000 iterations + 50 warmup)...")
        res = run_benchmark_trial(model, sample_raw, norm_params, trial_id=t_id, iterations=2000, warmup=50)
        trials.append(res)
        p = res["metrics"]["direct_pipeline_prep_plus_encoder"]
        e = res["metrics"]["encoder_only"]
        f = res["metrics"]["full_autoencoder"]
        print(f"  Trial {t_id} Direct Pipeline (Prep+Enc): p50={p['p50_ms']:.3f} ms, p95={p['p95_ms']:.3f} ms, Mean={p['mean_ms']:.3f} ms")
        print(f"  Trial {t_id} Encoder-Only:               p50={e['p50_ms']:.3f} ms, p95={e['p95_ms']:.3f} ms, Mean={e['mean_ms']:.3f} ms")
        print(f"  Trial {t_id} Full Autoencoder:           p50={f['p50_ms']:.3f} ms, p95={f['p95_ms']:.3f} ms, Mean={f['mean_ms']:.3f} ms")

    # Aggregate across trials
    agg = {}
    metric_keys = ["preprocessing", "encoder_only", "decoder_only", "full_autoencoder", "direct_pipeline_prep_plus_encoder"]
    for k in metric_keys:
        p50s = [t["metrics"][k]["p50_ms"] for t in trials]
        p90s = [t["metrics"][k]["p90_ms"] for t in trials]
        p95s = [t["metrics"][k]["p95_ms"] for t in trials]
        p99s = [t["metrics"][k]["p99_ms"] for t in trials]
        means = [t["metrics"][k]["mean_ms"] for t in trials]
        agg[k] = {
            "p50_ms_mean": round(float(np.mean(p50s)), 4),
            "p90_ms_mean": round(float(np.mean(p90s)), 4),
            "p95_ms_mean": round(float(np.mean(p95s)), 4),
            "p99_ms_mean": round(float(np.mean(p99s)), 4),
            "mean_ms_mean": round(float(np.mean(means)), 4),
            "trial_p95_values": p95s,
            "max_p95_ms": round(float(np.max(p95s)), 4),
        }

    # Operational Gates Evaluation
    gate_a_passed = agg["direct_pipeline_prep_plus_encoder"]["max_p95_ms"] <= 5.0
    gate_b_passed = agg["full_autoencoder"]["max_p95_ms"] <= 5.0 # Or evaluated against its separate standard

    final_payload = {
        "stage": "2.5.2",
        "model": "ssl_tcn_d8_derivative_v1_0_0",
        "parameters": model.count_parameters(),
        "hardware": {
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "cpu_count_physical": psutil.cpu_count(logical=False),
            "thread_count_pinned": 1,
            "batch_size": 1,
        },
        "gates": {
            "gate_a_representation_inference": {
                "name": "Gate A: Representation Inference (Preprocessing + Encoder)",
                "target_ms": 5.0,
                "measured_p95_ms": agg["direct_pipeline_prep_plus_encoder"]["max_p95_ms"],
                "passed": gate_a_passed,
                "scope": "Required for downstream Stage 3 representation learning",
            },
            "gate_b_full_reconstruction_inference": {
                "name": "Gate B: Full Reconstruction Inference (Autoencoder)",
                "target_ms": 5.0,
                "measured_p95_ms": agg["full_autoencoder"]["max_p95_ms"],
                "passed": gate_b_passed,
                "scope": "Required only for full live sequence reconstruction diagnostics",
            },
        },
        "trials": trials,
        "aggregate": agg,
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(final_payload, f, indent=2)

    print("\n" + "=" * 105)
    print("STAGE 2.5.2 DIRECT BENCHMARK SUMMARY (1 Thread, Batch Size = 1, 3 Trials x 2,000 Runs)")
    print("=" * 105)
    print(f"{'Operation / Boundary':<40} | {'p50 (ms)':<10} | {'p90 (ms)':<10} | {'p95 (ms)':<10} | {'p99 (ms)':<10} | {'Mean (ms)':<10}")
    print("-" * 105)
    for k in metric_keys:
        a = agg[k]
        print(f"{k:<40} | {a['p50_ms_mean']:<10.3f} | {a['p90_ms_mean']:<10.3f} | {a['p95_ms_mean']:<10.3f} | {a['p99_ms_mean']:<10.3f} | {a['mean_ms_mean']:<10.3f}")
    print("-" * 105)

    print(f"\nGATE A (Representation: Preprocessing + Encoder p95 <= 5.0 ms): {'PASSED' if gate_a_passed else 'FAILED'} (Measured Max p95: {agg['direct_pipeline_prep_plus_encoder']['max_p95_ms']} ms)")
    print(f"GATE B (Reconstruction: Full Autoencoder p95 <= 5.0 ms):         {'PASSED' if gate_b_passed else 'FAILED'} (Measured Max p95: {agg['full_autoencoder']['max_p95_ms']} ms)")


if __name__ == '__main__':
    main()


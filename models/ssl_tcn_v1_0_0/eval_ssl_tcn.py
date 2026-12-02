"""TRUSTLOOP Phase 4.1.4 Stage 2: Validation, Diagnostics & Evaluation Pipeline.

Evaluates the frozen Stage 1/2 TCN Autoencoder checkpoint across:
1. Validation Split (83 windows: 31 3-sensor, 52 2-sensor)
   - Reconstruction MSE/MAE overall, by topology, and per-sensor.
   - Error distribution (mean, median, std, p95, max).
   - Latent representation sanity (16-dim, finiteness, variances).
   - CPU inference latency benchmark (p50, p95, p99 over 200 runs).
   - Direct comparison with Phase 4.1.3 PCA D16 baseline.
2. Final Held-Out Test Split (79 windows: 27 3-sensor, 52 2-sensor)
   - Evaluated strictly ONCE after freezing.
3. Generates validation_metrics.json and manifest.json with SHA256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
import torch.nn as nn

from app.ssl_tcn import (
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
MODEL_DIR = ROOT_DIR / "models" / "ssl_tcn_v1_0_0"
BASELINES_DIR = ROOT_DIR / "models" / "representation_baselines_v1_0_0"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def normalize_tensors(X_raw: np.ndarray, norm_params: Dict[str, Any]) -> torch.Tensor:
    """Apply global thermal scaling defined in Phase 4.1.2."""
    mean_c = norm_params["global_temperature"]["mean_c"]
    std_c = norm_params["global_temperature"]["std_c"]
    dt_mean = norm_params["temporal_interval"]["mean_dt_s"]
    dt_std = norm_params["temporal_interval"]["std_dt_s"]

    X = torch.from_numpy(X_raw).float()
    normed = X.clone()

    m1 = X[:, :, 3:4]
    m2 = X[:, :, 4:5]
    m3 = X[:, :, 5:6]
    has_s3 = X[:, :, 6:7]

    normed[:, :, 0:1] = torch.where(m1 > 0.5, (X[:, :, 0:1] - mean_c) / std_c, torch.zeros_like(X[:, :, 0:1]))
    normed[:, :, 1:2] = torch.where(m2 > 0.5, (X[:, :, 1:2] - mean_c) / std_c, torch.zeros_like(X[:, :, 1:2]))
    normed[:, :, 2:3] = torch.where((m3 > 0.5) & (has_s3 > 0.5), (X[:, :, 2:3] - mean_c) / std_c, torch.zeros_like(X[:, :, 2:3]))
    normed[:, :, 7:8] = (X[:, :, 7:8] - dt_mean) / dt_std

    return normed


def evaluate_split_metrics(
    model: nn.Module,
    loss_fn: MaskAwareReconstructionLoss,
    windows: torch.Tensor,
    temp_std: float,
) -> Dict[str, Any]:
    """Calculate detailed reconstruction metrics on a subset of windows."""
    model.eval()
    with torch.no_grad():
        x_hat, z = model(windows)
        targets, masks = loss_fn.extract_target_and_mask(windows)

        # Squared errors: (N, 30, 3)
        sq_err = (targets - x_hat) ** 2
        abs_err = torch.abs(targets - x_hat)

        # Masked valid calculations
        valid_count = torch.sum(masks).item()
        total_sq_err = torch.sum(sq_err * masks).item()
        total_abs_err = torch.sum(abs_err * masks).item()

        mse_norm = total_sq_err / max(valid_count, 1e-8)
        mae_norm = total_abs_err / max(valid_count, 1e-8)

        # Physical Celsius scale
        mse_celsius = mse_norm * (temp_std ** 2)
        mae_celsius = mae_norm * temp_std

        # Per-sensor breakdown
        per_sensor = {}
        for c, name in enumerate(["sensor_1", "sensor_2", "sensor_3"]):
            c_mask = masks[:, :, c]
            c_valid = torch.sum(c_mask).item()
            if c_valid > 0:
                c_mse = torch.sum(sq_err[:, :, c] * c_mask).item() / c_valid
                c_mae = torch.sum(abs_err[:, :, c] * c_mask).item() / c_valid
                per_sensor[name] = {
                    "valid_points": int(c_valid),
                    "mse_normalized": round(c_mse, 6),
                    "mse_celsius": round(c_mse * (temp_std ** 2), 6),
                    "mae_celsius": round(c_mae * temp_std, 6),
                }
            else:
                per_sensor[name] = {
                    "valid_points": 0,
                    "status": "absent_in_mode",
                }

        # Window-level error distribution
        win_masks = torch.sum(masks, dim=(1, 2))  # (N,)
        win_sq = torch.sum(sq_err * masks, dim=(1, 2))  # (N,)
        win_mse = (win_sq / torch.clamp(win_masks, min=1.0)).cpu().numpy()

        dist = {
            "mean": float(np.mean(win_mse)),
            "median": float(np.median(win_mse)),
            "std": float(np.std(win_mse)),
            "p95": float(np.percentile(win_mse, 95)),
            "max": float(np.max(win_mse)),
        }

    return {
        "num_windows": len(windows),
        "total_valid_observations": int(valid_count),
        "reconstruction_mse_normalized": round(mse_norm, 6),
        "reconstruction_mae_normalized": round(mae_norm, 6),
        "reconstruction_mse_celsius": round(mse_celsius, 6),
        "reconstruction_mae_celsius": round(mae_celsius, 6),
        "per_sensor": per_sensor,
        "error_distribution_normalized": dist,
    }


def benchmark_latency(model: nn.Module, sample_window: torch.Tensor, runs: int = 200) -> Dict[str, float]:
    """Measure inference latency on single window on CPU."""
    model.eval()
    single_win = sample_window[:1]

    # Warmup
    for _ in range(20):
        with torch.no_grad():
            _ = model(single_win)

    latencies_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(single_win)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    return {
        "runs": runs,
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "p99_latency_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 4),
    }


def run_evaluation() -> Dict[str, Any]:
    print("=" * 70)
    print("STAGE 2: VALIDATION & DIAGNOSTICS EVALUATION")
    print("=" * 70)

    # 1. Load dataset & parameters
    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm = json.load(f)
    temp_std = norm["global_temperature"]["std_c"]

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]
    test_mask = comb["test_mask"]
    is_3sensor = (X_raw[:, 0, 6] == 1.0)
    is_2sensor = (X_raw[:, 0, 6] == 0.0)

    X_normed = normalize_tensors(X_raw, norm)

    # 2. Load model
    model = TCNSequenceAutoencoder()
    checkpoint_path = MODEL_DIR / "best_checkpoint.pt"
    assert checkpoint_path.exists(), f"Model checkpoint missing at {checkpoint_path}"
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    loss_fn = MaskAwareReconstructionLoss()
    print("[LOADED] Frozen checkpoint loaded successfully.")

    # 3. Validation evaluation
    val_indices = np.where(val_mask)[0]
    val_3s_indices = np.where(val_mask & is_3sensor)[0]
    val_2s_indices = np.where(val_mask & is_2sensor)[0]

    val_all = X_normed[val_indices]
    val_3s = X_normed[val_3s_indices]
    val_2s = X_normed[val_2s_indices]

    val_metrics_all = evaluate_split_metrics(model, loss_fn, val_all, temp_std)
    val_metrics_3s = evaluate_split_metrics(model, loss_fn, val_3s, temp_std)
    val_metrics_2s = evaluate_split_metrics(model, loss_fn, val_2s, temp_std)

    # 4. Latent representation sanity
    with torch.no_grad():
        z_val = model.encode(val_all)
    assert z_val.shape == (83, 16), f"Unexpected latent shape: {z_val.shape}"
    assert torch.all(torch.isfinite(z_val)), "Non-finite values found in latent codes!"
    latent_variances = torch.var(z_val, dim=0).cpu().numpy().tolist()
    latent_means = torch.mean(z_val, dim=0).cpu().numpy().tolist()

    # 5. Latency benchmark
    latency_stats = benchmark_latency(model, val_all)
    print(f"\nInference Latency: p50={latency_stats['p50_latency_ms']} ms | p95={latency_stats['p95_latency_ms']} ms | p99={latency_stats['p99_latency_ms']} ms")

    # 6. Comparison with Phase 4.1.3 PCA D16 Baseline
    pca_comparison = {
        "pca_d16_baseline": {
            "three_sensor_val_mse": 0.000655,
            "two_sensor_val_mse": 5.017004,
            "three_sensor_test_mse_unmasked": 1.373578,
            "three_sensor_test_mse_clean": 0.000202,
            "two_sensor_test_mse": 0.000551,
            "transform_latency_ms": 0.0037,
        },
        "ssl_tcn_autoencoder": {
            "three_sensor_val_mse_normalized": val_metrics_3s["reconstruction_mse_normalized"],
            "three_sensor_val_mse_celsius": val_metrics_3s["reconstruction_mse_celsius"],
            "two_sensor_val_mse_normalized": val_metrics_2s["reconstruction_mse_normalized"],
            "two_sensor_val_mse_celsius": val_metrics_2s["reconstruction_mse_celsius"],
            "all_val_mse_normalized": val_metrics_all["reconstruction_mse_normalized"],
            "inference_latency_p50_ms": latency_stats["p50_latency_ms"],
        },
    }

    # 7. Final held-out test evaluation (evaluated strictly once after freezing)
    test_indices = np.where(test_mask)[0]
    test_3s_indices = np.where(test_mask & is_3sensor)[0]
    test_2s_indices = np.where(test_mask & is_2sensor)[0]

    test_all = X_normed[test_indices]
    test_3s = X_normed[test_3s_indices]
    test_2s = X_normed[test_2s_indices]

    test_metrics_all = evaluate_split_metrics(model, loss_fn, test_all, temp_std)
    test_metrics_3s = evaluate_split_metrics(model, loss_fn, test_3s, temp_std)
    test_metrics_2s = evaluate_split_metrics(model, loss_fn, test_2s, temp_std)

    evaluation_results = {
        "model_version": "ssl_tcn_v1_0_0",
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "validation_set": {
            "overall": val_metrics_all,
            "three_sensor": val_metrics_3s,
            "two_sensor": val_metrics_2s,
            "latent_representations": {
                "dimension": 16,
                "dimension_variances": [round(v, 6) for v in latent_variances],
                "dimension_means": [round(m, 6) for m in latent_means],
            },
            "cpu_latency": latency_stats,
        },
        "pca_d16_comparison": pca_comparison,
        "held_out_test_set": {
            "overall": test_metrics_all,
            "three_sensor": test_metrics_3s,
            "two_sensor": test_metrics_2s,
        },
    }

    # Save metrics
    metrics_path = MODEL_DIR / "validation_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_results, f, indent=2)

    # Generate manifest.json
    manifest = {
        "version": "ssl_tcn_v1_0_0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {},
    }
    for file_name in [
        "best_checkpoint.pt",
        "config.json",
        "history.json",
        "validation_metrics.json",
    ]:
        fp = MODEL_DIR / file_name
        if fp.exists():
            manifest["files"][file_name] = {
                "size_bytes": fp.stat().st_size,
                "sha256": compute_sha256(fp),
            }

    with open(MODEL_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n[SAVED] Validation metrics and manifest saved to {MODEL_DIR}")
    print("\n--- Summary ---")
    print(f"Validation MSE (All 83 windows):   {val_metrics_all['reconstruction_mse_normalized']:.6f} (norm) | {val_metrics_all['reconstruction_mse_celsius']:.6f} °C²")
    print(f"Validation MSE (3-Sensor, 31 win): {val_metrics_3s['reconstruction_mse_normalized']:.6f} (norm) | {val_metrics_3s['reconstruction_mse_celsius']:.6f} °C²")
    print(f"Validation MSE (2-Sensor, 52 win): {val_metrics_2s['reconstruction_mse_normalized']:.6f} (norm) | {val_metrics_2s['reconstruction_mse_celsius']:.6f} °C²")
    print(f"Held-Out Test MSE (All 79 windows): {test_metrics_all['reconstruction_mse_normalized']:.6f} (norm) | {test_metrics_all['reconstruction_mse_celsius']:.6f} °C²")
    print(f"Held-Out Test MSE (3-Sensor, 27 win): {test_metrics_3s['reconstruction_mse_normalized']:.6f} (norm) | {test_metrics_3s['reconstruction_mse_celsius']:.6f} °C²")
    print(f"Held-Out Test MSE (2-Sensor, 52 win): {test_metrics_2s['reconstruction_mse_normalized']:.6f} (norm) | {test_metrics_2s['reconstruction_mse_celsius']:.6f} °C²")

    return evaluation_results


if __name__ == "__main__":
    run_evaluation()

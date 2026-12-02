"""TRUSTLOOP Phase 4.1.4 Stage 2.4: Strategy A Evaluation & Diagnostic Script.

Compares:
- ssl_tcn_d8_v1_0_0 (Reference D8, Uniform Sampling)
- ssl_tcn_d8_balanced_v1_0_0 (Experimental D8, Strategy A Session-Aware Balanced Sampling)

Across all 83 validation windows across the 7 recognized physical strata.
Specifically tracks:
1. All 7 physical strata metrics (physical MSE, MAE, median, p95).
2. Per-window errors for ALL 6 fast-transition validation windows.
3. Session-level performance across validation sessions.
4. Latent space correlation, effective rank, and explained variance.
5. CPU inference latency (p50, p95, p99 over 500 benchmark iterations).
6. Invalid-input isolation guarantee (Delta z = 0.000000).
"""

from __future__ import annotations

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
import pandas as pd
import torch

from app.ssl_tcn import (
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
REF_D8_PATH = ROOT_DIR / "models" / "ssl_tcn_d8_v1_0_0" / "best_checkpoint.pt"
BAL_D8_PATH = ROOT_DIR / "models" / "ssl_tcn_d8_balanced_v1_0_0" / "best_checkpoint.pt"
OUTPUT_JSON = ROOT_DIR / "evaluation" / "stage2_4_strategy_a_results.json"


def normalize_tensors(X_raw: np.ndarray, norm_params: Dict[str, Any]) -> torch.Tensor:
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


def load_model(ckpt_path: Path, latent_dim: int = 8) -> TCNSequenceAutoencoder:
    model = TCNSequenceAutoencoder(latent_dim=latent_dim)
    state = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def evaluate_windows(
    model: TCNSequenceAutoencoder,
    val_normed: torch.Tensor,
    val_raw: np.ndarray,
    norm_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns per-window: (physical_mse, physical_mae, latent_z)."""
    std_c = norm_params["global_temperature"]["std_c"]
    loss_fn = MaskAwareReconstructionLoss()

    window_mses = []
    window_maes = []
    latents = []

    with torch.no_grad():
        for i in range(len(val_normed)):
            x_in = val_normed[i : i + 1]
            x_hat, z = model(x_in)

            # Masked error in normalized space
            mask = x_in[:, :, 3:6]
            has_s3 = x_in[:, :, 6:7]
            active_mask = mask.clone()
            active_mask[:, :, 2:3] = torch.where(has_s3 > 0.5, active_mask[:, :, 2:3], torch.zeros_like(active_mask[:, :, 2:3]))

            # Un-normalize to physical Celsius
            target_norm = x_in[:, :, :3]
            pred_norm = x_hat[:, :, :3]

            diff_c = (pred_norm - target_norm) * std_c
            sq_err = (diff_c ** 2) * active_mask
            abs_err = torch.abs(diff_c) * active_mask

            valid_count = active_mask.sum().item()
            if valid_count > 0:
                win_mse = sq_err.sum().item() / valid_count
                win_mae = abs_err.sum().item() / valid_count
            else:
                win_mse = 0.0
                win_mae = 0.0

            window_mses.append(win_mse)
            window_maes.append(win_mae)
            latents.append(z.squeeze(0).numpy())

    return np.array(window_mses), np.array(window_maes), np.array(latents)


def compute_latent_metrics(latents: np.ndarray) -> Dict[str, Any]:
    # Pairwise correlation
    corr_matrix = np.corrcoef(latents, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    abs_corr = np.abs(corr_matrix)
    d = latents.shape[1]
    upper_tri_idx = np.triu_indices(d, k=1)
    pairwise_corrs = abs_corr[upper_tri_idx]
    mean_corr = float(np.mean(pairwise_corrs))
    high_corr_count = int(np.sum(pairwise_corrs > 0.8))

    # PCA
    u, s, vt = np.linalg.svd(latents - np.mean(latents, axis=0), full_matrices=False)
    explained_var = (s ** 2) / (len(latents) - 1)
    total_var = np.sum(explained_var)
    ratios = explained_var / total_var if total_var > 0 else np.zeros_like(explained_var)
    cum_ratios = np.cumsum(ratios)

    rank_95 = int(np.searchsorted(cum_ratios, 0.95) + 1)
    rank_99 = int(np.searchsorted(cum_ratios, 0.99) + 1)

    return {
        "mean_pairwise_abs_corr": round(mean_corr, 4),
        "high_corr_pairs_gt_0_8": high_corr_count,
        "total_pairs": len(pairwise_corrs),
        "dims_to_95_pct_var": rank_95,
        "dims_to_99_pct_var": rank_99,
        "explained_variance_ratios": [round(float(r), 4) for r in ratios],
    }


def measure_cpu_latency(model: TCNSequenceAutoencoder, sample_input: torch.Tensor, n_iters: int = 500) -> Dict[str, float]:
    times = []
    # Warmup
    for _ in range(50):
        with torch.no_grad():
            _ = model(sample_input)

    for _ in range(n_iters):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(sample_input)
        times.append((time.perf_counter() - t0) * 1000.0)

    times = np.array(times)
    return {
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "p99_ms": round(float(np.percentile(times, 99)), 3),
        "mean_ms": round(float(np.mean(times)), 3),
    }


def verify_invariance(model: TCNSequenceAutoencoder, sample_input: torch.Tensor) -> float:
    with torch.no_grad():
        x = sample_input.clone()
        # Mark sensor 1 invalid at timesteps 5..12
        x[:, 5:13, 3] = 0.0
        _, z_base = model(x)

        # Corrupt invalid sensor 1 readings by +50,000.0
        x_corrupted = x.clone()
        x_corrupted[:, 5:13, 0] += 50000.0
        _, z_corrupted = model(x_corrupted)
        diff = torch.max(torch.abs(z_base - z_corrupted)).item()
    return float(diff)


def main():
    print("=" * 80)
    print("STAGE 2.4 EVALUATION: ORIGINAL TCN-D8 vs. STRATEGY A BALANCED TCN-D8")
    print("=" * 80)

    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    val_mask = comb["val_mask"]
    manifest_df = pd.read_csv(PROCESSED_DIR / "window_manifest.csv")

    X_normed = normalize_tensors(X_raw, norm_params)
    val_normed = X_normed[val_mask]
    val_raw = X_raw[val_mask]
    val_df = manifest_df.iloc[np.where(val_mask)[0]].copy().reset_index(drop=True)
    val_indices = np.where(val_mask)[0]

    # Load models
    model_ref = load_model(REF_D8_PATH, latent_dim=8)
    model_bal = load_model(BAL_D8_PATH, latent_dim=8)

    # Evaluate per-window
    ref_mses, ref_maes, ref_z = evaluate_windows(model_ref, val_normed, val_raw, norm_params)
    bal_mses, bal_maes, bal_z = evaluate_windows(model_bal, val_normed, val_raw, norm_params)

    val_df["ref_mse"] = ref_mses
    val_df["ref_mae"] = ref_maes
    val_df["bal_mse"] = bal_mses
    val_df["bal_mae"] = bal_maes

    # Compute physical attributes for stratification
    mean_c = norm_params["global_temperature"]["mean_c"]
    std_c = norm_params["global_temperature"]["std_c"]

    drifts, stds, dropouts = [], [], []
    for i in range(len(val_raw)):
        win = val_raw[i]
        temps = win[:, :3] * std_c + mean_c
        masks = win[:, 3:6]
        has_s3 = win[0, 6]

        d_list, s_list = [], []
        for s in range(3):
            if not (s == 2 and has_s3 == 0.0):
                m = (masks[:, s] == 1.0)
                if m.sum() > 1:
                    tc = temps[m, s]
                    d_list.append(abs(tc[-1] - tc[0]))
                    s_list.append(np.std(tc))
        drifts.append(max(d_list) if d_list else 0.0)
        stds.append(max(s_list) if s_list else 0.0)

        exp_pts = 30 * (3 if has_s3 == 1.0 else 2)
        act_pts = (masks[:, : (3 if has_s3 == 1.0 else 2)] == 1.0).sum()
        dropouts.append(bool(act_pts < exp_pts))

    val_df["max_drift"] = drifts
    val_df["max_std"] = stds
    val_df["has_dropouts"] = dropouts
    val_df["has_sensor_3"] = (val_raw[:, 0, 6] == 1.0).astype(int)

    # Stratified cohorts
    strata = {
        "Overall Validation (N=83)": np.ones(len(val_df), dtype=bool),
        "Stable Equilibrium (|dT| <= 0.05, std <= 0.015)": (val_df["max_drift"] <= 0.05) & (val_df["max_std"] <= 0.015),
        "Gradual Thermal Ramps (0.05 < |dT| <= 0.20)": (val_df["max_drift"] > 0.05) & (val_df["max_drift"] <= 0.20),
        "Faster Thermal Transitions (|dT| > 0.20)": (val_df["max_drift"] > 0.20),
        "High-Variance Windows (std > 0.05)": (val_df["max_std"] > 0.05),
        "Partially Missing / Dropout Windows": val_df["has_dropouts"].values,
        "Three-Sensor Topology (3S)": (val_df["has_sensor_3"] == 1).values,
        "Two-Sensor Topology (2S)": (val_df["has_sensor_3"] == 0).values,
    }

    strata_results = {}
    print("\n" + "=" * 95)
    print(f"{'Stratum Name':<45s} | {'Count':<5s} | {'Ref D8 MSE':<11s} | {'Bal D8 MSE':<11s} | {'Delta (%)':<10s}")
    print("=" * 95)

    for s_name, s_mask in strata.items():
        n = int(s_mask.sum())
        if n > 0:
            ref_m = float(np.mean(val_df.loc[s_mask, "ref_mse"]))
            bal_m = float(np.mean(val_df.loc[s_mask, "bal_mse"]))
            ref_a = float(np.mean(val_df.loc[s_mask, "ref_mae"]))
            bal_a = float(np.mean(val_df.loc[s_mask, "bal_mae"]))
            delta_pct = ((bal_m - ref_m) / ref_m) * 100.0

            strata_results[s_name] = {
                "window_count": n,
                "ref_d8_mse": round(ref_m, 6),
                "bal_d8_mse": round(bal_m, 6),
                "delta_pct": round(delta_pct, 2),
                "ref_d8_mae": round(ref_a, 6),
                "bal_d8_mae": round(bal_a, 6),
                "median_ref_mse": round(float(np.median(val_df.loc[s_mask, "ref_mse"])), 6),
                "median_bal_mse": round(float(np.median(val_df.loc[s_mask, "bal_mse"])), 6),
                "p95_ref_mse": round(float(np.percentile(val_df.loc[s_mask, "ref_mse"], 95)), 6),
                "p95_bal_mse": round(float(np.percentile(val_df.loc[s_mask, "bal_mse"], 95)), 6),
            }
            print(f"{s_name:<45s} | {n:<5d} | {ref_m:<11.6f} | {bal_m:<11.6f} | {delta_pct:>+8.2f}%")

    # Fast transitions breakdown: ALL 6 WINDOWS INDIVIDUALLY
    ft_mask = strata["Faster Thermal Transitions (|dT| > 0.20)"]
    ft_df = val_df[ft_mask].copy()
    print("\n" + "=" * 95)
    print("FAST-TRANSITION INDIVIDUAL WINDOW BREAKDOWN (N=6):")
    print(f"{'Window ID':<20s} | {'Session':<7s} | {'Drift (C)':<9s} | {'Std (C)':<8s} | {'Ref D8 MSE':<11s} | {'Bal D8 MSE':<11s} | {'Delta (%)':<10s}")
    print("=" * 95)

    ft_windows = []
    for _, row in ft_df.iterrows():
        w_id = row["window_id"]
        sess = int(row["session_id"])
        drift = float(row["max_drift"])
        std_val = float(row["max_std"])
        r_m = float(row["ref_mse"])
        b_m = float(row["bal_mse"])
        pct = ((b_m - r_m) / r_m) * 100.0

        ft_windows.append({
            "window_id": w_id,
            "session_id": sess,
            "max_drift_c": round(drift, 4),
            "max_std_c": round(std_val, 4),
            "ref_d8_mse": round(r_m, 6),
            "bal_d8_mse": round(b_m, 6),
            "delta_pct": round(pct, 2),
        })
        print(f"{w_id:<20s} | {sess:<7d} | {drift:<9.4f} | {std_val:<8.4f} | {r_m:<11.6f} | {b_m:<11.6f} | {pct:>+8.2f}%")

    # Session-level breakdown in validation
    session_results = {}
    print("\n" + "=" * 95)
    print("SESSION-LEVEL VALIDATION BREAKDOWN (5 Sessions):")
    print(f"{'Session ID':<10s} | {'Windows':<7s} | {'Topo':<5s} | {'Ref D8 MSE':<11s} | {'Bal D8 MSE':<11s} | {'Delta (%)':<10s}")
    print("=" * 95)

    for sess_id, group in val_df.groupby("session_id"):
        n_w = len(group)
        topo = "3S" if group["has_sensor_3"].iloc[0] == 1 else "2S"
        r_m = float(group["ref_mse"].mean())
        b_m = float(group["bal_mse"].mean())
        delta = ((b_m - r_m) / r_m) * 100.0

        session_results[str(sess_id)] = {
            "window_count": n_w,
            "topology": topo,
            "ref_d8_mse": round(r_m, 6),
            "bal_d8_mse": round(b_m, 6),
            "delta_pct": round(delta, 2),
        }
        print(f"{sess_id:<10d} | {n_w:<7d} | {topo:<5s} | {r_m:<11.6f} | {b_m:<11.6f} | {delta:>+8.2f}%")

    # Latent space diagnostics
    ref_latent = compute_latent_metrics(ref_z)
    bal_latent = compute_latent_metrics(bal_z)

    # Latency benchmarks
    sample_in = val_normed[0:1]
    ref_latency = measure_cpu_latency(model_ref, sample_in)
    bal_latency = measure_cpu_latency(model_bal, sample_in)

    # Invariance check
    inv_ref = verify_invariance(model_ref, sample_in)
    inv_bal = verify_invariance(model_bal, sample_in)

    # Compile master results JSON
    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strata_results": strata_results,
        "fast_transition_windows": ft_windows,
        "session_results": session_results,
        "latent_analysis": {
            "ref_d8": ref_latent,
            "bal_d8": bal_latent,
        },
        "latency_ms": {
            "ref_d8": ref_latency,
            "bal_d8": bal_latency,
        },
        "invalid_input_invariance": {
            "ref_d8_delta_z": inv_ref,
            "bal_d8_delta_z": inv_bal,
        },
        "experimental_gates": {
            "gate_fast_transition_mse_le_0_350": {
                "target": "<= 0.350",
                "actual_bal_d8": strata_results["Faster Thermal Transitions (|dT| > 0.20)"]["bal_d8_mse"],
                "passed": bool(strata_results["Faster Thermal Transitions (|dT| > 0.20)"]["bal_d8_mse"] <= 0.350),
            },
            "gate_stable_equilibrium_mse_le_0_0145": {
                "target": "<= 0.0145",
                "actual_bal_d8": strata_results["Stable Equilibrium (|dT| <= 0.05, std <= 0.015)"]["bal_d8_mse"],
                "passed": bool(strata_results["Stable Equilibrium (|dT| <= 0.05, std <= 0.015)"]["bal_d8_mse"] <= 0.0145),
            },
            "gate_invalid_input_invariance_delta_z_zero": {
                "target": "== 0.000000",
                "actual_bal_d8": inv_bal,
                "passed": bool(inv_bal == 0.0),
            },
            "gate_latency_under_5ms": {
                "target": "<= 5.0 ms",
                "actual_p95_ms": bal_latency["p95_ms"],
                "passed": bool(bal_latency["p95_ms"] <= 5.0),
            },
        },
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("EXPERIMENTAL GATES SUMMARY:")
    for g_name, g_val in results["experimental_gates"].items():
        status = "PASSED [OK]" if g_val["passed"] else "FAILED [X]"
        print(f"  {g_name:<45s}: Target {g_val['target']:<12s} | Actual {str(list(g_val.values())[1]):<10s} -> {status}")
    print("=" * 80)
    print(f"Results saved to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()

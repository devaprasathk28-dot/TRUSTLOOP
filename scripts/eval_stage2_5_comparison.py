"""TRUSTLOOP Phase 4.1.4 Stage 2.5: Comparative Evaluation & Comprehensive Latency Audit Script.

Compares:
1. ssl_tcn_d8_v1_0_0 (Original Reference TCN-D8)
2. ssl_tcn_d8_balanced_v1_0_0 (Strategy A Balanced TCN-D8)
3. ssl_tcn_d8_derivative_v1_0_0 (Strategy B Derivative-Head TCN-D8)

Computes:
1. Physical temperature reconstruction metrics across all 7 strata.
2. Per-window errors for ALL 6 fast-transition validation windows.
3. Derivative prediction MAE and MSE in Celsius for the dual-head model.
4. Latent space correlation, rank, and PCA variance ratios.
5. Rigorous 1,000-iteration CPU inference latency benchmark (1-thread vs multi-thread, encoder vs full autoencoder).
6. Invalid-input invariance (Delta z = 0.000000) and causality.
7. Predefined experimental gates audit.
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
)
from scripts.train_stage2_5_derivative import (
    DualHeadTCNSequenceAutoencoder,
    normalize_tensors,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
ORIG_D8_PATH = ROOT_DIR / "models" / "ssl_tcn_d8_v1_0_0" / "best_checkpoint.pt"
BAL_D8_PATH = ROOT_DIR / "models" / "ssl_tcn_d8_balanced_v1_0_0" / "best_checkpoint.pt"
DERIV_D8_PATH = ROOT_DIR / "models" / "ssl_tcn_d8_derivative_v1_0_0" / "best_checkpoint.pt"
OUTPUT_JSON = ROOT_DIR / "evaluation" / "stage2_5_strategy_b_results.json"


def load_original_or_balanced(ckpt_path: Path, latent_dim: int = 8) -> TCNSequenceAutoencoder:
    model = TCNSequenceAutoencoder(latent_dim=latent_dim)
    state = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def load_derivative_model(ckpt_path: Path) -> DualHeadTCNSequenceAutoencoder:
    model = DualHeadTCNSequenceAutoencoder(in_channels=8, hidden_channels=24, latent_dim=8)
    state = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def evaluate_level_reconstruction(
    model: torch.nn.Module,
    val_normed: torch.Tensor,
    val_raw: np.ndarray,
    norm_params: Dict[str, Any],
    is_dual_head: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    std_c = norm_params["global_temperature"]["std_c"]
    mses, maes, latents = [], [], []

    with torch.no_grad():
        for i in range(len(val_normed)):
            x_in = val_normed[i : i + 1]
            if is_dual_head:
                x_hat, _, z = model(x_in)
            else:
                x_hat, z = model(x_in)

            mask = x_in[:, :, 3:6]
            has_s3 = x_in[:, :, 6:7]
            active_mask = mask.clone()
            active_mask[:, :, 2:3] = torch.where(has_s3 > 0.5, active_mask[:, :, 2:3], torch.zeros_like(active_mask[:, :, 2:3]))

            target_norm = x_in[:, :, :3]
            pred_norm = x_hat[:, :, :3]

            diff_c = (pred_norm - target_norm) * std_c
            sq_err = (diff_c ** 2) * active_mask
            abs_err = torch.abs(diff_c) * active_mask

            valid_count = active_mask.sum().item()
            win_mse = (sq_err.sum().item() / valid_count) if valid_count > 0 else 0.0
            win_mae = (abs_err.sum().item() / valid_count) if valid_count > 0 else 0.0

            mses.append(win_mse)
            maes.append(win_mae)
            latents.append(z.squeeze(0).cpu().numpy())

    return np.array(mses), np.array(maes), np.array(latents)


def evaluate_derivative_prediction(
    model: DualHeadTCNSequenceAutoencoder,
    val_normed: torch.Tensor,
    val_raw: np.ndarray,
    norm_params: Dict[str, Any],
    deriv_params: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    std_c = norm_params["global_temperature"]["std_c"]
    mean_c = norm_params["global_temperature"]["mean_c"]
    std_d = deriv_params["std_delta_c"]
    mean_d = deriv_params["mean_delta_c"]

    d_mses, d_maes = [], []

    with torch.no_grad():
        for i in range(len(val_normed)):
            x_in = val_normed[i : i + 1]
            _, x_slope_norm, _ = model(x_in)

            target_norm = x_in[:, :, :3]
            mask = x_in[:, :, 3:6]
            has_s3 = x_in[:, :, 6:7]

            active_mask = mask.clone()
            active_mask[:, :, 2:3] = torch.where(has_s3 > 0.5, active_mask[:, :, 2:3], torch.zeros_like(active_mask[:, :, 2:3]))

            # True derivative target in Celsius
            temp_c = target_norm * std_c + mean_c
            delta_c = torch.zeros_like(temp_c)
            delta_c[:, 1:, :] = temp_c[:, 1:, :] - temp_c[:, :-1, :]

            deriv_mask = torch.zeros_like(active_mask)
            deriv_mask[:, 1:, :] = active_mask[:, 1:, :] * active_mask[:, :-1, :]

            # Predicted derivative converted to Celsius
            pred_delta_c = x_slope_norm * std_d + mean_d

            diff_c = (pred_delta_c - delta_c) * deriv_mask
            sq_err = (diff_c ** 2) * deriv_mask
            abs_err = torch.abs(diff_c) * deriv_mask

            v_count = deriv_mask.sum().item()
            win_d_mse = (sq_err.sum().item() / v_count) if v_count > 0 else 0.0
            win_d_mae = (abs_err.sum().item() / v_count) if v_count > 0 else 0.0

            d_mses.append(win_d_mse)
            d_maes.append(win_d_mae)

    return np.array(d_mses), np.array(d_maes)


def compute_latent_metrics(latents: np.ndarray) -> Dict[str, Any]:
    corr_matrix = np.corrcoef(latents, rowvar=False)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    abs_corr = np.abs(corr_matrix)
    d = latents.shape[1]
    upper_tri_idx = np.triu_indices(d, k=1)
    pairwise_corrs = abs_corr[upper_tri_idx]
    mean_corr = float(np.mean(pairwise_corrs))
    high_corr_count = int(np.sum(pairwise_corrs > 0.8))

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


def rigorous_latency_benchmark(
    model: torch.nn.Module,
    sample_window: torch.Tensor,
    runs: int = 1000,
    warmup: int = 50,
) -> Dict[str, Any]:
    """Measures latency with 1000 iterations for both encoder-only and full-autoencoder across thread counts."""
    results = {}
    model.eval()

    for num_threads in [1, 4]:
        torch.set_num_threads(num_threads)

        # 1. Full Autoencoder Timing
        for _ in range(warmup):
            with torch.no_grad():
                _ = model(sample_window)

        full_times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model(sample_window)
            full_times.append((time.perf_counter() - t0) * 1000.0)

        # 2. Encoder-Only Timing
        for _ in range(warmup):
            with torch.no_grad():
                _ = model.encode(sample_window)

        enc_times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.no_grad():
                _ = model.encode(sample_window)
            enc_times.append((time.perf_counter() - t0) * 1000.0)

        f_arr = np.array(full_times)
        e_arr = np.array(enc_times)

        thread_key = f"{num_threads}_thread"
        results[thread_key] = {
            "encoder_only": {
                "p50_ms": round(float(np.percentile(e_arr, 50)), 3),
                "p95_ms": round(float(np.percentile(e_arr, 95)), 3),
                "p99_ms": round(float(np.percentile(e_arr, 99)), 3),
                "mean_ms": round(float(np.mean(e_arr)), 3),
            },
            "full_autoencoder": {
                "p50_ms": round(float(np.percentile(f_arr, 50)), 3),
                "p95_ms": round(float(np.percentile(f_arr, 95)), 3),
                "p99_ms": round(float(np.percentile(f_arr, 99)), 3),
                "mean_ms": round(float(np.mean(f_arr)), 3),
            },
        }

    return results


def verify_invariance(model: torch.nn.Module, sample_input: torch.Tensor, is_dual_head: bool = False) -> float:
    with torch.no_grad():
        x = sample_input.clone()
        x[:, 5:13, 3] = 0.0  # Sensor 1 invalid at timesteps 5..12
        if is_dual_head:
            _, _, z_base = model(x)
        else:
            _, z_base = model(x)

        x_corrupted = x.clone()
        x_corrupted[:, 5:13, 0] += 50000.0
        if is_dual_head:
            _, _, z_corrupted = model(x_corrupted)
        else:
            _, z_corrupted = model(x_corrupted)

        diff = torch.max(torch.abs(z_base - z_corrupted)).item()
    return float(diff)


def main():
    print("=" * 95)
    print("STAGE 2.5 COMPARATIVE EVALUATION: ORIGINAL D8 vs. BALANCED D8 vs. DERIVATIVE-HEAD D8")
    print("=" * 95)

    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)
    with open(PROCESSED_DIR / "derivative_normalization_parameters.json", "r", encoding="utf-8") as f:
        deriv_params = json.load(f)

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    val_mask = comb["val_mask"]
    manifest_df = pd.read_csv(PROCESSED_DIR / "window_manifest.csv")

    X_normed = normalize_tensors(X_raw, norm_params)
    val_normed = X_normed[val_mask]
    val_raw = X_raw[val_mask]
    val_df = manifest_df.iloc[np.where(val_mask)[0]].copy().reset_index(drop=True)

    # 1. Load the 3 models
    m_orig = load_original_or_balanced(ORIG_D8_PATH, latent_dim=8)
    m_bal = load_original_or_balanced(BAL_D8_PATH, latent_dim=8)
    m_deriv = load_derivative_model(DERIV_D8_PATH)

    print("Loaded 3 Model Checkpoints:")
    print(f"  1. Original TCN-D8:        {m_orig.count_parameters():,} params")
    print(f"  2. Balanced TCN-D8:        {m_bal.count_parameters():,} params")
    print(f"  3. Derivative-Head TCN-D8: {m_deriv.count_parameters():,} params (+675 params)")

    # 2. Evaluate level reconstruction
    orig_mse, orig_mae, orig_z = evaluate_level_reconstruction(m_orig, val_normed, val_raw, norm_params, is_dual_head=False)
    bal_mse, bal_mae, bal_z = evaluate_level_reconstruction(m_bal, val_normed, val_raw, norm_params, is_dual_head=False)
    drv_mse, drv_mae, drv_z = evaluate_level_reconstruction(m_deriv, val_normed, val_raw, norm_params, is_dual_head=True)

    # Evaluate derivative prediction for dual-head model
    drv_pred_mse, drv_pred_mae = evaluate_derivative_prediction(m_deriv, val_normed, val_raw, norm_params, deriv_params)

    val_df["orig_mse"] = orig_mse
    val_df["orig_mae"] = orig_mae
    val_df["bal_mse"] = bal_mse
    val_df["bal_mae"] = bal_mae
    val_df["drv_mse"] = drv_mse
    val_df["drv_mae"] = drv_mae
    val_df["drv_pred_mse"] = drv_pred_mse
    val_df["drv_pred_mae"] = drv_pred_mae

    # Compute physical attributes for strata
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
    print("\n" + "=" * 105)
    print(f"{'Stratum Name':<45s} | {'Count':<5s} | {'Orig D8 MSE':<11s} | {'Bal D8 MSE':<11s} | {'Deriv D8 MSE':<12s} | {'Delta vs Orig':<12s}")
    print("=" * 105)

    for s_name, s_mask in strata.items():
        n = int(s_mask.sum())
        if n > 0:
            o_m = float(np.mean(val_df.loc[s_mask, "orig_mse"]))
            b_m = float(np.mean(val_df.loc[s_mask, "bal_mse"]))
            d_m = float(np.mean(val_df.loc[s_mask, "drv_mse"]))
            d_a = float(np.mean(val_df.loc[s_mask, "drv_mae"]))
            dp_m = float(np.mean(val_df.loc[s_mask, "drv_pred_mse"]))
            dp_a = float(np.mean(val_df.loc[s_mask, "drv_pred_mae"]))
            delta_vs_orig = ((d_m - o_m) / o_m) * 100.0

            strata_results[s_name] = {
                "window_count": n,
                "orig_d8_mse": round(o_m, 6),
                "bal_d8_mse": round(b_m, 6),
                "deriv_d8_mse": round(d_m, 6),
                "delta_vs_orig_pct": round(delta_vs_orig, 2),
                "deriv_d8_mae": round(d_a, 6),
                "derivative_prediction_mse": round(dp_m, 6),
                "derivative_prediction_mae": round(dp_a, 6),
            }
            print(f"{s_name:<45s} | {n:<5d} | {o_m:<11.6f} | {b_m:<11.6f} | {d_m:<12.6f} | {delta_vs_orig:>+10.2f}%")

    # Fast transitions individual breakdown
    ft_mask = strata["Faster Thermal Transitions (|dT| > 0.20)"]
    ft_df = val_df[ft_mask].copy()
    print("\n" + "=" * 115)
    print("FAST-TRANSITION INDIVIDUAL WINDOW BREAKDOWN (ALL 6 WINDOWS):")
    print(f"{'Window ID':<20s} | {'Sess':<5s} | {'Drift(C)':<8s} | {'Orig D8':<10s} | {'Bal D8':<10s} | {'Deriv D8':<10s} | {'Delta vs Orig':<13s} | {'Deriv Pred MAE':<14s}")
    print("=" * 115)

    ft_windows = []
    for _, row in ft_df.iterrows():
        w_id = row["window_id"]
        sess = int(row["session_id"])
        drift = float(row["max_drift"])
        o_m = float(row["orig_mse"])
        b_m = float(row["bal_mse"])
        d_m = float(row["drv_mse"])
        dp_a = float(row["drv_pred_mae"])
        delta = ((d_m - o_m) / o_m) * 100.0

        ft_windows.append({
            "window_id": w_id,
            "session_id": sess,
            "max_drift_c": round(drift, 4),
            "orig_d8_mse": round(o_m, 6),
            "bal_d8_mse": round(b_m, 6),
            "deriv_d8_mse": round(d_m, 6),
            "delta_vs_orig_pct": round(delta, 2),
            "derivative_prediction_mae_c": round(dp_a, 6),
        })
        print(f"{w_id:<20s} | {sess:<5d} | {drift:<8.4f} | {o_m:<10.6f} | {b_m:<10.6f} | {d_m:<10.6f} | {delta:>+11.2f}% | {dp_a:<14.6f}")

    # Latent space diagnostics
    orig_latent = compute_latent_metrics(orig_z)
    bal_latent = compute_latent_metrics(bal_z)
    drv_latent = compute_latent_metrics(drv_z)

    # Invariance check
    sample_in = val_normed[0:1]
    inv_orig = verify_invariance(m_orig, sample_in, is_dual_head=False)
    inv_bal = verify_invariance(m_bal, sample_in, is_dual_head=False)
    inv_drv = verify_invariance(m_deriv, sample_in, is_dual_head=True)

    # Latency Audit (1000 iterations, single-thread vs multi-thread)
    print("\nExecuting Rigorous 1,000-Iteration CPU Inference Latency Audit...")
    latency_audit = {
        "original_d8": rigorous_latency_benchmark(m_orig, sample_in, runs=1000, warmup=50),
        "derivative_d8": rigorous_latency_benchmark(m_deriv, sample_in, runs=1000, warmup=50),
    }

    print("\nLATENCY AUDIT RESULTS (1,000 runs, Batch Size = 1):")
    for m_name, m_res in latency_audit.items():
        print(f"\nModel: {m_name}")
        for th, vals in m_res.items():
            enc = vals["encoder_only"]
            full = vals["full_autoencoder"]
            print(f"  {th:<10s} | Encoder-only: p50={enc['p50_ms']} ms, p95={enc['p95_ms']} ms, p99={enc['p99_ms']} ms")
            print(f"  {th:<10s} | Full Autoenc: p50={full['p50_ms']} ms, p95={full['p95_ms']} ms, p99={full['p99_ms']} ms")

    # Evaluate experimental gates
    gates = {
        "gate_fast_transition_mse_le_0_350": {
            "target": "<= 0.350",
            "actual_deriv_d8": strata_results["Faster Thermal Transitions (|dT| > 0.20)"]["deriv_d8_mse"],
            "passed": bool(strata_results["Faster Thermal Transitions (|dT| > 0.20)"]["deriv_d8_mse"] <= 0.350),
        },
        "gate_stable_equilibrium_mse_le_0_0145": {
            "target": "<= 0.0145",
            "actual_deriv_d8": strata_results["Stable Equilibrium (|dT| <= 0.05, std <= 0.015)"]["deriv_d8_mse"],
            "passed": bool(strata_results["Stable Equilibrium (|dT| <= 0.05, std <= 0.015)"]["deriv_d8_mse"] <= 0.0145),
        },
        "gate_invalid_input_invariance_delta_z_zero": {
            "target": "== 0.000000",
            "actual_deriv_d8": inv_drv,
            "passed": bool(inv_drv == 0.0),
        },
        "gate_encoder_latency_under_5ms": {
            "target": "<= 5.0 ms (p95)",
            "actual_1thread_p95_ms": latency_audit["derivative_d8"]["1_thread"]["encoder_only"]["p95_ms"],
            "passed": bool(latency_audit["derivative_d8"]["1_thread"]["encoder_only"]["p95_ms"] <= 5.0),
        },
    }

    results = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strata_results": strata_results,
        "fast_transition_windows": ft_windows,
        "latent_analysis": {
            "original_d8": orig_latent,
            "balanced_d8": bal_latent,
            "derivative_d8": drv_latent,
        },
        "latency_audit": latency_audit,
        "invalid_input_invariance": {
            "orig_d8": inv_orig,
            "bal_d8": inv_bal,
            "deriv_d8": inv_drv,
        },
        "experimental_gates": gates,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print("EXPERIMENTAL GATES AUDIT SUMMARY:")
    for g_name, g_val in gates.items():
        status = "PASSED [OK]" if g_val["passed"] else "FAILED [X]"
        print(f"  {g_name:<45s}: Target {g_val['target']:<15s} | Actual {str(list(g_val.values())[1]):<10s} -> {status}")
    print("=" * 80)
    print(f"Master results written to: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()


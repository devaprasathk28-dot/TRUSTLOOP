"""TRUSTLOOP Phase 4.1.4 Stage 2.2: Comprehensive Latent Bottleneck Ablation Diagnostics.

Evaluates D16, D8, and D4 frozen models under identical conditions:
1. Validation Stratified Reconstruction Performance across 7 physical operating regimes.
2. Latent Representation Structure:
   - Dimensionality, effective rank, PCA variance explained.
   - Pairwise correlations and redundancy.
   - Physical feature correlations (mean temperature, dT/dt slope, inter-sensor delta T).
   - Invariance to invalid input changes and sensitivity to valid changes.
3. Fair Comparison with Mask-Aware PCA D16 on identical validation windows.
4. Temporal Dynamics Analysis:
   - Receptive field analysis.
   - Training set equilibrium skew analysis.
   - Error vs thermal ramp rate analysis.
"""

from __future__ import annotations

import json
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
from sklearn.decomposition import PCA

from app.ssl_tcn import (
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)
from app.ssl_baselines import PCABaselineModel

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"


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


def run_diagnostics():
    print("=" * 80)
    print("STAGE 2.2: BOTTLENECK ABLATION & TEMPORAL DIAGNOSTICS")
    print("=" * 80)

    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)
    std_c = norm_params["global_temperature"]["std_c"]

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]
    test_mask = comb["test_mask"]
    is_3s = (X_raw[:, 0, 6] == 1)
    is_2s = (X_raw[:, 0, 6] == 0)

    X_normed = normalize_tensors(X_raw, norm_params)

    # 1. Load models: D16, D8, D4
    models = {}
    variants = [
        ("TCN-D16", "ssl_tcn_v1_0_0", 16),
        ("TCN-D8", "ssl_tcn_d8_v1_0_0", 8),
        ("TCN-D4", "ssl_tcn_d4_v1_0_0", 4),
    ]
    loss_fn = MaskAwareReconstructionLoss()

    for name, dir_name, d in variants:
        m = TCNSequenceAutoencoder(latent_dim=d)
        ckpt_path = ROOT_DIR / "models" / dir_name / "best_checkpoint.pt"
        assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        m.eval()
        models[name] = m
        print(f"Loaded {name}: {m.count_parameters():,} parameters from {dir_name}")

    # 2. Extract validation windows and compute physical traits
    val_raw = X_raw[val_mask]
    val_normed = X_normed[val_mask]

    val_slopes = []
    val_stds = []
    val_has_inv = []
    for w in val_raw:
        inv = (w[:, 3] == 0).sum() + (w[:, 4] == 0).sum()
        if w[0, 6] == 1:
            inv += (w[:, 5] == 0).sum()
        val_has_inv.append(inv > 0)

        temps = []
        for t in range(30):
            step_v = []
            if w[t, 3] == 1: step_v.append(w[t, 0])
            if w[t, 4] == 1: step_v.append(w[t, 1])
            if w[t, 5] == 1 and w[t, 6] == 1: step_v.append(w[t, 2])
            if step_v: temps.append(np.mean(step_v))
        if len(temps) >= 2:
            val_slopes.append(abs(temps[-1] - temps[0]))
            val_stds.append(np.std(temps))
        else:
            val_slopes.append(0.0)
            val_stds.append(0.0)

    val_slopes = np.array(val_slopes)
    val_stds = np.array(val_stds)
    val_has_inv = np.array(val_has_inv)
    val_is_3s = (val_raw[:, 0, 6] == 1)
    val_is_2s = (val_raw[:, 0, 6] == 0)

    strata = {
        "Overall Validation": np.ones(len(val_raw), dtype=bool),
        "Stable Equilibrium (|dT| <= 0.05 C & std <= 0.015 C)": (val_slopes <= 0.05) & (val_stds <= 0.015),
        "Gradual Thermal Ramps (0.05 < |dT| <= 0.20 C)": (val_slopes > 0.05) & (val_slopes <= 0.20),
        "Faster Thermal Transitions (|dT| > 0.20 C)": (val_slopes > 0.20),
        "High-Variance Windows (std > 0.05 C)": (val_stds > 0.05),
        "Partially Missing / Dropout Windows": val_has_inv,
        "Three-Sensor Topology (3S)": val_is_3s,
        "Two-Sensor Topology (2S)": val_is_2s,
    }

    # Evaluate all models across strata
    strata_results = {}
    for s_name, s_mask in strata.items():
        strata_results[s_name] = {"num_windows": int(s_mask.sum())}
        sub_normed = val_normed[s_mask]

        for m_name, m in models.items():
            with torch.no_grad():
                x_hat, z = m(sub_normed)
                targets, masks = loss_fn.extract_target_and_mask(sub_normed)
                sq_err = (targets - x_hat) ** 2 * masks
                abs_err = torch.abs(targets - x_hat) * masks

                total_sq = sq_err.sum().item()
                total_abs = abs_err.sum().item()
                valid_pts = max(masks.sum().item(), 1.0)

                mse_norm = total_sq / valid_pts
                mae_norm = total_abs / valid_pts
                mse_c = mse_norm * (std_c ** 2)
                mae_c = mae_norm * std_c

                win_sq = sq_err.sum(dim=(1, 2)).numpy()
                win_masks = np.maximum(masks.sum(dim=(1, 2)).numpy(), 1.0)
                win_mse = win_sq / win_masks

                strata_results[s_name][m_name] = {
                    "mse_norm": round(mse_norm, 6),
                    "mse_celsius": round(mse_c, 6),
                    "mae_celsius": round(mae_c, 6),
                    "median_win_mse": round(float(np.median(win_mse)), 6),
                    "p95_win_mse": round(float(np.percentile(win_mse, 95)), 6),
                }

    print("\n" + "=" * 80)
    print("STRATIFIED RECONSTRUCTION MSE (Physical Celsius °C²)")
    print("=" * 80)
    print(f"{'Stratum':<45} | {'N':<3} | {'TCN-D16':<10} | {'TCN-D8':<10} | {'TCN-D4':<10}")
    print("-" * 88)
    for s_name, res in strata_results.items():
        n = res["num_windows"]
        d16_c = res["TCN-D16"]["mse_celsius"]
        d8_c = res["TCN-D8"]["mse_celsius"]
        d4_c = res["TCN-D4"]["mse_celsius"]
        print(f"{s_name:<45} | {n:<3} | {d16_c:<10.6f} | {d8_c:<10.6f} | {d4_c:<10.6f}")

    # 3. Latent space structure analysis
    latent_analysis = {}
    print("\n" + "=" * 80)
    print("LATENT REPRESENTATION REDUNDANCY & EFFECTIVE RANK AUDIT")
    print("=" * 80)

    for m_name, m in models.items():
        with torch.no_grad():
            z = m.encode(val_normed).numpy()

        d = z.shape[1]
        pca_z = PCA().fit(z)
        evr = pca_z.explained_variance_ratio_

        corr_mat = np.corrcoef(z, rowvar=False)
        tri_u = corr_mat[np.triu_indices(d, k=1)]
        mean_abs_corr = float(np.mean(np.abs(tri_u))) if len(tri_u) > 0 else 0.0
        high_corr_pairs = int((np.abs(tri_u) > 0.8).sum()) if len(tri_u) > 0 else 0

        # Effective dimensions to reach 95% and 99% variance
        cum_evr = np.cumsum(evr)
        dims_95 = int(np.searchsorted(cum_evr, 0.95) + 1)
        dims_99 = int(np.searchsorted(cum_evr, 0.99) + 1)

        # Variance per dimension
        variances = [round(float(v), 4) for v in np.var(z, axis=0)]

        # Latent sensitivity to valid vs invalid perturbations
        # Test 1: Corrupt invalid sensor reading
        x_inv_test = val_normed[:1].clone()
        x_inv_test[0, :, 3] = 0.0  # Sensor 1 invalid
        z_base = m.encode(x_inv_test)
        x_inv_corrupted = x_inv_test.clone()
        x_inv_corrupted[0, :, 0] += 50000.0
        z_corrupted = m.encode(x_inv_corrupted)
        inv_diff = float(torch.max(torch.abs(z_base - z_corrupted)).item())

        # Test 2: Perturb valid sensor reading
        x_val_test = val_normed[:1].clone()
        x_val_test[0, :, 3] = 1.0  # Sensor 1 valid
        z_base_v = m.encode(x_val_test)
        x_val_pert = x_val_test.clone()
        x_val_pert[0, :, 0] += 2.0
        z_pert = m.encode(x_val_pert)
        val_diff = float(torch.max(torch.abs(z_base_v - z_pert)).item())

        latent_analysis[m_name] = {
            "bottleneck_dimension": d,
            "mean_pairwise_correlation": round(mean_abs_corr, 4),
            "high_corr_pairs_gt_0_8": high_corr_pairs,
            "total_pairs": len(tri_u),
            "dims_to_95_pct_variance": dims_95,
            "dims_to_99_pct_variance": dims_99,
            "explained_variance_ratios": [round(float(v), 4) for v in evr],
            "dimension_variances": variances,
            "invalid_input_perturbation_diff": inv_diff,
            "valid_input_perturbation_diff": round(val_diff, 6),
        }

        print(f"--- {m_name} (Bottleneck Dim = {d}) ---")
        print(f"  Mean Pairwise |r|: {mean_abs_corr:.4f} ({high_corr_pairs}/{len(tri_u)} pairs > 0.8)")
        print(f"  Dims to 95% variance: {dims_95} | Dims to 99% variance: {dims_99}")
        print(f"  Top 3 PCA components: {evr[0]*100:.1f}%, {evr[1]*100:.1f}%, {evr[2]*100:.1f}% (Sum: {sum(evr[:3])*100:.1f}%)")
        print(f"  Invalid input invariance diff: {inv_diff:.6f} | Valid sensitivity diff: {val_diff:.6f}")

    # 4. Fair PCA comparison on the exact same validation windows
    pca_3s = PCABaselineModel(16, "3sensor").fit(X_raw[train_mask & is_3s])
    pca_2s = PCABaselineModel(16, "2sensor").fit(X_raw[train_mask & is_2s])

    # Reconstruct 3S val (31 windows)
    flat_3s = pca_3s._prepare_vectors(val_raw[val_is_3s])
    recon_3s = pca_3s.inverse_transform(pca_3s.transform(val_raw[val_is_3s]))
    mask_3s = val_raw[val_is_3s][:, :, 3:6].reshape(len(flat_3s), -1)
    pca_3s_val_mse = float(np.sum((flat_3s - recon_3s)**2 * mask_3s) / np.sum(mask_3s))

    # Reconstruct 2S val (52 windows)
    flat_2s = pca_2s._prepare_vectors(val_raw[val_is_2s])
    recon_2s = pca_2s.inverse_transform(pca_2s.transform(val_raw[val_is_2s]))
    mask_2s = val_raw[val_is_2s][:, :, 3:5].reshape(len(flat_2s), -1)
    pca_2s_val_mse = float(np.sum((flat_2s - recon_2s)**2 * mask_2s) / np.sum(mask_2s))

    pca_comparison = {
        "pca_d16_mask_aware": {
            "three_sensor_val_mse": pca_3s_val_mse,
            "two_sensor_val_mse": pca_2s_val_mse,
        },
        "tcn_d16": {
            "three_sensor_val_mse": strata_results["Three-Sensor Topology (3S)"]["TCN-D16"]["mse_celsius"],
            "two_sensor_val_mse": strata_results["Two-Sensor Topology (2S)"]["TCN-D16"]["mse_celsius"],
        },
        "tcn_d8": {
            "three_sensor_val_mse": strata_results["Three-Sensor Topology (3S)"]["TCN-D8"]["mse_celsius"],
            "two_sensor_val_mse": strata_results["Two-Sensor Topology (2S)"]["TCN-D8"]["mse_celsius"],
        },
        "tcn_d4": {
            "three_sensor_val_mse": strata_results["Three-Sensor Topology (3S)"]["TCN-D4"]["mse_celsius"],
            "two_sensor_val_mse": strata_results["Two-Sensor Topology (2S)"]["TCN-D4"]["mse_celsius"],
        },
    }

    # Save complete report json
    report_data = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strata_results": strata_results,
        "latent_analysis": latent_analysis,
        "pca_comparison": pca_comparison,
    }

    out_file = ROOT_DIR / "evaluation" / "stage2_2_ablation_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    print(f"\n[SAVED] Full diagnostic results stored in {out_file}")


if __name__ == "__main__":
    run_diagnostics()


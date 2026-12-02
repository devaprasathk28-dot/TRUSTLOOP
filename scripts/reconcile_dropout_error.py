"""Forensic calculation of per-position residuals for window w_3sensor_s137_000.
Calculates exact PCA reconstruction error, individual invalid position contributions,
and mask-aware valid-position MSE.
"""

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(".").resolve()
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
MODELS_DIR = ROOT_DIR / "models" / "representation_baselines_v1_0_0"

# Load manifests and data
df = pd.read_csv(PROCESSED_DIR / "window_manifest.csv")
df_3s = df[df["dataset_type"] == "3sensor"].reset_index(drop=True)
npz_3s = np.load(PROCESSED_DIR / "windows_3sensor.npz")
pca_model = joblib.load(MODELS_DIR / "pca_3sensor_d16.joblib")

# Find index of session 137 window
idx137 = np.where(df_3s["session_id"] == 137)[0][0]
win_meta = df_3s.iloc[idx137].to_dict()
win_tensor = npz_3s["X"][idx137:idx137+1]  # shape (1, 30, 8)

# Input prepared for PCA
# Active channels 0, 1, 2 flattened to (1, 90)
orig_vector = pca_model._prepare_vectors(win_tensor)  # (1, 90)
latent = pca_model.transform(win_tensor)              # (1, 16)
recon_vector = pca_model.inverse_transform(latent)    # (1, 90)

residuals = orig_vector[0] - recon_vector[0]
squared_residuals = residuals ** 2

total_squared_error = float(np.sum(squared_residuals))
total_positions = 90
window_mse = float(np.mean(squared_residuals))

# The tensor has masks:
# Channel 3: s1_mask, Channel 4: s2_mask, Channel 5: s3_mask
masks = win_tensor[0, :, 3:6]  # shape (30, 3)
masks_flat = masks.reshape(-1) # shape (90,)

# Identify invalid positions (mask == 0.0)
invalid_indices = np.where(masks_flat == 0.0)[0]
valid_indices = np.where(masks_flat == 1.0)[0]

print("=== Window Metadata ===")
print(f"Window ID: {win_meta['window_id']}")
print(f"Session ID: {win_meta['session_id']}")
print(f"Total positions: {total_positions}")
print(f"Invalid positions count: {len(invalid_indices)}")
print(f"Valid positions count: {len(valid_indices)}")
print(f"Total squared error: {total_squared_error:.6f}")
print(f"Reported Window MSE: {window_mse:.6f}")

# Detail for each of the 5 invalid positions:
# Each position index i in 0..89 maps to:
# step = i // 3 (0..29)
# sensor = (i % 3) + 1 (1, 2, or 3)
invalid_details = []
for idx in invalid_indices:
    step = idx // 3
    sensor = (idx % 3) + 1
    orig_val = float(orig_vector[0, idx])
    recon_val = float(recon_vector[0, idx])
    res = float(residuals[idx])
    sq_err = float(squared_residuals[idx])
    invalid_details.append({
        "flat_index": int(idx),
        "timestep": int(step),
        "sensor": f"Sensor {sensor}",
        "raw_value": orig_val,
        "reconstructed_value": recon_val,
        "residual": res,
        "squared_error": sq_err,
        "percentage_of_total_window_error": (sq_err / total_squared_error) * 100.0
    })

total_invalid_sq_err = float(np.sum(squared_residuals[invalid_indices]))
pct_invalid = (total_invalid_sq_err / total_squared_error) * 100.0

total_valid_sq_err = float(np.sum(squared_residuals[valid_indices]))
pct_valid = (total_valid_sq_err / total_squared_error) * 100.0

# If invalid positions are excluded from numerator and denominator:
# (Mask-aware MSE over valid positions)
mse_valid_only = total_valid_sq_err / len(valid_indices)

# If invalid positions are excluded from numerator, but divided by 90:
mse_valid_over_90 = total_valid_sq_err / total_positions

print("\n=== Invalid Positions Breakdown ===")
for d in invalid_details:
    print(f"Step {d['timestep']:02d} {d['sensor']} (flat idx {d['flat_index']:02d}): "
          f"Raw={d['raw_value']:.2f}, Recon={d['reconstructed_value']:.4f}, "
          f"SqErr={d['squared_error']:.4f} ({d['percentage_of_total_window_error']:.2f}%)")

print("\n=== Aggregated Error Contributions ===")
print(f"Total squared error: {total_squared_error:.6f}")
print(f"Sum of squared error on 5 invalid positions: {total_invalid_sq_err:.6f} ({pct_invalid:.2f}%)")
print(f"Sum of squared error on 85 valid positions:   {total_valid_sq_err:.6f} ({pct_valid:.2f}%)")
print(f"Standard MSE across all 90 positions:        {window_mse:.6f}")
print(f"Mask-aware MSE over 85 valid positions only:  {mse_valid_only:.6f}")
print(f"Residual valid error spread over 90:         {mse_valid_over_90:.6f}")

# Check per-position residuals on the 85 valid positions
valid_sq_errs = squared_residuals[valid_indices]
print(f"Valid positions stats: Min SqErr={np.min(valid_sq_errs):.6f}, "
      f"Median={np.median(valid_sq_errs):.6f}, Mean={np.mean(valid_sq_errs):.6f}, "
      f"p95={np.percentile(valid_sq_errs, 95):.6f}, Max={np.max(valid_sq_errs):.6f}")

# Save detailed results to JSON
out = {
    "window_id": win_meta["window_id"],
    "session_id": int(win_meta["session_id"]),
    "total_positions": total_positions,
    "total_squared_error": total_squared_error,
    "window_mse_90_positions": window_mse,
    "invalid_positions_count": len(invalid_indices),
    "valid_positions_count": len(valid_indices),
    "invalid_positions_details": invalid_details,
    "total_invalid_squared_error": total_invalid_sq_err,
    "pct_invalid_squared_error": pct_invalid,
    "total_valid_squared_error": total_valid_sq_err,
    "pct_valid_squared_error": pct_valid,
    "mask_aware_mse_85_valid_positions": mse_valid_only,
    "valid_error_divided_by_90": mse_valid_over_90,
}

with open("scratch_dropout_reconciliation.json", "w") as f:
    json.dump(out, f, indent=2)

print("\nSaved scratch_dropout_reconciliation.json")

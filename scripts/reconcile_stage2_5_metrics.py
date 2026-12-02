import json
from pathlib import Path
import sys
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch

from app.ssl_tcn import TCNSequenceAutoencoder
from scripts.train_stage2_5_derivative import DualHeadTCNSequenceAutoencoder, normalize_tensors

def main():
    root = Path(".")
    processed_dir = root / "data" / "processed" / "ssl_v1_0_0"
    
    with open(processed_dir / "normalization_parameters.json") as f:
        norm_params = json.load(f)
    std_c = norm_params["global_temperature"]["std_c"]
    mean_c = norm_params["global_temperature"]["mean_c"]

    # Load validation data
    comb = np.load(processed_dir / "windows_combined.npz")
    X_raw = comb["X"]
    val_mask = comb["val_mask"]
    manifest_df = pd.read_csv(processed_dir / "window_manifest.csv")

    X_normed = normalize_tensors(X_raw, norm_params)
    val_normed = X_normed[val_mask]
    val_raw = X_raw[val_mask]
    val_df = manifest_df.iloc[np.where(val_mask)[0]].copy().reset_index(drop=True)

    # Load models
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

    models = {
        "TCN-D16": (m_d16, False),
        "Orig D8": (m_orig, False),
        "Bal D8": (m_bal, False),
        "Deriv D8": (m_deriv, True),
    }

    print(f"Validation windows count: {len(val_df)}")

    # For each model, compute:
    # 1. Micro-average MSE: sum of all squared errors / sum of all valid points
    # 2. Macro-average MSE: mean of per-window MSEs
    results = {}
    for name, (model, is_dual) in models.items():
        with torch.no_grad():
            if is_dual:
                x_hat, _, _ = model(val_normed)
            else:
                x_hat, _ = model(val_normed)

            mask = val_normed[:, :, 3:6].clone()
            has_s3 = val_normed[:, :, 6:7]
            mask[:, :, 2:3] = torch.where(has_s3 > 0.5, mask[:, :, 2:3], torch.zeros_like(mask[:, :, 2:3]))

            target_norm = val_normed[:, :, :3]
            pred_norm = x_hat[:, :, :3]
            diff_c = (pred_norm - target_norm) * std_c
            sq_err = (diff_c ** 2) * mask
            abs_err = torch.abs(diff_c) * mask

            total_sq = sq_err.sum().item()
            total_abs = abs_err.sum().item()
            total_pts = mask.sum().item()
            micro_mse = total_sq / total_pts
            micro_mae = total_abs / total_pts

            win_sq = sq_err.sum(dim=(1, 2)).numpy()
            win_abs = abs_err.sum(dim=(1, 2)).numpy()
            win_pts = mask.sum(dim=(1, 2)).numpy()
            win_mse = win_sq / win_pts
            win_mae = win_abs / win_pts
            macro_mse = float(np.mean(win_mse))
            macro_mae = float(np.mean(win_mae))

            results[name] = {
                "micro_mse": micro_mse,
                "micro_mae": micro_mae,
                "macro_mse": macro_mse,
                "macro_mae": macro_mae,
                "total_pts": total_pts,
            }

    print("\n" + "=" * 70)
    print(f"{'Model':<12} | {'Micro MSE (Stage 2.2)':<22} | {'Macro MSE (Stage 2.5)':<22}")
    print("=" * 70)
    for name, r in results.items():
        print(f"{name:<12} | {r['micro_mse']:<22.6f} | {r['macro_mse']:<22.6f}")
    print("=" * 70)

if __name__ == '__main__':
    main()

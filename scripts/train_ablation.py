"""TRUSTLOOP Phase 4.1.4 Stage 2.2: Latent Bottleneck Ablation Training Script.

Trains TCNSequenceAutoencoder variants with different latent dimensions (D=4, D=8)
under identical training controls, optimizer, learning rate schedule, and datasets.
Saves checkpoints and history into dedicated isolated directories:
- models/ssl_tcn_d8_v1_0_0/
- models/ssl_tcn_d4_v1_0_0/
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, TensorDataset

from app.ssl_tcn import (
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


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


def train_variant(
    latent_dim: int,
    output_dir_name: str,
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    patience: int = 12,
) -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print(f"TRAINING ABLATION VARIANT: TCN-D{latent_dim} (Latent Dim = {latent_dim}, Seed = {seed})")
    print("=" * 75)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Load data
    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]

    X_normed = normalize_tensors(X_raw, norm_params)
    train_tensor = X_normed[train_mask]
    val_tensor = X_normed[val_mask]

    # 2. Build model
    model = TCNSequenceAutoencoder(latent_dim=latent_dim)
    param_count = model.count_parameters()
    print(f"Model parameters: {param_count:,}")

    loss_fn = MaskAwareReconstructionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        TensorDataset(val_tensor),
        batch_size=batch_size,
        shuffle=False,
    )

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    start_time = time.time()

    initial_train_loss = None
    initial_val_loss = None

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_train_loss = 0.0
        for (batch,) in train_loader:
            optimizer.zero_grad()
            x_hat, z = model(batch)
            loss = loss_fn(x_hat, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * len(batch)

        epoch_train_loss = total_train_loss / len(train_tensor)

        # Validation pass
        model.eval()
        total_val_loss = 0.0
        total_val_mae = 0.0
        with torch.no_grad():
            for (batch,) in val_loader:
                x_hat, z = model(batch)
                loss = loss_fn(x_hat, batch)
                mae = loss_fn.compute_mae(x_hat, batch)
                total_val_loss += loss.item() * len(batch)
                total_val_mae += mae.item() * len(batch)

        epoch_val_loss = total_val_loss / len(val_tensor)
        epoch_val_mae = total_val_mae / len(val_tensor)
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(epoch_val_loss)

        if epoch == 1:
            initial_train_loss = epoch_train_loss
            initial_val_loss = epoch_val_loss

        history["epoch"].append(epoch)
        history["train_loss"].append(float(epoch_train_loss))
        history["val_loss"].append(float(epoch_val_loss))
        history["val_mae"].append(float(epoch_val_mae))
        history["lr"].append(float(current_lr))

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            status_tag = " [BEST]"
        else:
            patience_counter += 1
            status_tag = f" (patience {patience_counter}/{patience})"

        if epoch % 5 == 0 or status_tag.startswith(" [BEST"):
            print(f"Epoch {epoch:2d}/{max_epochs:2d} | Train: {epoch_train_loss:.6f} | Val: {epoch_val_loss:.6f} | MAE: {epoch_val_mae:.6f} | LR: {current_lr:.6f}{status_tag}")

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch}. Restoring best checkpoint from epoch {best_epoch}.")
            break

    total_duration = time.time() - start_time
    print(f"Training completed in {total_duration:.2f}s ({epoch} epochs). Best Val Loss: {best_val_loss:.6f} at epoch {best_epoch}.")

    out_dir = ROOT_DIR / "models" / output_dir_name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.save(best_state_dict, out_dir / "best_checkpoint.pt")

    config = {
        "model_version": output_dir_name,
        "latent_dimension": latent_dim,
        "architecture": "Causal TCN Autoencoder",
        "normalization": "CausalLayerNorm1d",
        "total_parameters": param_count,
        "receptive_field_timesteps": model.encoder.compute_receptive_field(),
        "random_seed": seed,
        "batch_size": batch_size,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "max_epochs": max_epochs,
        "early_stopping_patience": patience,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "initial_train_loss": initial_train_loss,
        "final_train_loss": epoch_train_loss,
        "initial_val_loss": initial_val_loss,
        "final_val_loss": epoch_val_loss,
        "training_duration_s": round(total_duration, 2),
    }

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(out_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return config


if __name__ == "__main__":
    train_variant(latent_dim=8, output_dir_name="ssl_tcn_d8_v1_0_0", seed=42)
    train_variant(latent_dim=4, output_dir_name="ssl_tcn_d4_v1_0_0", seed=42)


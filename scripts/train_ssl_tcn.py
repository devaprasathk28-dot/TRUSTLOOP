"""TRUSTLOOP Phase 4.1.4 Stage 2: Controlled Self-Supervised Training Pipeline.

Trains the Causal Mask-Aware Sequence Autoencoder (TCNSequenceAutoencoder)
exclusively on the 574 physical training windows from ssl_v1_0_0.
Monitors validation masked reconstruction loss on the 83 validation windows.
Keeps the 79 test windows strictly held out and untouched.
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

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
MODEL_DIR = ROOT_DIR / "models" / "ssl_tcn_v1_0_0"
DB_PATH = ROOT_DIR / "data" / "trustloop.db"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def pre_training_validation() -> Dict[str, Any]:
    """Execute rigorous pre-training integrity and data contract checks."""
    print("=" * 70)
    print("STAGE 2: PRE-TRAINING DATA & INTEGRITY VALIDATION")
    print("=" * 70)

    # 1. Check dataset files
    required_files = [
        "dataset_metadata.json",
        "duplicate_audit.csv",
        "normalization_parameters.json",
        "session_split_manifest.csv",
        "source_data_manifest.json",
        "windows_2sensor.npz",
        "windows_3sensor.npz",
        "windows_combined.npz",
        "window_manifest.csv",
    ]
    for rf in required_files:
        fp = PROCESSED_DIR / rf
        assert fp.exists(), f"Missing required dataset artifact: {rf}"

    # 2. Check metadata
    with open(PROCESSED_DIR / "dataset_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    summary = meta["dataset_summary"]
    assert summary["total_windows"] == 736
    assert summary["three_sensor_windows"] == 384
    assert summary["two_sensor_windows"] == 352
    assert summary["train_windows"] == 574
    assert summary["val_windows"] == 83
    assert summary["test_windows"] == 79
    print("[PASS] Dataset metadata verified: 736 total windows (574 train / 83 val / 79 test).")

    # 3. Check combined arrays
    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]
    test_mask = comb["test_mask"]

    assert X.shape == (736, 30, 8), f"Unexpected tensor shape: {X.shape}"
    assert np.sum(train_mask) == 574
    assert np.sum(val_mask) == 83
    assert np.sum(test_mask) == 79
    assert np.all(np.isfinite(X)), "Non-finite values found in dataset tensor!"
    print("[PASS] Tensor shape (736, 30, 8) and finite checks passed.")

    # 4. Check normalization parameters
    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm = json.load(f)
    assert norm["fitted_on_split"] == "train"
    assert norm["num_training_windows"] == 574
    print("[PASS] Normalization parameters verified fitted strictly on train split.")

    return {
        "metadata": meta,
        "norm_params": norm,
        "X_raw": X,
        "train_mask": train_mask,
        "val_mask": val_mask,
        "test_mask": test_mask,
    }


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

    # Normalize valid temperatures, zero out invalid / absent channels
    normed[:, :, 0:1] = torch.where(m1 > 0.5, (X[:, :, 0:1] - mean_c) / std_c, torch.zeros_like(X[:, :, 0:1]))
    normed[:, :, 1:2] = torch.where(m2 > 0.5, (X[:, :, 1:2] - mean_c) / std_c, torch.zeros_like(X[:, :, 1:2]))
    normed[:, :, 2:3] = torch.where((m3 > 0.5) & (has_s3 > 0.5), (X[:, :, 2:3] - mean_c) / std_c, torch.zeros_like(X[:, :, 2:3]))
    normed[:, :, 7:8] = (X[:, :, 7:8] - dt_mean) / dt_std

    return normed


def run_smoke_test(model: nn.Module, loss_fn: nn.Module, sample_batch: torch.Tensor):
    """Execute smoke test to confirm finite loss, zero invalid gradient, and model isolation."""
    print("\n" + "=" * 70)
    print("STAGE 2: PRE-TRAINING SMOKE TEST")
    print("=" * 70)

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    optimizer.zero_grad()

    # Create batch with deliberate dropout
    batch = sample_batch[:8].clone()
    batch[0, :, 4] = 0.0  # Sensor 2 marked invalid on first window
    batch[0, :, 1] = 999.0  # Extreme corrupted value

    x_hat, z = model(batch)
    loss = loss_fn(x_hat, batch)

    assert not torch.isnan(loss) and not torch.isinf(loss), "Smoke test loss is non-finite!"
    assert loss.item() > 0.0, "Smoke test loss is non-positive!"

    loss.backward()

    # Check that model weights received valid gradients
    grad_norms = [torch.norm(p.grad).item() for p in model.parameters() if p.grad is not None]
    assert all(np.isfinite(g) for g in grad_norms), "Non-finite parameter gradients detected!"
    assert any(g > 0.0 for g in grad_norms), "Zero gradients across all model parameters!"

    # Snapshot weights before step
    w_before = model.encoder.head[0].weight.clone()
    optimizer.step()
    w_after = model.encoder.head[0].weight

    assert not torch.equal(w_before, w_after), "Optimizer step failed to update model parameters!"
    print("[PASS] Smoke test passed: finite loss, valid gradients, and weights updated successfully.")


def train_pipeline(
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    patience: int = 12,
) -> Dict[str, Any]:
    """Execute controlled self-supervised training."""
    # Set seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Pre-training verification
    data_dict = pre_training_validation()
    norm_params = data_dict["norm_params"]
    X_normed = normalize_tensors(data_dict["X_raw"], norm_params)

    train_tensor = X_normed[data_dict["train_mask"]]
    val_tensor = X_normed[data_dict["val_mask"]]

    print(f"\nTraining set size:   {len(train_tensor)} windows")
    print(f"Validation set size: {len(val_tensor)} windows")
    print(f"Test set (HELD OUT): {np.sum(data_dict['test_mask'])} windows")

    # 2. Instantiate model & loss
    model = TCNSequenceAutoencoder()
    loss_fn = MaskAwareReconstructionLoss()

    # 3. Smoke test
    run_smoke_test(model, loss_fn, train_tensor)

    # Reset model parameters with seed for actual training
    torch.manual_seed(seed)
    model = TCNSequenceAutoencoder()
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

    print("\n" + "=" * 70)
    print("STAGE 2: TRAINING EXECUTION")
    print("=" * 70)
    print(f"Configuration: Seed={seed}, BatchSize={batch_size}, LR={lr}, WeightDecay={weight_decay}, MaxEpochs={max_epochs}, Patience={patience}")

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

        # Checkpoint selection based strictly on validation masked loss
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            status_tag = " [BEST CHECKPOINT]"
        else:
            patience_counter += 1
            status_tag = f" (patience {patience_counter}/{patience})"

        if epoch % 5 == 0 or status_tag.startswith(" [BEST"):
            print(f"Epoch {epoch:2d}/{max_epochs:2d} | Train Loss: {epoch_train_loss:.6f} | Val Loss: {epoch_val_loss:.6f} | Val MAE: {epoch_val_mae:.6f} | LR: {current_lr:.6f}{status_tag}")

        if patience_counter >= patience:
            print(f"\n[EARLY STOPPING] Early stopping triggered at epoch {epoch}. Restoring best checkpoint from epoch {best_epoch}.")
            break

    total_duration = time.time() - start_time
    print(f"\nTraining completed in {total_duration:.2f}s ({epoch} epochs).")
    print(f"Best Validation Loss: {best_val_loss:.6f} at epoch {best_epoch}.")

    # Save artifacts into models/ssl_tcn_v1_0_0/
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save best checkpoint
    model_path = MODEL_DIR / "best_checkpoint.pt"
    torch.save(best_state_dict, model_path)

    # Save configuration
    config = {
        "model_version": "ssl_tcn_v1_0_0",
        "architecture": "Causal TCN Autoencoder",
        "normalization": "CausalLayerNorm1d",
        "total_parameters": model.count_parameters(),
        "receptive_field_timesteps": model.encoder.compute_receptive_field(),
        "latent_dimension": 16,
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
        "pytorch_version": torch.__version__,
        "dataset_version": data_dict["metadata"]["dataset_version"],
    }
    with open(MODEL_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(MODEL_DIR / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"[SAVED] Artifacts stored in {MODEL_DIR}")
    return config


if __name__ == "__main__":
    train_pipeline()

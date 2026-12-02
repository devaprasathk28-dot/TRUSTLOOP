"""TRUSTLOOP Phase 4.1.4 Stage 2.5: Strategy B Temporal Derivative Auxiliary Head Training Script.

Implements:
1. DualHeadTCNSequenceAutoencoder (TCN-D8 with Level Head and Derivative Slope Head).
2. MaskAwareDualHeadLoss combining temperature reconstruction and derivative prediction:
   L_total = L_reconstruction + lambda_deriv * L_derivative
3. Training on 574 training windows from data/processed/ssl_v1_0_0/.
4. Early stopping on 83 validation windows based on total validation loss.
5. Saves artifacts to: models/ssl_tcn_d8_derivative_v1_0_0/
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
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from app.ssl_tcn import (
    TCNEncoder,
    TemporalBlock,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
OUTPUT_DIR = ROOT_DIR / "models" / "ssl_tcn_d8_derivative_v1_0_0"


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


class DualHeadTCND8Decoder(nn.Module):
    """Causal Decoder with dual prediction heads: Level and Slope."""

    def __init__(
        self,
        latent_dim: int = 8,
        hidden_channels: int = 24,
        out_channels: int = 3,
        sequence_length: int = 30,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.sequence_length = sequence_length

        self.fc_expand = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * sequence_length),
            nn.GELU(),
        )

        layers = []
        c_in = hidden_channels
        for d in (4, 2, 1):
            layers.append(
                TemporalBlock(
                    in_channels=c_in,
                    out_channels=hidden_channels,
                    kernel_size=3,
                    dilation=d,
                    dropout=dropout,
                )
            )
            c_in = hidden_channels
        self.decoder_backbone = nn.Sequential(*layers)

        # Head 1: Temperature Level (B, 3, 30)
        self.out_level_conv = nn.Conv1d(hidden_channels, out_channels, kernel_size=1)

        # Head 2: Temperature Derivative Slope (B, 3, 30)
        self.out_slope_conv = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = z.shape[0]
        base = self.fc_expand(z).view(B, self.hidden_channels, self.sequence_length)
        feats = self.decoder_backbone(base)
        x_level = self.out_level_conv(feats)
        x_slope = self.out_slope_conv(feats)
        return x_level, x_slope


class DualHeadTCNSequenceAutoencoder(nn.Module):
    """Full causal autoencoder with latent bottleneck and dual prediction heads."""

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 24,
        latent_dim: int = 8,
    ):
        super().__init__()
        self.encoder = TCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
        )
        self.decoder = DualHeadTCND8Decoder(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        x_level, x_slope = self.decoder(z)
        return x_level.transpose(1, 2), x_slope.transpose(1, 2), z


class MaskAwareDualHeadLoss(nn.Module):
    """Loss function supervising both temperature reconstruction and temporal derivatives."""

    def __init__(
        self,
        norm_params: Dict[str, Any],
        deriv_params: Dict[str, Any],
        lambda_deriv: float = 0.5,
    ):
        super().__init__()
        self.mean_c = norm_params["global_temperature"]["mean_c"]
        self.std_c = norm_params["global_temperature"]["std_c"]
        self.mean_d = deriv_params["mean_delta_c"]
        self.std_d = deriv_params["std_delta_c"]
        self.lambda_deriv = lambda_deriv

    def forward(
        self,
        x_level: torch.Tensor,
        x_slope: torch.Tensor,
        raw_batch: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_temp = raw_batch[:, :, :3]
        mask = raw_batch[:, :, 3:6]
        has_s3 = raw_batch[:, :, 6:7]

        active_mask = mask.clone()
        active_mask[:, :, 2:3] = torch.where(
            has_s3 > 0.5, active_mask[:, :, 2:3], torch.zeros_like(active_mask[:, :, 2:3])
        )

        # 1. Level Reconstruction Loss
        level_sq_err = ((x_level - target_temp) ** 2) * active_mask
        denom_level = active_mask.sum().clamp(min=1.0)
        loss_level = level_sq_err.sum() / denom_level

        # 2. Derivative Prediction Loss (backward difference)
        temp_c = target_temp * self.std_c + self.mean_c
        delta_c = torch.zeros_like(temp_c)
        delta_c[:, 1:, :] = temp_c[:, 1:, :] - temp_c[:, :-1, :]

        deriv_mask = torch.zeros_like(active_mask)
        deriv_mask[:, 1:, :] = active_mask[:, 1:, :] * active_mask[:, :-1, :]

        delta_norm = torch.where(
            deriv_mask > 0.5,
            (delta_c - self.mean_d) / self.std_d,
            torch.zeros_like(delta_c),
        )

        slope_sq_err = ((x_slope - delta_norm) ** 2) * deriv_mask
        denom_deriv = deriv_mask.sum().clamp(min=1.0)
        loss_deriv = slope_sq_err.sum() / denom_deriv

        total_loss = loss_level + self.lambda_deriv * loss_deriv
        return total_loss, loss_level, loss_deriv


def train_derivative_model(
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    lambda_deriv: float = 0.5,
    max_epochs: int = 60,
    patience: int = 12,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("TRUSTLOOP Phase 4.1.4 Stage 2.5: Strategy B Temporal Derivative Auxiliary Head")
    print(f"Configuration: Seed = {seed}, Lambda_Deriv = {lambda_deriv}, Max Epochs = {max_epochs if not smoke_test else 2}")
    print("=" * 80)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    # 1. Load data
    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)
    with open(PROCESSED_DIR / "derivative_normalization_parameters.json", "r", encoding="utf-8") as f:
        deriv_params = json.load(f)

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]

    X_normed = normalize_tensors(X_raw, norm_params)
    train_tensor = X_normed[train_mask]
    val_tensor = X_normed[val_mask]

    print(f"Loaded Dataset: Train Windows = {len(train_tensor)}, Val Windows = {len(val_tensor)}")

    # 2. Build model
    model = DualHeadTCNSequenceAutoencoder(in_channels=8, hidden_channels=24, latent_dim=8)
    param_count = model.count_parameters()
    print(f"Model: DualHeadTCNSequenceAutoencoder(latent_dim=8)")
    print(f"Trainable Parameters: {param_count:,} (+675 params vs reference TCN-D8)")

    loss_fn = MaskAwareDualHeadLoss(norm_params, deriv_params, lambda_deriv=lambda_deriv)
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

    epochs_to_run = 2 if smoke_test else max_epochs

    history = {
        "epoch": [],
        "train_total_loss": [],
        "train_level_loss": [],
        "train_deriv_loss": [],
        "val_total_loss": [],
        "val_level_loss": [],
        "val_deriv_loss": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    start_time = time.time()

    print("\nBeginning Training Loop...")
    for epoch in range(1, epochs_to_run + 1):
        model.train()
        tot_loss, tot_lvl, tot_drv = 0.0, 0.0, 0.0
        n_samples = 0

        for (batch,) in train_loader:
            optimizer.zero_grad()
            lvl, slp, z = model(batch)
            loss, l_lvl, l_drv = loss_fn(lvl, slp, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = len(batch)
            tot_loss += loss.item() * bs
            tot_lvl += l_lvl.item() * bs
            tot_drv += l_drv.item() * bs
            n_samples += bs

        ep_tr_total = tot_loss / n_samples
        ep_tr_lvl = tot_lvl / n_samples
        ep_tr_drv = tot_drv / n_samples

        # Validation pass
        model.eval()
        v_loss, v_lvl, v_drv = 0.0, 0.0, 0.0
        v_samples = 0
        with torch.no_grad():
            for (batch,) in val_loader:
                lvl, slp, z = model(batch)
                loss, l_lvl, l_drv = loss_fn(lvl, slp, batch)
                bs = len(batch)
                v_loss += loss.item() * bs
                v_lvl += l_lvl.item() * bs
                v_drv += l_drv.item() * bs
                v_samples += bs

        ep_v_total = v_loss / v_samples
        ep_v_lvl = v_lvl / v_samples
        ep_v_drv = v_drv / v_samples
        cur_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(ep_v_total)

        history["epoch"].append(epoch)
        history["train_total_loss"].append(float(ep_tr_total))
        history["train_level_loss"].append(float(ep_tr_lvl))
        history["train_deriv_loss"].append(float(ep_tr_drv))
        history["val_total_loss"].append(float(ep_v_total))
        history["val_level_loss"].append(float(ep_v_lvl))
        history["val_deriv_loss"].append(float(ep_v_drv))
        history["lr"].append(float(cur_lr))

        if ep_v_total < best_val_loss:
            best_val_loss = ep_v_total
            best_epoch = epoch
            best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            tag = " [BEST]"
        else:
            patience_counter += 1
            tag = f" (patience {patience_counter}/{patience})"

        if epoch % 5 == 0 or tag.startswith(" [BEST") or smoke_test:
            print(f"Epoch {epoch:2d}/{epochs_to_run:2d} | Train: {ep_tr_total:.4f} (Lvl {ep_tr_lvl:.4f}, Drv {ep_tr_drv:.4f}) | Val: {ep_v_total:.4f} (Lvl {ep_v_lvl:.4f}, Drv {ep_v_drv:.4f}) | LR: {cur_lr:.6f}{tag}")

        if patience_counter >= patience and not smoke_test:
            print(f"Early stopping at epoch {epoch}. Restoring best checkpoint from epoch {best_epoch}.")
            break

    duration = time.time() - start_time
    print(f"\nTraining completed in {duration:.2f}s ({epoch} epochs).")
    print(f"Best Checkpoint: Epoch {best_epoch} (Val Loss: {best_val_loss:.6f})")

    if not smoke_test:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ckpt_path = OUTPUT_DIR / "best_checkpoint.pt"
        torch.save({
            "epoch": best_epoch,
            "model_state_dict": best_state_dict,
            "val_loss": best_val_loss,
            "latent_dim": 8,
            "lambda_deriv": lambda_deriv,
            "strategy": "Strategy_B_Temporal_Derivative_Auxiliary_Head",
            "initialization_policy": "scratch_seed_42",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, ckpt_path)

        config = {
            "model_name": "ssl_tcn_d8_derivative_v1_0_0",
            "architecture": "DualHeadTCNSequenceAutoencoder",
            "latent_dim": 8,
            "parameters": param_count,
            "lambda_deriv": lambda_deriv,
            "strategy": "Strategy_B_Temporal_Derivative_Auxiliary_Head",
            "initialization_policy": "scratch_seed_42",
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val_loss),
            "best_val_level_loss": float(history["val_level_loss"][best_epoch - 1]),
            "best_val_deriv_loss": float(history["val_deriv_loss"][best_epoch - 1]),
            "total_epochs": epoch,
            "training_duration_seconds": round(duration, 2),
            "seed": seed,
        }
        with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        with open(OUTPUT_DIR / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # Build manifest
        manifest_files = {}
        for fname in ["best_checkpoint.pt", "config.json", "history.json"]:
            fpath = OUTPUT_DIR / fname
            manifest_files[fname] = {
                "size_bytes": os.path.getsize(fpath),
                "sha256": compute_sha256(fpath),
            }
        manifest = {
            "version": "ssl_tcn_d8_derivative_v1_0_0",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "files": manifest_files,
        }
        with open(OUTPUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"Saved all artifacts to: {OUTPUT_DIR}")
        print(f"Manifest written with {len(manifest_files)} verified files.")

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "duration": duration,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run 2-epoch smoke test")
    parser.add_argument("--lambda-deriv", type=float, default=0.5, help="Derivative loss weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train_derivative_model(
        seed=args.seed,
        lambda_deriv=args.lambda_deriv,
        smoke_test=args.smoke_test,
    )


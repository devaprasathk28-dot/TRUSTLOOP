"""TRUSTLOOP Phase 4.1.4 Stage 2.4: Session-Aware Balanced Temporal Sampling Training Script.

Trains TCNSequenceAutoencoder (D=8) using Strategy A:
- 50% Stable Equilibrium (16 windows/batch)
- 25% Gradual Thermal Ramps (8 windows/batch)
- 25% Dynamic Transitions & High-Variance (8 windows/batch)
- Square-root dampened hierarchical session sampling to prevent session domination.
- Preserves identical architecture, loss function, optimizer, and seeds.
- Outputs into: models/ssl_tcn_d8_balanced_v1_0_0/
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler, TensorDataset

from app.ssl_tcn import (
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
OUTPUT_DIR = ROOT_DIR / "models" / "ssl_tcn_d8_balanced_v1_0_0"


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


class SessionAwareStratumSampler:
    """Hierarchical session-aware sampler for a single mutually exclusive stratum."""

    def __init__(self, df: pd.DataFrame, stratum_name: str):
        self.sub_df = df[df["stratum"] == stratum_name].copy()
        self.sessions = np.array(self.sub_df["session_id"].unique())
        self.session_windows = {
            s: self.sub_df[self.sub_df["session_id"] == s]["local_train_idx"].values
            for s in self.sessions
        }
        counts = np.array([len(self.session_windows[s]) for s in self.sessions], dtype=np.float64)
        # Square-root frequency dampening across sessions
        weights = np.sqrt(counts)
        self.session_probs = weights / weights.sum()

    def sample(self, n: int, rng: np.random.Generator) -> Tuple[List[int], List[int]]:
        chosen_sessions = rng.choice(self.sessions, size=n, p=self.session_probs)
        chosen_indices = [int(rng.choice(self.session_windows[s])) for s in chosen_sessions]
        return chosen_indices, chosen_sessions.tolist()


class SessionAwareBalancedBatchSampler(Sampler[List[int]]):
    """Yields balanced batches: 16 Equilibrium, 8 Ramps, 8 Transitions with session dampening."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        batches_per_epoch: int = 18,
        seed: int = 42,
    ):
        super().__init__()
        self.train_df = train_df
        self.batches_per_epoch = batches_per_epoch
        self.seed = seed
        self.epoch = 0

        self.sampler_dyn = SessionAwareStratumSampler(train_df, "Dynamic_Transition")
        self.sampler_ramp = SessionAwareStratumSampler(train_df, "Gradual_Ramp")
        self.sampler_eq = SessionAwareStratumSampler(train_df, "Stable_Equilibrium")

        self.last_epoch_session_log: List[int] = []
        self.last_epoch_window_log: List[int] = []

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.default_rng(self.seed + self.epoch * 1000)
        self.last_epoch_session_log.clear()
        self.last_epoch_window_log.clear()

        for _ in range(self.batches_per_epoch):
            w_dyn, s_dyn = self.sampler_dyn.sample(8, rng)
            w_ramp, s_ramp = self.sampler_ramp.sample(8, rng)
            w_eq, s_eq = self.sampler_eq.sample(16, rng)

            batch = w_dyn + w_ramp + w_eq
            # Shuffle within the batch so models don't learn batch-internal positional order
            rng.shuffle(batch)

            self.last_epoch_window_log.extend(batch)
            self.last_epoch_session_log.extend(s_dyn + s_ramp + s_eq)

            yield batch

    def __len__(self) -> int:
        return self.batches_per_epoch


def classify_strata(
    X_raw: np.ndarray,
    train_mask: np.ndarray,
    manifest_df: pd.DataFrame,
    norm_params: Dict[str, Any],
) -> pd.DataFrame:
    train_indices = np.where(train_mask)[0]
    mean_c = norm_params["global_temperature"]["mean_c"]
    std_c = norm_params["global_temperature"]["std_c"]

    records = []
    for local_idx, global_idx in enumerate(train_indices):
        win = X_raw[global_idx]
        temps_norm = win[:, :3]
        masks = win[:, 3:6]
        has_s3 = win[0, 6]
        temps_c = temps_norm * std_c + mean_c
        valid_mask = (masks == 1.0)

        drifts, stds = [], []
        for s in range(3):
            if not (s == 2 and has_s3 == 0.0):
                m = valid_mask[:, s]
                if m.sum() > 1:
                    tc = temps_c[m, s]
                    drifts.append(abs(tc[-1] - tc[0]))
                    stds.append(np.std(tc))
        max_d = max(drifts) if drifts else 0.0
        max_s = max(stds) if stds else 0.0

        # Mutually exclusive priority hierarchy
        if max_d > 0.20 or max_s > 0.05:
            stratum = "Dynamic_Transition"
        elif max_d > 0.05 or max_s > 0.015:
            stratum = "Gradual_Ramp"
        else:
            stratum = "Stable_Equilibrium"

        records.append({
            "local_train_idx": local_idx,
            "global_idx": global_idx,
            "window_id": manifest_df.iloc[global_idx]["window_id"],
            "session_id": int(manifest_df.iloc[global_idx]["session_id"]),
            "has_sensor_3": int(has_s3),
            "max_drift": float(max_d),
            "max_std": float(max_s),
            "stratum": stratum,
        })

    return pd.DataFrame(records)


def train_balanced_d8(
    seed: int = 42,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_epochs: int = 60,
    patience: int = 12,
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print("TRUSTLOOP Phase 4.1.4 Stage 2.4: Strategy A Balanced Temporal Sampling (TCN-D8)")
    print("=" * 80)

    torch.manual_seed(seed)
    np.random.seed(seed)

    # 1. Load data
    with open(PROCESSED_DIR / "normalization_parameters.json", "r", encoding="utf-8") as f:
        norm_params = json.load(f)

    comb = np.load(PROCESSED_DIR / "windows_combined.npz")
    X_raw = comb["X"]
    train_mask = comb["train_mask"]
    val_mask = comb["val_mask"]
    manifest_df = pd.read_csv(PROCESSED_DIR / "window_manifest.csv")

    X_normed = normalize_tensors(X_raw, norm_params)
    train_tensor = X_normed[train_mask]
    val_tensor = X_normed[val_mask]

    # Classify mutually exclusive training strata
    train_df = classify_strata(X_raw, train_mask, manifest_df, norm_params)
    print("\nTraining Stratification (Mutually Exclusive Hierarchy):")
    for st, count in train_df["stratum"].value_counts().items():
        print(f"  {st:20s}: {count:3d} windows ({count/len(train_df)*100:.2f}%)")

    # 2. Build model
    model = TCNSequenceAutoencoder(latent_dim=8)
    param_count = model.count_parameters()
    print(f"\nModel: TCNSequenceAutoencoder(latent_dim=8)")
    print(f"Parameters: {param_count:,} (Identical to reference TCN-D8)")

    loss_fn = MaskAwareReconstructionLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    batch_sampler = SessionAwareBalancedBatchSampler(train_df, batches_per_epoch=18, seed=seed)
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_sampler=batch_sampler,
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
        "unique_windows_sampled": [],
        "unique_sessions_sampled": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    start_time = time.time()

    all_sampled_sessions: List[int] = []

    print("\nBeginning Balanced Sampling Training...")
    for epoch in range(1, max_epochs + 1):
        batch_sampler.set_epoch(epoch)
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

        epoch_train_loss = total_train_loss / (18 * batch_size)
        all_sampled_sessions.extend(batch_sampler.last_epoch_session_log)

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

        history["epoch"].append(epoch)
        history["train_loss"].append(float(epoch_train_loss))
        history["val_loss"].append(float(epoch_val_loss))
        history["val_mae"].append(float(epoch_val_mae))
        history["lr"].append(float(current_lr))
        history["unique_windows_sampled"].append(len(set(batch_sampler.last_epoch_window_log)))
        history["unique_sessions_sampled"].append(len(set(batch_sampler.last_epoch_session_log)))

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
    print(f"\nTraining completed in {total_duration:.2f}s ({epoch} epochs).")
    print(f"Best Checkpoint: Epoch {best_epoch} (Val Loss: {best_val_loss:.6f})")

    # Save artifacts into dedicated directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_path = OUTPUT_DIR / "best_checkpoint.pt"
    torch.save({
        "epoch": best_epoch,
        "model_state_dict": best_state_dict,
        "val_loss": best_val_loss,
        "latent_dim": 8,
        "strategy": "Strategy_A_Session_Aware_Balanced_Sampling",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }, best_path)

    config = {
        "model_name": "ssl_tcn_d8_balanced_v1_0_0",
        "latent_dim": 8,
        "parameters": param_count,
        "strategy": "Strategy_A_Session_Aware_Balanced_Sampling",
        "batch_composition": {
            "stable_equilibrium": 16,
            "gradual_ramps": 8,
            "dynamic_transitions": 8,
        },
        "session_diversity_damping": "square_root_frequency",
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "total_epochs": epoch,
        "training_duration_seconds": round(total_duration, 2),
        "seed": seed,
    }
    with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with open(OUTPUT_DIR / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Session exposure statistics across entire training run
    sess_series = pd.Series(all_sampled_sessions).value_counts()
    sess_summary = {int(k): int(v) for k, v in sess_series.items()}
    with open(OUTPUT_DIR / "session_exposure.json", "w", encoding="utf-8") as f:
        json.dump({
            "total_window_draws": len(all_sampled_sessions),
            "session_draw_counts": sess_summary,
            "max_session_share_pct": round(float(sess_series.iloc[0] / len(all_sampled_sessions) * 100), 2),
            "top_session_id": int(sess_series.index[0]),
        }, f, indent=2)

    # Build manifest
    manifest_files = {}
    for fname in ["best_checkpoint.pt", "config.json", "history.json", "session_exposure.json"]:
        fpath = OUTPUT_DIR / fname
        manifest_files[fname] = {
            "size_bytes": os.path.getsize(fpath),
            "sha256": compute_sha256(fpath),
        }
    manifest = {
        "version": "ssl_tcn_d8_balanced_v1_0_0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": manifest_files,
    }
    with open(OUTPUT_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nSaved all artifacts to: {OUTPUT_DIR}")
    print(f"Manifest written with {len(manifest_files)} verified files.")

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "duration": total_duration,
        "manifest": manifest,
    }


if __name__ == "__main__":
    train_balanced_d8()


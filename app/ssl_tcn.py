"""TRUSTLOOP Phase 4.1.4: Masked Sequence Autoencoder & Self-Supervised TCN Encoder.

Provides:
1. CausalConv1d: Strict causal 1D convolution with left-side padding and zero lookahead.
2. TemporalBlock: Dilated causal residual block with normalization and activation.
3. TCNEncoder: Multi-scale causal temporal convolutional encoder projecting (B, 8, 30) -> (B, 16).
4. TCNDecoder: Causal temporal convolutional decoder expanding latent code (B, 16) -> (B, 3, 30).
5. TCNSequenceAutoencoder: End-to-end self-supervised sequence autoencoder.
6. MaskAwareReconstructionLoss: Normalized MSE strictly over valid sensor observations.
7. TelemetryDataset: PyTorch Dataset loading processed windows from ssl_v1_0_0.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# 1. Causal Convolution & Temporal Residual Blocks
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Causal 1D Convolution with strict left-side padding.
    
    Ensures output at timestep t depends strictly on inputs at timesteps <= t.
    Zero future leakage is mathematically guaranteed by padding only the left side.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input shape: (B, C, T) -> Output shape: (B, C_out, T)."""
        # Pad left side by left_padding timesteps, right side by 0
        x_padded = F.pad(x, (self.left_padding, 0))
        return self.conv(x_padded)


class CausalLayerNorm1d(nn.Module):
    """Channel-wise Layer Normalization evaluated independently per timestep.
    
    Standard GroupNorm or BatchNorm on 3D (B, C, T) tensors pools statistics across
    both channel and temporal dimensions, introducing future information leakage
    (e.g., timestep 10 depends on timesteps 11-29).
    
    CausalLayerNorm1d transposes (B, C, T) -> (B, T, C), applies LayerNorm across
    channels at each timestep t independently, and transposes back to (B, C, T).
    This guarantees zero cross-timestep statistical pooling and strict temporal causality:
    output at timestep t depends strictly and exclusively on inputs at timestep t.
    """

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Input: (B, C, T) -> Output: (B, C, T)."""
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class TemporalBlock(nn.Module):
    """Residual Temporal Block comprising two dilated causal convolutions with CausalLayerNorm1d.
    
    Uses per-timestep channel LayerNorm for strict causality, GELU activation, and
    a 1x1 conv residual shortcut if in_channels != out_channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.norm1 = CausalLayerNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.norm2 = CausalLayerNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)

        self.shortcut = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.final_act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual skip connection."""
        res = self.shortcut(x)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        out = self.drop1(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act2(out)
        out = self.drop2(out)

        return self.final_act(out + res)


# ---------------------------------------------------------------------------
# 2. TCN Encoder & Decoder
# ---------------------------------------------------------------------------

class TCNEncoder(nn.Module):
    """Causal Temporal Convolutional Network Encoder.
    
    Transforms (B, 8, 30) sequence tensor into compact latent vector (B, D=16).
    Receptive field with kernel=3, dilations=[1, 2, 4, 8] spans 31 timesteps,
    guaranteeing full 30-step window coverage without lookahead.
    """

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 24,
        latent_dim: int = 16,
        kernel_size: int = 3,
        dilations: Tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.05,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        self.kernel_size = kernel_size
        self.dilations = dilations

        layers = []
        c_in = in_channels
        for d in dilations:
            layers.append(
                TemporalBlock(
                    in_channels=c_in,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
            )
            c_in = hidden_channels
        self.tcn_backbone = nn.Sequential(*layers)

        # Causal temporal pooling: evaluate representation at the terminal timestep (t=29)
        # Because every layer is strictly causal, state at t=29 summarizes past [0..29].
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, latent_dim),
        )

    def compute_receptive_field(self) -> int:
        """Compute the theoretical receptive field in timesteps."""
        # Each TemporalBlock contains 2 causal convolutions with kernel_size k and dilation d
        rf = 1
        for d in self.dilations:
            rf += 2 * (self.kernel_size - 1) * d
        return rf

    @staticmethod
    def mask_invalid_inputs(x: torch.Tensor) -> torch.Tensor:
        """Explicitly zeroes out temperature values for invalid or absent sensors.
        
        Guarantees that changing an invalid sensor temperature value (with validity mask=0)
        or providing arbitrary data for absent Sensor 3 (with has_sensor_3=0) cannot
        influence intermediate representations or the terminal latent code.
        
        Args:
            x: Input tensor of shape (B, 8, T).
        Returns:
            gated_x: Input tensor with invalid temperatures strictly zeroed.
        """
        # Channel 0: s1, Channel 3: m1
        s1 = x[:, 0:1, :] * x[:, 3:4, :]
        # Channel 1: s2, Channel 4: m2
        s2 = x[:, 1:2, :] * x[:, 4:5, :]
        # Channel 2: s3, Channel 5: m3, Channel 6: has_s3
        s3 = x[:, 2:3, :] * (x[:, 5:6, :] * x[:, 6:7, :])
        # Remaining channels: m1 (3), m2 (4), m3 (5), has_s3 (6), dt (7)
        aux = x[:, 3:8, :]
        return torch.cat([s1, s2, s3, aux], dim=1)

    def extract_sequence_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract intermediate temporal sequence features of shape (B, hidden_channels, T).
        
        Useful for causal invariance auditing and sequence-level evaluations.
        """
        if x.dim() == 3 and x.shape[1] == 30 and x.shape[2] == self.in_channels:
            x = x.transpose(1, 2)  # (B, 30, 8) -> (B, 8, 30)

        x_gated = self.mask_invalid_inputs(x)
        return self.tcn_backbone(x_gated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape (B, 8, 30) or (B, 30, 8).
        Returns:
            z: Latent representation of shape (B, latent_dim).
        """
        feats = self.extract_sequence_features(x)  # (B, hidden_channels, 30)
        # Extract terminal causal timestep t=29
        terminal_features = feats[:, :, -1]  # (B, hidden_channels)
        z = self.head(terminal_features)     # (B, latent_dim)
        return z


class TCNDecoder(nn.Module):
    """Causal Temporal Convolutional Network Decoder.
    
    Reconstructs the 3 physical sensor temperature channels (B, 3, 30)
    from the latent vector z in R^(B, 16).
    """

    def __init__(
        self,
        latent_dim: int = 16,
        hidden_channels: int = 24,
        out_channels: int = 3,
        sequence_length: int = 30,
        kernel_size: int = 3,
        dilations: Tuple[int, ...] = (4, 2, 1),
        dropout: float = 0.05,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.sequence_length = sequence_length

        # Project latent vector to temporal sequence base
        self.fc_expand = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * sequence_length),
            nn.GELU(),
        )

        layers = []
        c_in = hidden_channels
        for d in dilations:
            layers.append(
                TemporalBlock(
                    in_channels=c_in,
                    out_channels=hidden_channels,
                    kernel_size=kernel_size,
                    dilation=d,
                    dropout=dropout,
                )
            )
            c_in = hidden_channels
        self.decoder_backbone = nn.Sequential(*layers)

        # Final projection to 3 target channels (Sensor 1, Sensor 2, Sensor 3)
        self.out_conv = nn.Conv1d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            z: Latent vector of shape (B, latent_dim).
        Returns:
            x_hat: Reconstructed temperatures of shape (B, 3, 30).
        """
        B = z.shape[0]
        base = self.fc_expand(z).view(B, self.hidden_channels, self.sequence_length)
        feats = self.decoder_backbone(base)
        x_hat = self.out_conv(feats)  # (B, 3, 30)
        return x_hat


# ---------------------------------------------------------------------------
# 3. End-to-End Sequence Autoencoder
# ---------------------------------------------------------------------------

class TCNSequenceAutoencoder(nn.Module):
    """Complete Sequence Autoencoder combining causal TCN Encoder and Decoder."""

    def __init__(
        self,
        in_channels: int = 8,
        hidden_channels: int = 24,
        latent_dim: int = 16,
        kernel_size: int = 3,
        encoder_dilations: Tuple[int, ...] = (1, 2, 4, 8),
        decoder_dilations: Tuple[int, ...] = (4, 2, 1),
        dropout: float = 0.05,
        hardware_mode: str = "shared",
    ):
        super().__init__()
        self.hardware_mode = hardware_mode
        self.encoder = TCNEncoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            kernel_size=kernel_size,
            dilations=encoder_dilations,
            dropout=dropout,
        )
        self.decoder = TCNDecoder(
            latent_dim=latent_dim,
            hidden_channels=hidden_channels,
            out_channels=3,
            sequence_length=30,
            kernel_size=kernel_size,
            dilations=decoder_dilations,
            dropout=dropout,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract latent representation z in R^(B, 16)."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct temperature channels from latent z."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (x_hat, z).
        
        Args:
            x: Input tensor of shape (B, 8, 30) or (B, 30, 8).
        Returns:
            x_hat: Reconstructed temperatures of shape (B, 30, 3).
            z: Latent embedding of shape (B, 16).
        """
        # Ensure (B, 8, 30)
        if x.dim() == 3 and x.shape[1] == 30 and x.shape[2] == 8:
            x_in = x.transpose(1, 2)
        else:
            x_in = x

        z = self.encoder(x_in)
        x_hat_channels_first = self.decoder(z)       # (B, 3, 30)
        x_hat = x_hat_channels_first.transpose(1, 2)  # (B, 30, 3)
        return x_hat, z

    def count_parameters(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 4. Mask-Aware Reconstruction Loss
# ---------------------------------------------------------------------------

class MaskAwareReconstructionLoss(nn.Module):
    """Calculates Mean Squared Error strictly over valid sensor positions.
    
    Formula:
        L_masked = sum(M * (X - X_hat)^2) / max(sum(M), epsilon)
    
    Where:
        X: Ground truth temperatures of shape (B, 30, 3)
        X_hat: Reconstructed temperatures of shape (B, 30, 3)
        M: Validity mask of shape (B, 30, 3) derived from channels 3, 4, 5, 6:
           - M[:, :, 0] = s1_valid (channel 3)
           - M[:, :, 1] = s2_valid (channel 4)
           - M[:, :, 2] = s3_valid * has_sensor_3 (channel 5 * channel 6)
    """

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    @staticmethod
    def extract_target_and_mask(
        raw_windows: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract target temperatures X and target mask M from raw (B, 30, 8) tensor.
        
        Args:
            raw_windows: (B, 30, 8) or (B, 8, 30) tensor.
        Returns:
            X_targets: (B, 30, 3) target temperatures.
            M_masks: (B, 30, 3) boolean validity masks in {0.0, 1.0}.
        """
        if raw_windows.dim() == 3 and raw_windows.shape[1] == 8 and raw_windows.shape[2] == 30:
            windows = raw_windows.transpose(1, 2)
        else:
            windows = raw_windows

        # Channels 0, 1, 2: temperatures
        X_targets = windows[:, :, 0:3]

        # Channels 3, 4, 5: individual validity masks
        # Channel 6: has_sensor_3 flag
        s1_mask = windows[:, :, 3:4]
        s2_mask = windows[:, :, 4:5]
        s3_mask = windows[:, :, 5:6]
        has_s3 = windows[:, :, 6:7]

        # In two-sensor mode, has_s3 is 0.0, which zeroes out s3 target mask completely
        s3_effective_mask = s3_mask * has_s3

        M_masks = torch.cat([s1_mask, s2_mask, s3_effective_mask], dim=2)
        return X_targets, M_masks

    def forward(
        self,
        x_hat: torch.Tensor,
        raw_windows: torch.Tensor,
        artificial_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute masked reconstruction loss.
        
        Args:
            x_hat: Predicted temperatures (B, 30, 3).
            raw_windows: Original telemetry tensor (B, 30, 8).
            artificial_mask: Optional boolean tensor of shape (B, 30, 3) indicating
                             positions retained during SSL masked-autoencoding experiments.
        Returns:
            loss: Scalar tensor representing mean squared error over valid targets.
        """
        targets, base_masks = self.extract_target_and_mask(raw_windows)

        if artificial_mask is not None:
            # Reconstruct only positions that are BOTH physically valid and designated as targets
            effective_mask = base_masks * artificial_mask
        else:
            effective_mask = base_masks

        valid_count = torch.sum(effective_mask)

        # If zero valid observations exist in the entire batch, return stable 0.0
        if valid_count < 1.0:
            return torch.tensor(0.0, device=x_hat.device, dtype=x_hat.dtype, requires_grad=True)

        squared_errors = (targets - x_hat) ** 2
        masked_squared_errors = squared_errors * effective_mask
        loss = torch.sum(masked_squared_errors) / valid_count
        return loss

    def compute_mae(
        self,
        x_hat: torch.Tensor,
        raw_windows: torch.Tensor,
    ) -> torch.Tensor:
        """Compute Mean Absolute Error strictly over valid positions for evaluation."""
        targets, base_masks = self.extract_target_and_mask(raw_windows)
        valid_count = torch.sum(base_masks)
        if valid_count < 1.0:
            return torch.tensor(0.0, device=x_hat.device, dtype=x_hat.dtype)
        abs_errors = torch.abs(targets - x_hat) * base_masks
        return torch.sum(abs_errors) / valid_count


# ---------------------------------------------------------------------------
# 5. Telemetry PyTorch Dataset
# ---------------------------------------------------------------------------

class TelemetryWindowDataset(Dataset):
    """PyTorch Dataset loading preprocessed non-overlapping windows."""

    def __init__(self, npz_path: str, split_indices: np.ndarray):
        data = np.load(npz_path)
        self.windows = torch.from_numpy(data["X"][split_indices]).float()

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.windows[idx]


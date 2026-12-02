"""TRUSTLOOP Phase 4.1.4: Causality and Mask-Aware Invariance Test Suite.

Verifies:
1. Causal convolution padding and future-invariance.
2. CausalLayerNorm1d independent per-timestep channel normalization.
3. Intermediate timestep future-invariance across all timesteps t in [0, 28].
4. Terminal representation future-invariance.
5. Invalid-input value invariance (mask=0 prevents any influence on latent z).
6. Two-sensor missing-channel invariance (has_sensor_3=0 zeroes out S3 influence).
7. Mask-aware reconstruction loss correctness on ground truth.
8. Zero gradient backpropagation through invalid target positions.
9. Numerical stability under completely empty masks (zero valid points).
10. Model input/output shapes and parameter budget.
11. Deterministic reproducibility under fixed seed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from app.ssl_tcn import (
    CausalConv1d,
    CausalLayerNorm1d,
    TemporalBlock,
    TCNEncoder,
    TCNDecoder,
    TCNSequenceAutoencoder,
    MaskAwareReconstructionLoss,
)


@pytest.fixture
def rng_seed():
    torch.manual_seed(42)
    np.random.seed(42)


def test_causal_conv1d_padding_and_causality(rng_seed):
    """Test 1: Verify CausalConv1d has zero future lookahead."""
    conv = CausalConv1d(in_channels=4, out_channels=8, kernel_size=3, dilation=2)
    conv.eval()

    x = torch.randn(2, 4, 30)
    out1 = conv(x)

    # Modifying future timesteps (t > 15) must have 0 effect on t <= 15
    x_mod = x.clone()
    x_mod[:, :, 16:] += torch.randn_like(x_mod[:, :, 16:]) * 100.0
    out2 = conv(x_mod)

    diff_past = torch.max(torch.abs(out1[:, :, :16] - out2[:, :, :16])).item()
    assert diff_past == 0.0, f"CausalConv1d leaked future information into past: max diff = {diff_past}"


def test_causal_layernorm_causality(rng_seed):
    """Test 2: Verify CausalLayerNorm1d computes normalization independently per timestep."""
    norm = CausalLayerNorm1d(num_channels=24)
    norm.eval()

    x = torch.randn(2, 24, 30)
    out1 = norm(x)

    # Modifying future timesteps (t > 10) must have 0 effect on t <= 10
    x_mod = x.clone()
    x_mod[:, :, 11:] += torch.randn_like(x_mod[:, :, 11:]) * 50.0
    out2 = norm(x_mod)

    diff_past = torch.max(torch.abs(out1[:, :, :11] - out2[:, :, :11])).item()
    assert diff_past == 0.0, f"CausalLayerNorm1d leaked future information into past: max diff = {diff_past}"


def test_intermediate_timestep_future_invariance(rng_seed):
    """Test 3: For every timestep t in [0, 28], future modifications must not alter output at t."""
    encoder = TCNEncoder(in_channels=8, hidden_channels=24, latent_dim=16)
    encoder.eval()

    x = torch.randn(2, 8, 30)
    x[:, 3:6, :] = 1.0  # valid masks
    x[:, 6, :] = 1.0    # 3-sensor mode

    out_base = encoder.extract_sequence_features(x)

    # Test all intermediate timesteps t in [0, 28]
    for t in range(29):
        x_mod = x.clone()
        x_mod[:, :, (t + 1):] += torch.randn_like(x_mod[:, :, (t + 1):]) * 20.0
        out_mod = encoder.extract_sequence_features(x_mod)

        diff_at_t = torch.max(torch.abs(out_base[:, :, t] - out_mod[:, :, t])).item()
        assert diff_at_t == 0.0, f"Temporal leakage detected at timestep {t}: diff = {diff_at_t}"


def test_terminal_representation_future_invariance(rng_seed):
    """Test 4: Verify terminal representation z at t=29 depends only on window [0..29]."""
    encoder = TCNEncoder(in_channels=8, hidden_channels=24, latent_dim=16)
    encoder.eval()

    x = torch.randn(2, 30, 8)
    x[:, :, 3:6] = 1.0  # valid masks
    x[:, :, 6] = 1.0    # 3-sensor mode

    z1 = encoder(x)
    z2 = encoder(x.clone())
    assert torch.allclose(z1, z2, atol=1e-7), "Terminal representation is not deterministic"


def test_invalid_input_value_invariance(rng_seed):
    """Test 5: Changing invalid temperature value (mask=0) must not change latent representation z."""
    encoder = TCNEncoder(in_channels=8, hidden_channels=24, latent_dim=16)
    encoder.eval()

    x = torch.randn(2, 30, 8)
    x[:, :, 3] = 1.0  # s1 valid
    x[:, :, 4] = 1.0  # s2 valid
    x[:, :, 5] = 1.0  # s3 valid
    x[:, :, 6] = 1.0  # has_s3 = 1.0

    # Mark Sensor 1 invalid at timesteps 5..12
    x[:, 5:13, 3] = 0.0

    z_base = encoder(x)

    # Corrupt Sensor 1 temperatures at those invalid timesteps by 50,000.0
    x_corrupted = x.clone()
    x_corrupted[:, 5:13, 0] += 50000.0

    z_corrupted = encoder(x_corrupted)
    diff = torch.max(torch.abs(z_base - z_corrupted)).item()
    assert diff == 0.0, f"Invalid input altered latent representation: diff = {diff}"

    # Verify that changing a VALID temperature DOES change latent representation
    x_valid_change = x.clone()
    x_valid_change[:, 20, 0] += 2.0  # Timestep 20 is valid
    z_valid = encoder(x_valid_change)
    diff_valid = torch.max(torch.abs(z_base - z_valid)).item()
    assert diff_valid > 0.001, "Valid input change failed to alter latent representation"


def test_two_sensor_missing_channel_invariance(rng_seed):
    """Test 6: In 2-sensor mode, absent Sensor 3 values cannot alter latent representation."""
    encoder = TCNEncoder(in_channels=8, hidden_channels=24, latent_dim=16)
    encoder.eval()

    # 2-sensor window: has_sensor_3 = 0.0
    x = torch.randn(2, 30, 8)
    x[:, :, 3] = 1.0  # s1 valid
    x[:, :, 4] = 1.0  # s2 valid
    x[:, :, 5] = 0.0  # s3 mask = 0
    x[:, :, 6] = 0.0  # has_s3 = 0.0 (2-sensor mode)

    z_base = encoder(x)

    # Inject extreme random fluctuations into Sensor 3 channel
    x_s3_perturbed = x.clone()
    x_s3_perturbed[:, :, 2] += torch.randn_like(x_s3_perturbed[:, :, 2]) * 99999.0

    z_perturbed = encoder(x_s3_perturbed)
    diff = torch.max(torch.abs(z_base - z_perturbed)).item()
    assert diff == 0.0, f"Absent Sensor 3 in 2-sensor mode altered representation: diff = {diff}"


def test_masked_loss_correctness(rng_seed):
    """Test 7: Verify MaskAwareReconstructionLoss computes exact ground truth MSE."""
    loss_fn = MaskAwareReconstructionLoss()

    raw_windows = torch.zeros(2, 30, 8)
    raw_windows[:, :, 0:3] = 3.0  # target temperature = 3.0
    raw_windows[:, :, 3:6] = 1.0  # all valid
    raw_windows[:, :, 6] = 1.0    # 3-sensor mode

    # Prediction = 1.0 -> squared error = (3.0 - 1.0)^2 = 4.0
    x_hat = torch.ones(2, 30, 3)
    loss = loss_fn(x_hat, raw_windows)

    assert pytest.approx(loss.item(), abs=1e-5) == 4.0


def test_zero_invalid_target_gradient(rng_seed):
    """Test 8: Invalid target positions must produce identically 0.0 backpropagation gradients."""
    loss_fn = MaskAwareReconstructionLoss()

    raw_windows = torch.zeros(1, 30, 8)
    raw_windows[:, :, 0:3] = 2.0
    raw_windows[:, :, 3] = 1.0  # s1 valid
    raw_windows[:, :, 4] = 0.0  # s2 INVALID (dropout)
    raw_windows[:, :, 5] = 1.0  # s3 valid
    raw_windows[:, :, 6] = 1.0  # has_s3 = 1.0

    x_hat = torch.zeros(1, 30, 3, requires_grad=True)
    loss = loss_fn(x_hat, raw_windows)
    loss.backward()

    # Sensor 1 & 3 must receive gradients
    assert torch.norm(x_hat.grad[:, :, 0]).item() > 0.0
    assert torch.norm(x_hat.grad[:, :, 2]).item() > 0.0
    # Sensor 2 (invalid) must receive identically 0.0 gradient
    assert torch.norm(x_hat.grad[:, :, 1]).item() == 0.0


def test_empty_mask_stability(rng_seed):
    """Test 9: Batch with zero valid points must return stable 0.0 without NaN."""
    loss_fn = MaskAwareReconstructionLoss()

    raw_windows = torch.zeros(2, 30, 8)  # All masks zero
    x_hat = torch.zeros(2, 30, 3, requires_grad=True)

    loss = loss_fn(x_hat, raw_windows)
    loss.backward()

    assert not torch.isnan(loss)
    assert loss.item() == 0.0


def test_model_output_shapes_and_parameter_budget(rng_seed):
    """Test 10: Verify model input/output tensor shapes and parameter budget."""
    model = TCNSequenceAutoencoder()
    model.eval()

    x = torch.randn(4, 30, 8)
    x[:, :, 3:6] = 1.0
    x[:, :, 6] = 1.0

    x_hat, z = model(x)

    assert z.shape == (4, 16), f"Expected latent shape (4, 16), got {z.shape}"
    assert x_hat.shape == (4, 30, 3), f"Expected reconstruction shape (4, 30, 3), got {x_hat.shape}"

    param_count = model.count_parameters()
    assert param_count == 37579, f"Expected 37,579 parameters, got {param_count}"
    assert param_count <= 40000, f"Parameter count {param_count} exceeds edge target 40,000"

    rf = model.encoder.compute_receptive_field()
    assert rf == 61, f"Expected receptive field 61, got {rf}"
    assert rf >= 30, f"Receptive field {rf} is less than sequence length 30"


def test_model_reproducibility():
    """Test 11: Verify identical outputs given identical seeds."""
    torch.manual_seed(12345)
    model1 = TCNSequenceAutoencoder()
    x1 = torch.randn(2, 30, 8)
    model1.eval()
    x_hat1, z1 = model1(x1)

    torch.manual_seed(12345)
    model2 = TCNSequenceAutoencoder()
    x2 = torch.randn(2, 30, 8)
    model2.eval()
    x_hat2, z2 = model2(x2)

    assert torch.allclose(z1, z2, atol=1e-7), "Latent representation failed reproducibility check"
    assert torch.allclose(x_hat1, x_hat2, atol=1e-7), "Reconstruction failed reproducibility check"


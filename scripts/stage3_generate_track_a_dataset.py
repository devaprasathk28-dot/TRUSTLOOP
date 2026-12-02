"""Stage 3 Track A: Synthetic Labeled Dataset Generator.

Generates ground-truth labeled 30-step windows (30, 8) with strict
experiment/session-level group isolation across 5 classes:
1. NORMAL: Nominal multi-sensor ambient thermal tracking.
2. REAL_EVENT: Concordant physical thermal ramp/step across all sensors with plausible lag.
3. SENSOR_FAULT: Unilateral single-sensor fault (drift, spike, or flatline).
4. NETWORK_FAULT: Packet loss / burst dropouts with invalid masking.
5. UNCERTAIN: Subtle near-threshold divergence, erratic noise, or ambiguous transients.

Guarantees:
- Strict group-level splitting by Experiment ID (Zero window or experiment leakage).
- Both 3-sensor (has_sensor_3=1) and 2-sensor (has_sensor_3=0) modes.
- Deterministic reproducibility via explicit random seeds.
- Exact channel contract matching SSL models:
  [s1_temp_c, s2_temp_c, s3_temp_c, s1_valid, s2_valid, s3_valid, has_sensor_3, dt_s]
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import sys
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd

CLASSES = ["NORMAL", "REAL_EVENT", "SENSOR_FAULT", "NETWORK_FAULT", "UNCERTAIN"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def generate_single_experiment_window(
    experiment_id: str,
    ground_truth_class: str,
    sensor_count: int,
    seed: int,
    steps: int = 30,
    dt_s: float = 2.0,
) -> Tuple[np.ndarray, dict]:
    rng = random.Random(seed)
    has_s3 = 1.0 if sensor_count == 3 else 0.0

    # Base physics
    base_temp = rng.uniform(21.0, 28.0)
    s1_cal = 0.0
    s2_cal = rng.uniform(-0.10, 0.10)
    s3_cal = rng.uniform(-0.10, 0.10) if has_s3 else 0.0
    ambient_drift_rate = rng.uniform(-0.003, 0.003)

    # Pre-allocate (30, 8)
    # channels: [s1, s2, s3, m1, m2, m3, has_s3, dt]
    window = np.zeros((steps, 8), dtype=np.float32)
    window[:, 6] = has_s3
    window[:, 7] = dt_s
    window[:, 3:5] = 1.0  # m1, m2 valid by default
    if has_s3:
        window[:, 5] = 1.0  # m3 valid

    # Physical trajectory generator
    sub_type = "nominal"

    if ground_truth_class == "NORMAL":
        sub_type = "nominal_ambient"
        for t in range(steps):
            ambient = base_temp + ambient_drift_rate * (t * dt_s)
            window[t, 0] = ambient + s1_cal + rng.gauss(0, 0.03)
            window[t, 1] = ambient + s2_cal + rng.gauss(0, 0.03)
            if has_s3:
                window[t, 2] = ambient + s3_cal + rng.gauss(0, 0.03)

    elif ground_truth_class == "REAL_EVENT":
        # Concordant heating or cooling step across all sensors
        event_mag = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 4.5)
        onset = rng.randint(5, 12)
        sub_type = f"thermal_transient_{'heating' if event_mag > 0 else 'cooling'}"
        for t in range(steps):
            ambient = base_temp + ambient_drift_rate * (t * dt_s)
            event_contrib = 0.0
            if t >= onset:
                # Sigmoidal smooth response
                tau = rng.uniform(2.5, 4.0)
                event_contrib = event_mag * (1.0 - np.exp(-(t - onset) / tau))
            window[t, 0] = ambient + event_contrib + s1_cal + rng.gauss(0, 0.03)
            # Sensors 2 and 3 have minor physical lag differences
            lag_s2 = event_contrib * rng.uniform(0.92, 0.98) if t >= onset else 0.0
            lag_s3 = event_contrib * rng.uniform(0.90, 0.96) if t >= onset else 0.0
            window[t, 1] = ambient + lag_s2 + s2_cal + rng.gauss(0, 0.03)
            if has_s3:
                window[t, 2] = ambient + lag_s3 + s3_cal + rng.gauss(0, 0.03)

    elif ground_truth_class == "SENSOR_FAULT":
        # Unilateral sensor fault
        fault_type = rng.choice(["drift", "spike", "flatline"])
        fault_sensor = rng.choice([0, 1] if not has_s3 else [0, 1, 2])
        sub_type = f"fault_{fault_type}_sensor{fault_sensor+1}"
        onset = rng.randint(6, 12)
        drift_rate = rng.choice([-1.0, 1.0]) * rng.uniform(0.10, 0.22)
        spike_val = rng.choice([-1.0, 1.0]) * rng.uniform(3.5, 6.0)
        spike_step = onset + rng.randint(2, 6)
        flatline_val = None

        for t in range(steps):
            ambient = base_temp + ambient_drift_rate * (t * dt_s)
            s_vals = [
                ambient + s1_cal + rng.gauss(0, 0.03),
                ambient + s2_cal + rng.gauss(0, 0.03),
                (ambient + s3_cal + rng.gauss(0, 0.03)) if has_s3 else 0.0,
            ]
            if t >= onset:
                if fault_type == "drift":
                    s_vals[fault_sensor] += drift_rate * (t - onset + 1)
                elif fault_type == "flatline":
                    if flatline_val is None:
                        flatline_val = s_vals[fault_sensor]
                    s_vals[fault_sensor] = flatline_val
                elif fault_type == "spike" and t == spike_step:
                    s_vals[fault_sensor] += spike_val

            window[t, 0] = s_vals[0]
            window[t, 1] = s_vals[1]
            if has_s3:
                window[t, 2] = s_vals[2]

    elif ground_truth_class == "NETWORK_FAULT":
        # Missing packets / burst loss / dropouts
        loss_type = rng.choice(["burst_drop", "intermittent_loss", "complete_loss"])
        sub_type = f"network_{loss_type}"
        onset = rng.randint(6, 12)
        for t in range(steps):
            ambient = base_temp + ambient_drift_rate * (t * dt_s)
            window[t, 0] = ambient + s1_cal + rng.gauss(0, 0.03)
            window[t, 1] = ambient + s2_cal + rng.gauss(0, 0.03)
            if has_s3:
                window[t, 2] = ambient + s3_cal + rng.gauss(0, 0.03)

            # Apply packet dropouts
            if t >= onset:
                if loss_type == "burst_drop" and onset <= t < onset + rng.randint(4, 9):
                    drop_sensor = rng.choice([0, 1, 2] if has_s3 else [0, 1])
                    window[t, drop_sensor] = 0.0
                    window[t, drop_sensor + 3] = 0.0  # mask = 0
                elif loss_type == "intermittent_loss" and rng.random() < 0.45:
                    drop_sensor = rng.choice([0, 1, 2] if has_s3 else [0, 1])
                    window[t, drop_sensor] = 0.0
                    window[t, drop_sensor + 3] = 0.0
                elif loss_type == "complete_loss" and t >= onset + 3:
                    # All sensors lose telemetry
                    window[t, :3] = 0.0
                    window[t, 3:6] = 0.0

    elif ground_truth_class == "UNCERTAIN":
        # Ambiguous edge cases: subtle near-threshold drift, high noise, or contradictory signals
        unc_type = rng.choice(["subtle_drift", "erratic_jitter", "high_ambient_edge"])
        sub_type = f"uncertain_{unc_type}"
        onset = rng.randint(8, 14)
        for t in range(steps):
            if unc_type == "high_ambient_edge":
                # High ambient operating near threshold (42C - 45C)
                ambient = base_temp + 18.0 + ambient_drift_rate * (t * dt_s)
                window[t, 0] = ambient + s1_cal + rng.gauss(0, 0.05)
                window[t, 1] = ambient + s2_cal + rng.gauss(0, 0.05)
                if has_s3:
                    window[t, 2] = ambient + s3_cal + rng.gauss(0, 0.05)
            elif unc_type == "erratic_jitter":
                # Loose wire / intermittent jitter (std 0.40C) without complete disconnect
                ambient = base_temp + ambient_drift_rate * (t * dt_s)
                s_jitter = rng.choice([0, 1] if not has_s3 else [0, 1, 2])
                window[t, 0] = ambient + s1_cal + rng.gauss(0, 0.35 if s_jitter == 0 and t >= onset else 0.03)
                window[t, 1] = ambient + s2_cal + rng.gauss(0, 0.35 if s_jitter == 1 and t >= onset else 0.03)
                if has_s3:
                    window[t, 2] = ambient + s3_cal + rng.gauss(0, 0.35 if s_jitter == 2 and t >= onset else 0.03)
            elif unc_type == "subtle_drift":
                # Drift of 0.02 C/step (barely at noise boundary)
                ambient = base_temp + ambient_drift_rate * (t * dt_s)
                s_drift = rng.choice([0, 1] if not has_s3 else [0, 1, 2])
                window[t, 0] = ambient + s1_cal + rng.gauss(0, 0.03) + (0.02 * (t - onset) if s_drift == 0 and t >= onset else 0.0)
                window[t, 1] = ambient + s2_cal + rng.gauss(0, 0.03) + (0.02 * (t - onset) if s_drift == 1 and t >= onset else 0.0)
                if has_s3:
                    window[t, 2] = ambient + s3_cal + rng.gauss(0, 0.03) + (0.02 * (t - onset) if s_drift == 2 and t >= onset else 0.0)

    meta = {
        "experiment_id": experiment_id,
        "ground_truth": ground_truth_class,
        "sub_type": sub_type,
        "sensor_count": sensor_count,
        "seed": seed,
        "mean_temp_s1": float(np.mean(window[window[:, 3] == 1, 0])) if (window[:, 3] == 1).sum() > 0 else None,
        "mean_temp_s2": float(np.mean(window[window[:, 4] == 1, 1])) if (window[:, 4] == 1).sum() > 0 else None,
        "mean_temp_s3": float(np.mean(window[window[:, 5] == 1, 2])) if has_s3 and (window[:, 5] == 1).sum() > 0 else None,
    }
    return window, meta


def build_track_a_dataset(
    total_experiments_per_class: int = 120,
    base_seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
):
    print("Generating Track A Synthetic Benchmark Dataset...")
    windows = []
    metadata = []
    exp_counter = 0

    # 1. Generate all experiments
    for cls in CLASSES:
        for i in range(total_experiments_per_class):
            exp_id = f"exp_{cls.lower()}_{i:03d}"
            # Balance 3-sensor and 2-sensor topologies 50/50
            sensor_count = 3 if i % 2 == 0 else 2
            seed = base_seed + exp_counter * 17
            win, meta = generate_single_experiment_window(exp_id, cls, sensor_count, seed)
            windows.append(win)
            metadata.append(meta)
            exp_counter += 1

    windows_arr = np.array(windows, dtype=np.float32)  # (N, 30, 8)
    df = pd.DataFrame(metadata)

    # 2. Group-Aware Disjoint Splitting by Experiment ID
    # For each class and sensor topology, partition experiments disjointly
    train_indices, val_indices, test_indices = [], [], []

    for cls in CLASSES:
        for sc in [2, 3]:
            sub = df[(df["ground_truth"] == cls) & (df["sensor_count"] == sc)]
            indices = sub.index.tolist()
            rng = random.Random(base_seed + len(indices))
            rng.shuffle(indices)

            n_total = len(indices)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)

            tr_idx = indices[:n_train]
            va_idx = indices[n_train : n_train + n_val]
            te_idx = indices[n_train + n_val :]

            train_indices.extend(tr_idx)
            val_indices.extend(va_idx)
            test_indices.extend(te_idx)

    # Sort indices
    train_indices = sorted(train_indices)
    val_indices = sorted(val_indices)
    test_indices = sorted(test_indices)

    df["split"] = "unknown"
    df.loc[train_indices, "split"] = "train"
    df.loc[val_indices, "split"] = "val"
    df.loc[test_indices, "split"] = "test"

    # Verify zero leakage across splits
    train_exps = set(df.loc[train_indices, "experiment_id"])
    val_exps = set(df.loc[val_indices, "experiment_id"])
    test_exps = set(df.loc[test_indices, "experiment_id"])

    assert len(train_exps.intersection(val_exps)) == 0, "Train-Val experiment leakage!"
    assert len(train_exps.intersection(test_exps)) == 0, "Train-Test experiment leakage!"
    assert len(val_exps.intersection(test_exps)) == 0, "Val-Test experiment leakage!"

    # Save outputs
    out_dir = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "track_a_windows.npz",
        windows=windows_arr,
        train_indices=np.array(train_indices),
        val_indices=np.array(val_indices),
        test_indices=np.array(test_indices),
    )
    df.to_csv(out_dir / "track_a_manifest.csv", index=False)

    print("\nDataset Generation Complete:")
    print(f"  Total Windows: {len(windows_arr)} (shape: {windows_arr.shape})")
    print(f"  Train Split:   {len(train_indices)} windows ({len(train_exps)} experiments)")
    print(f"  Val Split:     {len(val_indices)} windows ({len(val_exps)} experiments)")
    print(f"  Test Split:    {len(test_indices)} windows ({len(test_exps)} experiments)")
    print("\nClass distribution per split:")
    print(pd.crosstab(df["ground_truth"], df["split"]))
    print("\nSensor topology distribution per split:")
    print(pd.crosstab(df["sensor_count"], df["split"]))


if __name__ == "__main__":
    build_track_a_dataset(total_experiments_per_class=120, base_seed=42)


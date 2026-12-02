import numpy as np
import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

npz = np.load(ROOT / 'data/processed/ssl_v1_0_0/windows_combined.npz')
X = npz['X']
train_mask = npz['train_mask']
manifest_df = pd.read_csv(ROOT / 'data/processed/ssl_v1_0_0/window_manifest.csv')

train_indices = np.where(train_mask)[0]

with open(ROOT / 'data/processed/ssl_v1_0_0/normalization_parameters.json') as f:
    norm_params = json.load(f)

mean_c = norm_params['global_temperature']['mean_c']
std_c = norm_params['global_temperature']['std_c']

stats = []
for idx in train_indices:
    win = X[idx]
    temps_norm = win[:, :3]
    masks = win[:, 3:6]
    has_s3 = win[0, 6]
    temps_c = temps_norm * std_c + mean_c
    
    valid_mask = (masks == 1.0)
    drifts = []
    stds_per_sensor = []
    for s in range(3):
        if not (s == 2 and has_s3 == 0.0):
            s_mask = valid_mask[:, s]
            if s_mask.sum() > 1:
                s_valid_temps = temps_c[s_mask, s]
                drifts.append(abs(s_valid_temps[-1] - s_valid_temps[0]))
                stds_per_sensor.append(np.std(s_valid_temps))
    
    max_drift = max(drifts) if drifts else 0.0
    mean_std = np.mean(stds_per_sensor) if stds_per_sensor else 0.0
    
    expected_points = 30 * (3 if has_s3 == 1.0 else 2)
    valid_points = valid_mask[:, : (3 if has_s3 == 1.0 else 2)].sum()
    has_dropouts = bool(valid_points < expected_points)
    
    stats.append({
        'window_id': manifest_df.iloc[idx]['window_id'],
        'session_id': manifest_df.iloc[idx]['session_id'],
        'has_sensor_3': int(has_s3),
        'max_drift': max_drift,
        'mean_std': mean_std,
        'has_dropouts': has_dropouts,
        'missing_points': int(expected_points - valid_points)
    })

train_stats_df = pd.DataFrame(stats)

def classify(row):
    d = row['max_drift']
    s = row['mean_std']
    if d <= 0.05 and s <= 0.015:
        return 'Stable Equilibrium'
    elif 0.05 < d <= 0.20:
        return 'Gradual Thermal Ramp'
    elif d > 0.20:
        return 'Faster Thermal Transition'
    elif s > 0.05:
        return 'High-Variance'
    else:
        return 'Mild Drift'

train_stats_df['stratum'] = train_stats_df.apply(classify, axis=1)

print('=== Training Windows Stratification (N=574) ===')
for stratum, count in train_stats_df['stratum'].value_counts().items():
    pct = count / len(train_stats_df) * 100
    print(f'{stratum}: {count} ({pct:.2f}%)')

print('\n=== Topology ===')
for topo, count in train_stats_df['has_sensor_3'].value_counts().items():
    pct = count / len(train_stats_df) * 100
    print(f'Sensor 3={topo}: {count} ({pct:.2f}%)')

drop_count = train_stats_df['has_dropouts'].sum()
print(f'\n=== Dropout Windows ===')
print(f'Windows with missing readings: {drop_count} ({drop_count/len(train_stats_df)*100:.2f}%)')

print(f'\n=== Sessions ===')
print(f'Total sessions in train: {train_stats_df["session_id"].nunique()}')

# Simulate 1000 random batches of size 32
np.random.seed(42)
batch_size = 32
batch_equil_pct = []
batch_fast_pct = []
for _ in range(1000):
    batch = np.random.choice(train_stats_df['stratum'].values, size=batch_size, replace=True)
    batch_equil_pct.append((batch == 'Stable Equilibrium').sum() / batch_size)
    batch_fast_pct.append((batch == 'Faster Thermal Transition').sum() / batch_size)

print(f'\n=== Batch Composition Simulation (32 windows/batch, 1000 batches) ===')
print(f'Mean Equilibrium per batch: {np.mean(batch_equil_pct)*100:.1f}% ({np.mean(batch_equil_pct)*32:.1f} windows)')
print(f'Mean Fast Transition per batch: {np.mean(batch_fast_pct)*100:.1f}% ({np.mean(batch_fast_pct)*32:.1f} windows)')
zero_fast = np.mean(np.array(batch_fast_pct) == 0) * 100
print(f'Batches with 0 Fast Transitions: {zero_fast:.1f}%')


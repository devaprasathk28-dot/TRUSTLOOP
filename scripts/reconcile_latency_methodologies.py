"""Reconcile Stage 3 vs Stage 3.1 Latency Measurements."""

import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import torch

from app.ssl_baselines import EngineeredFeaturesAdapter
from scripts.train_stage2_5_derivative import normalize_tensors

torch.set_num_threads(1)

STAGE3_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
WINDOWS_NPZ = STAGE3_DIR / "track_a_windows.npz"
data = np.load(WINDOWS_NPZ)
sample_win = data["windows"][0:1] # (1, 30, 8)
sample_win_single = data["windows"][0]

pca_3s = joblib.load(ROOT_DIR / "models" / "representation_baselines_v1_0_0" / "pca_3sensor_d16.joblib")
adapter = EngineeredFeaturesAdapter(rolling_window_size=10)

rf_b = joblib.load(STAGE3_DIR / "rf_rep_b_pca.joblib")
rf_clf = rf_b["classifier"]
rf_scaler = rf_b["scaler"]

# Timing 1: Stage 3 style (PCA + Scaler together)
pca_feat_raw = pca_3s.transform(sample_win)
pca_feat_scaled = rf_scaler.transform(pca_feat_raw)

def time_fn(fn, warmup=50, iters=2000):
    for _ in range(warmup):
        fn()
    t_ns = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        t_ns.append((t1 - t0) / 1e6)
    arr = np.array(t_ns)
    return {"p50": np.percentile(arr, 50), "p90": np.percentile(arr, 90), "p95": np.percentile(arr, 95), "p99": np.percentile(arr, 99), "mean": np.mean(arr)}

print("=== PCA EXTRACTION BENCHMARK ===")
# 1. Pure PCA transform
res_pure_pca = time_fn(lambda: pca_3s.transform(sample_win))
print(f"1. Pure PCA transform: p50={res_pure_pca['p50']:.4f} ms, p95={res_pure_pca['p95']:.4f} ms")

# 2. PCA + Scaler transform
res_pca_scaler = time_fn(lambda: rf_scaler.transform(pca_3s.transform(sample_win)))
print(f"2. PCA + Scaler transform: p50={res_pca_scaler['p50']:.4f} ms, p95={res_pca_scaler['p95']:.4f} ms")

print("\n=== CLASSIFIER INFERENCE BENCHMARK ===")
# Random Forest predict
res_rf = time_fn(lambda: rf_clf.predict(pca_feat_scaled), warmup=20, iters=500)
print(f"RF predict (1 sample): p50={res_rf['p50']:.4f} ms, p95={res_rf['p95']:.4f} ms, mean={res_rf['mean']:.4f} ms")

# Linear probe
lr_clf = joblib.load(STAGE3_DIR / "rf_rep_b_pca.joblib") # wait, let's load lr
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(np.repeat(pca_feat_scaled, 10, axis=0), np.zeros(10))
res_lr = time_fn(lambda: lr.predict(pca_feat_scaled), iters=2000)
print(f"Linear predict (1 sample): p50={res_lr['p50']:.4f} ms, p95={res_lr['p95']:.4f} ms")

print("\n=== END-TO-END PIPELINE BENCHMARK ===")
def e2e_pca_rf():
    p = pca_3s.transform(sample_win)
    s = rf_scaler.transform(p)
    return rf_clf.predict(s)

res_e2e_rf = time_fn(e2e_pca_rf, warmup=20, iters=500)
print(f"E2E (PCA + Scaler + RF): p50={res_e2e_rf['p50']:.4f} ms, p95={res_e2e_rf['p95']:.4f} ms")

def e2e_pca_lr():
    p = pca_3s.transform(sample_win)
    s = rf_scaler.transform(p)
    return lr.predict(s)

res_e2e_lr = time_fn(e2e_pca_lr, warmup=50, iters=2000)
print(f"E2E (PCA + Scaler + Linear): p50={res_e2e_lr['p50']:.4f} ms, p95={res_e2e_lr['p95']:.4f} ms")


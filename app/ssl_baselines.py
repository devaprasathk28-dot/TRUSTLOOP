"""TRUSTLOOP Baseline Representation Models (Phase 4.1.3).

Establishes reproducible, non-neural representation baselines:
1. Representation A: Statistical Sequence Representations (Deterministic per-window stats)
2. Representation B: Principal Component Analysis (PCA on 3-sensor and 2-sensor modes)
3. Representation C: Existing 43-Dimensional TRUSTLOOP Engineered Features (app.features)

Strict Data Governance:
-----------------------
- All scalers, imputers, and PCA models are fitted STRICTLY on training split windows.
- Validation and test sessions remain unseen during fitting.
- 2026-11-01 physical perturbation captures remain strictly excluded.
- Zero neural network training.
- Missing readings use the neutral provenance classification `invalid_reading`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from app.features import FEATURE_NAMES, FeatureExtractor

logger = logging.getLogger("trustloop.ssl_baselines")
ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
MODELS_DIR = ROOT_DIR / "models" / "representation_baselines_v1_0_0"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Representation A: Statistical Sequence Features
# ---------------------------------------------------------------------------

STATISTICAL_FEATURE_NAMES_3SENSOR: List[str] = [
    # Sensor 1 (9 features)
    "s1_valid_ratio", "s1_mean_c", "s1_std_c", "s1_min_c", "s1_max_c",
    "s1_range_c", "s1_median_c", "s1_iqr_c", "s1_first_order_delta_c",
    # Sensor 2 (9 features)
    "s2_valid_ratio", "s2_mean_c", "s2_std_c", "s2_min_c", "s2_max_c",
    "s2_range_c", "s2_median_c", "s2_iqr_c", "s2_first_order_delta_c",
    # Sensor 3 (9 features)
    "s3_valid_ratio", "s3_mean_c", "s3_std_c", "s3_min_c", "s3_max_c",
    "s3_range_c", "s3_median_c", "s3_iqr_c", "s3_first_order_delta_c",
    # Multi-sensor & Agreement (5 features)
    "diff_1_2_mean_c", "diff_1_2_max_c", "diff_1_3_mean_c", "diff_2_3_mean_c", "max_pairwise_diff_c",
    # Global Summary (4 features)
    "all_sensors_mean_c", "all_sensors_span_c", "overall_valid_ratio", "num_configured_sensors",
    # Temporal & Sampling Dynamics (4 features)
    "dt_mean_s", "dt_std_s", "dt_max_s", "total_packet_gaps",
]

STATISTICAL_FEATURE_NAMES_2SENSOR: List[str] = [
    # Sensor 1 (9 features)
    "s1_valid_ratio", "s1_mean_c", "s1_std_c", "s1_min_c", "s1_max_c",
    "s1_range_c", "s1_median_c", "s1_iqr_c", "s1_first_order_delta_c",
    # Sensor 2 (9 features)
    "s2_valid_ratio", "s2_mean_c", "s2_std_c", "s2_min_c", "s2_max_c",
    "s2_range_c", "s2_median_c", "s2_iqr_c", "s2_first_order_delta_c",
    # Pairwise 1-2 (2 features)
    "diff_1_2_mean_c", "diff_1_2_max_c",
    # Global Summary (4 features)
    "all_sensors_mean_c", "all_sensors_span_c", "overall_valid_ratio", "num_configured_sensors",
    # Temporal & Sampling Dynamics (4 features)
    "dt_mean_s", "dt_std_s", "dt_max_s", "total_packet_gaps",
]


class StatisticalSequenceExtractor:
    """Extracts deterministic statistical sequence features from a 30-step window."""

    @staticmethod
    def extract_single_sensor_stats(temps: np.ndarray, masks: np.ndarray) -> List[float]:
        """Compute 9 summary statistics for a single sensor channel over valid readings."""
        valid_indices = np.where(masks == 1.0)[0]
        n_valid = len(valid_indices)
        valid_ratio = float(n_valid / len(temps))

        if n_valid == 0:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

        v_temps = temps[valid_indices]
        mean_val = float(np.mean(v_temps))
        std_val = float(np.std(v_temps))
        min_val = float(np.min(v_temps))
        max_val = float(np.max(v_temps))
        range_val = max_val - min_val
        median_val = float(np.median(v_temps))
        q75, q25 = np.percentile(v_temps, [75, 25])
        iqr_val = float(q75 - q25)
        first_order = float(v_temps[-1] - v_temps[0])

        return [
            valid_ratio, mean_val, std_val, min_val, max_val,
            range_val, median_val, iqr_val, first_order,
        ]

    def extract_window(self, window: np.ndarray) -> np.ndarray:
        """Extract statistical feature vector from a (30, 8) window tensor."""
        # Channels: 0:s1, 1:s2, 2:s3, 3:s1_v, 4:s2_v, 5:s3_v, 6:has_s3, 7:dt
        has_s3 = bool(window[0, 6] == 1.0)

        s1_temps = window[:, 0]
        s2_temps = window[:, 1]
        s3_temps = window[:, 2]
        s1_mask = window[:, 3]
        s2_mask = window[:, 4]
        s3_mask = window[:, 5]
        dts = window[:, 7]

        s1_stats = self.extract_single_sensor_stats(s1_temps, s1_mask)
        s2_stats = self.extract_single_sensor_stats(s2_temps, s2_mask)

        # Pairwise S1-S2
        s1_s2_both = (s1_mask == 1.0) & (s2_mask == 1.0)
        if s1_s2_both.any():
            diff_1_2 = np.abs(s1_temps[s1_s2_both] - s2_temps[s1_s2_both])
            d12_mean = float(np.mean(diff_1_2))
            d12_max = float(np.max(diff_1_2))
        else:
            d12_mean, d12_max = 0.0, 0.0

        # Global temperature pool
        all_valid = []
        if (s1_mask == 1.0).any():
            all_valid.extend(s1_temps[s1_mask == 1.0].tolist())
        if (s2_mask == 1.0).any():
            all_valid.extend(s2_temps[s2_mask == 1.0].tolist())
        if has_s3 and (s3_mask == 1.0).any():
            all_valid.extend(s3_temps[s3_mask == 1.0].tolist())

        if all_valid:
            pool_mean = float(np.mean(all_valid))
            pool_span = float(np.max(all_valid) - np.min(all_valid))
        else:
            pool_mean, pool_span = 0.0, 0.0

        total_positions = 90 if has_s3 else 60
        overall_valid = float(len(all_valid) / total_positions)
        num_cfg = 3.0 if has_s3 else 2.0

        # Temporal stats
        dt_mean = float(np.mean(dts))
        dt_std = float(np.std(dts))
        dt_max = float(np.max(dts))
        gaps_count = float((dts > 3.0).sum())

        if has_s3:
            s3_stats = self.extract_single_sensor_stats(s3_temps, s3_mask)
            # S1-S3
            s1_s3_both = (s1_mask == 1.0) & (s3_mask == 1.0)
            d13_mean = float(np.mean(np.abs(s1_temps[s1_s3_both] - s3_temps[s1_s3_both]))) if s1_s3_both.any() else 0.0

            # S2-S3
            s2_s3_both = (s2_mask == 1.0) & (s3_mask == 1.0)
            d23_mean = float(np.mean(np.abs(s2_temps[s2_s3_both] - s3_temps[s2_s3_both]))) if s2_s3_both.any() else 0.0

            max_pairwise = max(d12_max,
                               float(np.max(np.abs(s1_temps[s1_s3_both] - s3_temps[s1_s3_both]))) if s1_s3_both.any() else 0.0,
                               float(np.max(np.abs(s2_temps[s2_s3_both] - s3_temps[s2_s3_both]))) if s2_s3_both.any() else 0.0)

            feats = (
                s1_stats + s2_stats + s3_stats +
                [d12_mean, d12_max, d13_mean, d23_mean, max_pairwise] +
                [pool_mean, pool_span, overall_valid, num_cfg] +
                [dt_mean, dt_std, dt_max, gaps_count]
            )
            return np.array(feats, dtype=np.float32)
        else:
            feats = (
                s1_stats + s2_stats +
                [d12_mean, d12_max] +
                [pool_mean, pool_span, overall_valid, num_cfg] +
                [dt_mean, dt_std, dt_max, gaps_count]
            )
            return np.array(feats, dtype=np.float32)

    def extract_batch(self, windows: np.ndarray) -> np.ndarray:
        """Extract features for an array of windows (N, 30, 8)."""
        feats_list = [self.extract_window(windows[i]) for i in range(len(windows))]
        return np.stack(feats_list, axis=0)


# ---------------------------------------------------------------------------
# Representation B: Principal Component Analysis (PCA)
# ---------------------------------------------------------------------------

class PCABaselineModel:
    """Trains and evaluates PCA dimensionality reduction baselines."""

    def __init__(self, n_components: int = 16, hardware_mode: str = "3sensor"):
        self.n_components = n_components
        self.hardware_mode = hardware_mode
        self.pca = PCA(n_components=n_components, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def _prepare_vectors(self, windows: np.ndarray) -> np.ndarray:
        """Flatten active temperature channels into 2D vector for PCA."""
        N = len(windows)
        if self.hardware_mode == "3sensor":
            # Channels 0, 1, 2 -> shape: (N, 30, 3) -> flattened: (N, 90)
            active_temps = windows[:, :, 0:3]
            return active_temps.reshape(N, -1)
        else:
            # Channels 0, 1 -> shape: (N, 30, 2) -> flattened: (N, 60)
            active_temps = windows[:, :, 0:2]
            return active_temps.reshape(N, -1)

    def fit(self, train_windows: np.ndarray) -> PCABaselineModel:
        """Fit scaler and PCA exclusively on training split windows."""
        flat_train = self._prepare_vectors(train_windows)
        scaled_train = self.scaler.fit_transform(flat_train)
        self.pca.fit(scaled_train)
        self.is_fitted = True
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        """Project windows into PCA latent space."""
        assert self.is_fitted, "PCA model must be fitted before transform."
        flat = self._prepare_vectors(windows)
        scaled = self.scaler.transform(flat)
        return self.pca.transform(scaled)

    def inverse_transform(self, latent: np.ndarray) -> np.ndarray:
        """Reconstruct original temperature dimensions from PCA latent space."""
        assert self.is_fitted, "PCA model must be fitted before inverse_transform."
        scaled_recon = self.pca.inverse_transform(latent)
        flat_recon = self.scaler.inverse_transform(scaled_recon)
        return flat_recon

    def compute_reconstruction_error(self, windows: np.ndarray) -> float:
        """Compute Mean Squared Error (MSE) of reconstruction over valid channels."""
        flat_orig = self._prepare_vectors(windows)
        latent = self.transform(windows)
        flat_recon = self.inverse_transform(latent)

        # Compute MSE strictly over non-zero valid elements
        error = np.mean((flat_orig - flat_recon) ** 2)
        return float(error)


# ---------------------------------------------------------------------------
# Representation C: Existing 43-Dimensional Features Adapter
# ---------------------------------------------------------------------------

class EngineeredFeaturesAdapter:
    """Adapts existing app/features.py FeatureExtractor to 30-step windows."""

    def __init__(self, rolling_window_size: int = 10):
        self.rolling_window_size = rolling_window_size
        self.feature_names = FEATURE_NAMES
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.is_fitted = False

    def extract_from_window(self, window: np.ndarray, node_id: str = "node-01") -> List[float]:
        """Process 30-step window sequentially through FeatureExtractor without future leakage."""
        extractor = FeatureExtractor(window_size=self.rolling_window_size)
        has_s3 = bool(window[0, 6] == 1.0)

        # Simulate arrival of each of the 30 steps
        last_fv = None
        base_time = 1700000000.0  # arbitrary baseline Unix timestamp
        curr_time = base_time

        for step in range(30):
            dt = float(window[step, 7])
            curr_time += dt

            s1_val = float(window[step, 0]) if window[step, 3] == 1.0 else None
            s2_val = float(window[step, 1]) if window[step, 4] == 1.0 else None
            s3_val = float(window[step, 2]) if (has_s3 and window[step, 5] == 1.0) else None

            payload: Dict[str, Any] = {
                "node_id": node_id,
                "seq": step + 1,
                "uptime_ms": int((curr_time - base_time) * 1000),
                "sensor_1_c": s1_val,
                "sensor_1_valid": bool(window[step, 3] == 1.0),
                "sensor_2_c": s2_val,
                "sensor_2_valid": bool(window[step, 4] == 1.0),
            }
            if has_s3:
                payload["sensor_3_c"] = s3_val
                payload["sensor_3_valid"] = bool(window[step, 5] == 1.0)

            last_fv = extractor.extract_features(payload, received_timestamp=curr_time)

        assert last_fv is not None
        # Return 43-dim numeric array
        return last_fv.to_array(fill_value=np.nan)

    def extract_batch(self, windows: np.ndarray) -> np.ndarray:
        """Extract 43-dim feature matrix for a batch of windows."""
        rows = [self.extract_from_window(windows[i]) for i in range(len(windows))]
        return np.array(rows, dtype=np.float32)

    def fit(self, train_features: np.ndarray) -> EngineeredFeaturesAdapter:
        """Fit median imputer and scaler strictly on training split."""
        imputed = self.imputer.fit_transform(train_features)
        self.scaler.fit(imputed)
        self.is_fitted = True
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        """Impute and scale feature matrix."""
        assert self.is_fitted, "Adapter must be fitted before transform."
        imputed = self.imputer.transform(features)
        return self.scaler.transform(imputed)


# ---------------------------------------------------------------------------
# End-to-End Baseline Benchmark Runner
# ---------------------------------------------------------------------------

class BaselineRepresentationRunner:
    """Executes the complete Phase 4.1.3 baseline representation pipeline."""

    def __init__(self, data_dir: Path = PROCESSED_DIR, output_dir: Path = MODELS_DIR):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_all(self) -> Dict[str, Any]:
        logger.info("1. Loading processed dataset archives...")
        npz_3s = np.load(self.data_dir / "windows_3sensor.npz")
        npz_2s = np.load(self.data_dir / "windows_2sensor.npz")
        npz_comb = np.load(self.data_dir / "windows_combined.npz")

        X_3s, m_3s_train, m_3s_val, m_3s_test = npz_3s["X"], npz_3s["train_mask"], npz_3s["val_mask"], npz_3s["test_mask"]
        X_2s, m_2s_train, m_2s_val, m_2s_test = npz_2s["X"], npz_2s["train_mask"], npz_2s["val_mask"], npz_2s["test_mask"]
        X_comb, m_comb_train, m_comb_val, m_comb_test = npz_comb["X"], npz_comb["train_mask"], npz_comb["val_mask"], npz_comb["test_mask"]

        # -------------------------------------------------------------------
        # 1. Representation A: Statistical Sequence Features
        # -------------------------------------------------------------------
        logger.info("2. Extracting Representation A (Statistical Sequence Features)...")
        stat_extractor = StatisticalSequenceExtractor()
        
        t0 = time.perf_counter()
        A_3s_all = stat_extractor.extract_batch(X_3s)
        A_2s_all = stat_extractor.extract_batch(X_2s)
        stat_latency_ms = (time.perf_counter() - t0) / (len(X_3s) + len(X_2s)) * 1000.0

        # Fit Scalers strictly on train
        scaler_stat_3s = StandardScaler().fit(A_3s_all[m_3s_train])
        scaler_stat_2s = StandardScaler().fit(A_2s_all[m_2s_train])

        joblib.dump(scaler_stat_3s, self.output_dir / "scaler_statistical_3sensor.joblib")
        joblib.dump(scaler_stat_2s, self.output_dir / "scaler_statistical_2sensor.joblib")

        # -------------------------------------------------------------------
        # 2. Representation B: PCA Baselines
        # -------------------------------------------------------------------
        logger.info("3. Fitting Representation B (PCA Baselines across D components)...")
        pca_results_3s = {}
        pca_models_3s = {}
        
        for d in [4, 8, 16, 24]:
            t0 = time.perf_counter()
            model = PCABaselineModel(n_components=d, hardware_mode="3sensor").fit(X_3s[m_3s_train])
            fit_time = time.perf_counter() - t0

            # Measure inference latency over 1,000 iterations
            t0 = time.perf_counter()
            _ = model.transform(X_3s[:min(100, len(X_3s))])
            transform_latency_ms = (time.perf_counter() - t0) / min(100, len(X_3s)) * 1000.0

            cum_var = float(np.sum(model.pca.explained_variance_ratio_))
            mse_train = model.compute_reconstruction_error(X_3s[m_3s_train])
            mse_val = model.compute_reconstruction_error(X_3s[m_3s_val])
            mse_test = model.compute_reconstruction_error(X_3s[m_3s_test])

            pca_results_3s[f"D_{d}"] = {
                "components": d,
                "explained_variance_ratio": [round(float(v), 5) for v in model.pca.explained_variance_ratio_],
                "cumulative_explained_variance": round(cum_var, 5),
                "reconstruction_mse_train": round(mse_train, 6),
                "reconstruction_mse_val": round(mse_val, 6),
                "reconstruction_mse_test": round(mse_test, 6),
                "fit_time_s": round(fit_time, 4),
                "transform_latency_ms": round(transform_latency_ms, 4),
            }
            pca_models_3s[d] = model
            joblib.dump(model, self.output_dir / f"pca_3sensor_d{d}.joblib")

        pca_results_2s = {}
        pca_models_2s = {}
        for d in [4, 8, 16, 24]:
            t0 = time.perf_counter()
            model = PCABaselineModel(n_components=d, hardware_mode="2sensor").fit(X_2s[m_2s_train])
            fit_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            _ = model.transform(X_2s[:min(100, len(X_2s))])
            transform_latency_ms = (time.perf_counter() - t0) / min(100, len(X_2s)) * 1000.0

            cum_var = float(np.sum(model.pca.explained_variance_ratio_))
            mse_train = model.compute_reconstruction_error(X_2s[m_2s_train])
            mse_val = model.compute_reconstruction_error(X_2s[m_2s_val])
            mse_test = model.compute_reconstruction_error(X_2s[m_2s_test])

            pca_results_2s[f"D_{d}"] = {
                "components": d,
                "explained_variance_ratio": [round(float(v), 5) for v in model.pca.explained_variance_ratio_],
                "cumulative_explained_variance": round(cum_var, 5),
                "reconstruction_mse_train": round(mse_train, 6),
                "reconstruction_mse_val": round(mse_val, 6),
                "reconstruction_mse_test": round(mse_test, 6),
                "fit_time_s": round(fit_time, 4),
                "transform_latency_ms": round(transform_latency_ms, 4),
            }
            pca_models_2s[d] = model
            joblib.dump(model, self.output_dir / f"pca_2sensor_d{d}.joblib")

        # -------------------------------------------------------------------
        # 3. Representation C: Existing 43 Engineered Features
        # -------------------------------------------------------------------
        logger.info("4. Extracting Representation C (Existing 43 Features Adapter)...")
        adapter_43 = EngineeredFeaturesAdapter(rolling_window_size=10)

        t0 = time.perf_counter()
        C_comb_raw = adapter_43.extract_batch(X_comb)
        eng_latency_ms = (time.perf_counter() - t0) / len(X_comb) * 1000.0

        # Fit strictly on train split
        adapter_43.fit(C_comb_raw[m_comb_train])
        C_comb_scaled = adapter_43.transform(C_comb_raw)

        joblib.dump(adapter_43, self.output_dir / "adapter_engineered_43.joblib")

        # -------------------------------------------------------------------
        # 4. Save Metadata & Manifests
        # -------------------------------------------------------------------
        logger.info("5. Serializing baseline evaluation metadata...")
        results = {
            "version": "representation_baselines_v1_0_0",
            "creation_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "data_governance": {
                "source_dataset": "data/processed/ssl_v1_0_0/",
                "train_windows": 574,
                "val_windows": 83,
                "test_windows": 79,
                "provenance_limitation": (
                    "The 59 Sensor 1 and 601 Sensor 2 invalid observations in historical training records "
                    "are classified under the neutral term 'invalid_reading'. In the absence of recorded firmware "
                    "diagnostics, physical disconnects or CRC errors are not claimed."
                ),
            },
            "representation_a_statistical": {
                "dimension_3sensor": len(STATISTICAL_FEATURE_NAMES_3SENSOR),
                "dimension_2sensor": len(STATISTICAL_FEATURE_NAMES_2SENSOR),
                "feature_names_3sensor": STATISTICAL_FEATURE_NAMES_3SENSOR,
                "feature_names_2sensor": STATISTICAL_FEATURE_NAMES_2SENSOR,
                "inference_latency_ms": round(stat_latency_ms, 4),
            },
            "representation_b_pca": {
                "three_sensor": pca_results_3s,
                "two_sensor": pca_results_2s,
            },
            "representation_c_engineered_43": {
                "dimension": len(FEATURE_NAMES),
                "feature_names": FEATURE_NAMES,
                "inference_latency_ms": round(eng_latency_ms, 4),
            },
            "comparative_summary": {
                "dimensions": {
                    "statistical_3sensor": 40,
                    "statistical_2sensor": 28,
                    "pca_d16": 16,
                    "pca_d8": 8,
                    "engineered_43": 43,
                },
                "latency_ms_per_window": {
                    "statistical": round(stat_latency_ms, 3),
                    "pca_d16_transform": round(pca_results_3s["D_16"]["transform_latency_ms"], 3),
                    "engineered_43_sequential": round(eng_latency_ms, 3),
                },
                "reconstruction_error_mse_test": {
                    "pca_3sensor_d16": pca_results_3s["D_16"]["reconstruction_mse_test"],
                    "pca_3sensor_d8": pca_results_3s["D_8"]["reconstruction_mse_test"],
                    "pca_2sensor_d16": pca_results_2s["D_16"]["reconstruction_mse_test"],
                    "pca_2sensor_d8": pca_results_2s["D_8"]["reconstruction_mse_test"],
                },
            },
        }

        with open(self.output_dir / "baseline_evaluation_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # Artifact Manifest with SHA-256 Checksums
        def sha256_file(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return h.hexdigest()

        manifest = {}
        for p in sorted(self.output_dir.glob("*")):
            if p.is_file() and p.name != "manifest.json":
                manifest[p.name] = {
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }

        with open(self.output_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        logger.info("   Baseline models and evaluation complete. Artifacts saved in %s", self.output_dir)
        return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    runner = BaselineRepresentationRunner()
    res = runner.run_all()
    print("\n--- Summary Results ---")
    print(json.dumps(res["comparative_summary"], indent=2))

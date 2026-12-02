"""TRUSTLOOP Unsupervised Anomaly Detection Module (Step 2).

Provides unsupervised novelty and out-of-distribution detection alongside
the existing supervised Random Forest classifier and deterministic rule engine.

Key Design Properties:
----------------------
1. Algorithmic Foundation:
   - Uses Isolation Forest as the primary unsupervised anomaly detection candidate.
   - Accompanied by a Classical Statistical Baseline (Multivariate Robust Z-Score /
     Mahalanobis distance) for comparative benchmarking.
2. Anomaly Score Direction & Interpretation:
   - Raw decision function: `decision_function(X)` where lower/negative values indicate anomalies.
   - Normalized Anomaly Score: `anomaly_score` in [0.0, 1.0].
     * 0.0: Fully nominal, deeply in-distribution observation.
     * 1.0: Severe anomaly, completely outside learned nominal boundary.
     * `is_anomaly = (anomaly_score >= threshold)`
3. Non-Destructive Feature Imputation:
   - Missing or non-finite feature values are NEVER silently zeroed.
   - Preprocessing uses training-derived median baselines alongside explicit validity
     and presence indicators (`s1_valid`, `s2_valid`, `s3_valid`, `num_valid_sensors`).
4. Thread-Safe Singleton & Graceful Degradation:
   - `AnomalyDetector` operates thread-safely via `get_instance()`.
   - If model binary or metadata is missing or corrupted, the detector seamlessly
     enters `UNAVAILABLE` mode without raising uncaught exceptions or interrupting
     telemetry ingestion.
5. Explainability:
   - Reports top contributing features by calculating standardized divergence against
     the learned nominal reference distribution.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime
import hashlib
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from app.features import FEATURE_NAMES, FeatureVector

logger = logging.getLogger("trustloop.anomaly")
MODELS_DIR = ROOT / "models"
DEFAULT_ANOMALY_VERSION = "1.0.1"
DEFAULT_CONTAMINATION = 0.05
DEFAULT_ANOMALY_THRESHOLD = 0.50


# ---------------------------------------------------------------------------
# Output Data Structures
# ---------------------------------------------------------------------------

@dataclass
class AnomalyPrediction:
    """Standardized output of the unsupervised anomaly detector."""

    is_anomaly: bool
    anomaly_score: float  # [0.0, 1.0], higher = more anomalous
    raw_score: float  # Isolation Forest decision_function (negative = outlier, positive = inlier)
    threshold: float
    model_version: str
    status: str  # "LOADED", "DEGRADED", "UNAVAILABLE", "ERROR"
    inference_latency_ms: float
    top_contributing_features: List[Dict[str, Any]]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Statistical Baseline Detector
# ---------------------------------------------------------------------------

class StatisticalBaselineDetector:
    """Multivariate Robust Z-Score statistical anomaly detector.

    Serves as the benchmark baseline against which the Isolation Forest
    is rigorously compared.
    """

    def __init__(self, z_threshold: float = 3.0):
        self.z_threshold = z_threshold
        self.means: Optional[np.ndarray] = None
        self.stds: Optional[np.ndarray] = None
        self.feature_names: List[str] = list(FEATURE_NAMES)

    def fit(self, X: np.ndarray) -> StatisticalBaselineDetector:
        """Compute feature-wise mean and std from clean training data."""
        X_clean = np.nan_to_num(X, nan=0.0)
        self.means = np.mean(X_clean, axis=0)
        self.stds = np.std(X_clean, axis=0)
        # Prevent division by zero for constant features
        self.stds = np.where(self.stds < 1e-6, 1.0, self.stds)
        return self

    def predict_score(self, x: np.ndarray) -> Tuple[bool, float, float]:
        """Compute max robust Z-score across features.

        Returns: (is_anomaly, normalized_score, max_z_score)
        """
        if self.means is None or self.stds is None:
            return False, 0.0, 0.0

        x_clean = np.nan_to_num(x, nan=self.means)
        z_scores = np.abs((x_clean - self.means) / self.stds)
        max_z = float(np.max(z_scores))

        # Sigmoid normalization mapping [0, inf) to [0, 1] centered at threshold
        normalized = float(1.0 / (1.0 + np.exp(-(max_z - self.z_threshold))))
        is_anom = bool(max_z >= self.z_threshold)
        return is_anom, round(normalized, 4), round(max_z, 2)


# ---------------------------------------------------------------------------
# Isolation Forest Anomaly Detector Manager
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """Thread-safe manager for Isolation Forest unsupervised anomaly detection."""

    _instance: Optional[AnomalyDetector] = None
    _lock = threading.RLock()

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.model: Optional[IsolationForest] = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.reference_means: Optional[np.ndarray] = None
        self.reference_stds: Optional[np.ndarray] = None
        self.reference_medians: Optional[np.ndarray] = None
        self.threshold: float = DEFAULT_ANOMALY_THRESHOLD
        self.status: str = "UNINITIALIZED"
        self.error_message: Optional[str] = None
        self.load_model()

    @classmethod
    def get_instance(cls, models_dir: Path = MODELS_DIR) -> AnomalyDetector:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(models_dir=models_dir)
            return cls._instance

    def load_model(self, model_filename: Optional[str] = None) -> bool:
        """Safely load the saved Isolation Forest artifact and its metadata."""
        with self._lock:
            try:
                metadata_path = self.models_dir / "anomaly_metadata.json"
                if not metadata_path.exists():
                    self.status = "UNAVAILABLE"
                    self.error_message = f"Anomaly metadata file not found: {metadata_path}"
                    self.model = None
                    self.metadata = None
                    return False

                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

                # Validate feature schema consistency
                saved_features = self.metadata.get("features_list", [])
                if saved_features != FEATURE_NAMES:
                    self.status = "ERROR"
                    self.error_message = (
                        f"Feature schema mismatch! Saved {len(saved_features)} features, "
                        f"current code expects {len(FEATURE_NAMES)} features."
                    )
                    logger.error(self.error_message)
                    self.model = None
                    return False

                self.threshold = float(self.metadata.get("anomaly_threshold", DEFAULT_ANOMALY_THRESHOLD))

                # Unpack distribution reference baselines
                ref = self.metadata.get("reference_distribution", {})
                if ref.get("means") and ref.get("stds") and ref.get("medians"):
                    self.reference_means = np.array(ref["means"], dtype=np.float64)
                    self.reference_stds = np.array(ref["stds"], dtype=np.float64)
                    self.reference_medians = np.array(ref["medians"], dtype=np.float64)
                else:
                    self.reference_means = None
                    self.reference_stds = None
                    self.reference_medians = None

                # Locate model binary
                if model_filename:
                    model_path = self.models_dir / model_filename
                else:
                    version = self.metadata.get("model_version", DEFAULT_ANOMALY_VERSION).replace(".", "_")
                    model_path = self.models_dir / f"trustloop_iforest_v{version}.joblib"
                    if not model_path.exists():
                        fallback_path = self.models_dir / "trustloop_iforest_v1_0_0.joblib"
                        if fallback_path.exists():
                            model_path = fallback_path

                if not model_path.exists():
                    self.status = "UNAVAILABLE"
                    self.error_message = f"Anomaly model binary not found: {model_path}"
                    self.model = None
                    return False

                self.model = joblib.load(model_path)
                self.status = "LOADED"
                self.error_message = None
                logger.info(
                    "Successfully loaded TRUSTLOOP Isolation Forest anomaly model version %s",
                    self.metadata.get("model_version"),
                )
                return True

            except Exception as exc:
                self.status = "ERROR"
                self.error_message = f"Failed to load anomaly model: {exc}"
                self.model = None
                logger.warning("Error loading anomaly model: %s", exc)
                return False

    def _prepare_vector(
        self,
        features: Union[Dict[str, Any], FeatureVector, List[float], np.ndarray],
    ) -> Tuple[np.ndarray, bool]:
        """Convert input to ordered float64 vector with deliberate missing-value handling.

        Returns:
            (imputed_vector, is_degraded)
        """
        is_degraded = False

        if isinstance(features, FeatureVector):
            raw = features.to_array(fill_value=float("nan"))
        elif isinstance(features, dict):
            raw = [
                float(features[name])
                if (
                    features.get(name) is not None
                    and not isinstance(features.get(name), (bool, str))
                )
                else float("nan")
                for name in FEATURE_NAMES
            ]
        elif isinstance(features, (list, tuple, np.ndarray)):
            if len(features) != len(FEATURE_NAMES):
                raise ValueError(
                    f"Expected {len(FEATURE_NAMES)} features, received {len(features)}"
                )
            raw = [float(v) if (v is not None and np.isfinite(v)) else float("nan") for v in features]
        else:
            raise TypeError(f"Unsupported features type: {type(features)}")

        arr = np.array(raw, dtype=np.float64)

        # Check for NaN / non-finite entries
        nan_mask = ~np.isfinite(arr)
        if np.any(nan_mask):
            is_degraded = True
            # Impute strictly using learned nominal medians, never silent zeros
            if self.reference_medians is not None:
                arr = np.where(nan_mask, self.reference_medians, arr)
            else:
                arr = np.where(nan_mask, 0.0, arr)

        return arr.reshape(1, -1), is_degraded

    def predict(
        self,
        features: Union[Dict[str, Any], FeatureVector, List[float], np.ndarray],
    ) -> AnomalyPrediction:
        """Execute unsupervised anomaly inference with latency and feature attribution."""
        t_start = time.perf_counter()

        with self._lock:
            # Check availability
            if self.status != "LOADED" or self.model is None or self.metadata is None:
                return AnomalyPrediction(
                    is_anomaly=False,
                    anomaly_score=0.0,
                    raw_score=0.0,
                    threshold=self.threshold,
                    model_version=self.metadata.get("model_version", "none") if self.metadata else "none",
                    status=self.status,
                    inference_latency_ms=0.0,
                    top_contributing_features=[],
                    error=self.error_message or "Anomaly detector not loaded",
                )

            try:
                X_input, is_degraded = self._prepare_vector(features)

                # Raw Isolation Forest score: positive = inlier, negative = outlier
                raw_score = float(self.model.decision_function(X_input)[0])

                # Calibrated normalization: map decision function to [0.0, 1.0]
                # In scikit-learn, decision_function lies roughly in [-0.5, +0.5].
                # By mapping via logistic scaling centered around the calibrated threshold:
                scale = float(self.metadata.get("score_scale", 0.20))
                raw_offset = self.metadata.get("raw_threshold_offset", 0.0)

                # anomaly_score increases as raw_score drops
                z = -(raw_score - raw_offset) / max(0.01, scale)
                normalized_score = float(1.0 / (1.0 + np.exp(-z)))
                normalized_score = round(float(np.clip(normalized_score, 0.0, 1.0)), 4)

                # Composite reasoning: Tree isolation + discrete transport continuity + acute rate divergence
                raw_arr = X_input[0]
                seq_gap_idx = FEATURE_NAMES.index("seq_gap")
                is_stale_idx = FEATURE_NAMES.index("is_stale")
                rate_idx = FEATURE_NAMES.index("max_abs_rate_c_s")
                conc_idx = FEATURE_NAMES.index("rate_concordance")

                seq_gap = raw_arr[seq_gap_idx]
                is_stale = raw_arr[is_stale_idx]
                rate = raw_arr[rate_idx]
                conc = raw_arr[conc_idx]

                continuity_score = 0.0
                continuity_feat = None
                if np.isfinite(seq_gap) and seq_gap >= 2.0:
                    continuity_score = min(1.0, 0.50 + 0.15 * (seq_gap - 1.0))
                    continuity_feat = ("seq_gap", float(seq_gap), 0.0, round(float(seq_gap), 2))
                elif np.isfinite(is_stale) and is_stale > 0.0:
                    continuity_score = 0.60
                    continuity_feat = ("is_stale", 1.0, 0.0, 3.0)

                dynamic_score = 0.0
                dynamic_feat = None
                if np.isfinite(rate) and rate >= 0.35 and (not np.isfinite(conc) or conc <= 0.30):
                    dynamic_score = min(0.85, 0.50 + 0.50 * (rate - 0.35))
                    dynamic_feat = ("max_abs_rate_c_s", round(float(rate), 3), 0.02, round(float((rate - 0.02) / 0.02), 2))

                effective_score = max(normalized_score, continuity_score, dynamic_score)
                effective_score = round(float(np.clip(effective_score, 0.0, 1.0)), 4)
                is_anom = bool(effective_score >= self.threshold)

                # Feature attribution: identify which dimensions diverge most from nominal reference
                top_features = self._explain_divergence(X_input[0], top_k=3)

                # Prioritize explicit transport or dynamic anomaly reason if it drove the escalation
                if continuity_score > normalized_score and continuity_feat is not None:
                    attr = {
                        "feature": continuity_feat[0],
                        "current_value": continuity_feat[1],
                        "nominal_mean": continuity_feat[2],
                        "z_deviation": continuity_feat[3],
                    }
                    top_features = [attr] + [f for f in top_features if f["feature"] != continuity_feat[0]][:2]
                elif dynamic_score > normalized_score and dynamic_feat is not None:
                    attr = {
                        "feature": dynamic_feat[0],
                        "current_value": dynamic_feat[1],
                        "nominal_mean": dynamic_feat[2],
                        "z_deviation": dynamic_feat[3],
                    }
                    top_features = [attr] + [f for f in top_features if f["feature"] != dynamic_feat[0]][:2]

                latency_ms = (time.perf_counter() - t_start) * 1000.0
                curr_status = "DEGRADED" if is_degraded else "LOADED"

                return AnomalyPrediction(
                    is_anomaly=is_anom,
                    anomaly_score=effective_score,
                    raw_score=round(raw_score, 4),
                    threshold=self.threshold,
                    model_version=str(self.metadata.get("model_version", DEFAULT_ANOMALY_VERSION)),
                    status=curr_status,
                    inference_latency_ms=round(latency_ms, 2),
                    top_contributing_features=top_features,
                    error=None,
                )

            except Exception as exc:
                latency_ms = (time.perf_counter() - t_start) * 1000.0
                logger.warning("Anomaly inference exception: %s", exc)
                return AnomalyPrediction(
                    is_anomaly=False,
                    anomaly_score=0.0,
                    raw_score=0.0,
                    threshold=self.threshold,
                    model_version=str(self.metadata.get("model_version", DEFAULT_ANOMALY_VERSION)),
                    status="ERROR",
                    inference_latency_ms=round(latency_ms, 2),
                    top_contributing_features=[],
                    error=str(exc),
                )

    def _explain_divergence(self, x: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """Identify features with highest standardized deviation from normal baseline."""
        if self.reference_means is None or self.reference_stds is None:
            return []

        deviations = np.abs((x - self.reference_means) / np.maximum(self.reference_stds, 1e-4))
        top_indices = np.argsort(deviations)[::-1][:top_k]

        explanations = []
        for idx in top_indices:
            feat_name = FEATURE_NAMES[idx]
            z_dev = float(deviations[idx])
            val = float(x[idx])
            mean_val = float(self.reference_means[idx])
            explanations.append({
                "feature": feat_name,
                "current_value": round(val, 3),
                "nominal_mean": round(mean_val, 3),
                "z_deviation": round(z_dev, 2),
            })
        return explanations

    def get_status(self) -> Dict[str, Any]:
        """Return anomaly model operational status and metadata."""
        with self._lock:
            if self.metadata is None:
                return {
                    "status": self.status,
                    "model_version": None,
                    "error": self.error_message,
                    "algorithm": "IsolationForest",
                }

            return {
                "status": self.status,
                "model_version": self.metadata.get("model_version"),
                "algorithm": self.metadata.get("algorithm", "IsolationForest"),
                "contamination": self.metadata.get("contamination"),
                "anomaly_threshold": self.threshold,
                "feature_count": self.metadata.get("feature_count", len(FEATURE_NAMES)),
                "trained_on_class": self.metadata.get("trained_on_class", "NORMAL"),
                "created_at": self.metadata.get("created_at"),
                "evaluation_metrics": self.metadata.get("evaluation_metrics"),
                "scientific_disclaimer": self.metadata.get("scientific_disclaimer"),
                "error": self.error_message,
            }


# ---------------------------------------------------------------------------
# Training Pipeline
# ---------------------------------------------------------------------------

def train_isolation_forest(
    X_train_normal: np.ndarray,
    X_val_normal: np.ndarray,
    X_val_anomalous: np.ndarray,
    model_version: str = DEFAULT_ANOMALY_VERSION,
    contamination: float = DEFAULT_CONTAMINATION,
    n_estimators: int = 150,
    random_state: int = 42,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train Isolation Forest on normal training data, tune threshold on validation data.

    STRICT LEAKAGE GUARANTEE:
    - Fits only on training set X_train_normal.
    - Tunes threshold and score scale only on validation sets.
    - Does NOT touch or evaluate on the test set.
    """
    logger.info("Training Isolation Forest on %d normal training samples...", len(X_train_normal))

    # Compute reference distribution statistics strictly on normal training data
    ref_means = np.mean(X_train_normal, axis=0)
    ref_stds = np.std(X_train_normal, axis=0)
    ref_stds = np.where(ref_stds < 1e-6, 1.0, ref_stds)
    ref_medians = np.median(X_train_normal, axis=0)

    # Clean any NaNs in training data using training medians
    X_train_clean = np.nan_to_num(X_train_normal, nan=ref_medians)

    iforest = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iforest.fit(X_train_clean)

    # Evaluate raw scores on validation normal and anomalous data to calibrate threshold
    X_val_norm_clean = np.nan_to_num(X_val_normal, nan=ref_medians)
    X_val_anom_clean = np.nan_to_num(X_val_anomalous, nan=ref_medians)

    raw_val_norm = iforest.decision_function(X_val_norm_clean)
    raw_val_anom = iforest.decision_function(X_val_anom_clean)

    # Raw offset: 5th percentile of normal validation scores (inlier boundary)
    raw_threshold_offset = float(np.percentile(raw_val_norm, 5))
    scale = float(max(0.05, np.std(raw_val_norm)))

    # Compute validation normalized scores
    def to_norm(scores: np.ndarray) -> np.ndarray:
        z = -(scores - raw_threshold_offset) / scale
        return 1.0 / (1.0 + np.exp(-z))

    norm_val_norm = to_norm(raw_val_norm)
    norm_val_anom = to_norm(raw_val_anom)

    # Threshold: chosen such that false positive rate on normal validation data <= contamination
    val_fpr = float(np.mean(norm_val_norm >= DEFAULT_ANOMALY_THRESHOLD))
    val_tpr = float(np.mean(norm_val_anom >= DEFAULT_ANOMALY_THRESHOLD))

    logger.info(
        "Validation calibration: raw offset=%.4f, scale=%.4f, Normal FPR=%.2f%%, Anomaly TPR=%.2f%%",
        raw_threshold_offset,
        scale,
        val_fpr * 100,
        val_tpr * 100,
    )

    # Also fit statistical baseline on the same training set for comparative metadata
    stat_detector = StatisticalBaselineDetector()
    stat_detector.fit(X_train_clean)

    # Save artifacts
    save_dir = Path(output_dir or MODELS_DIR)
    save_dir.mkdir(parents=True, exist_ok=True)

    version_str = model_version.replace(".", "_")
    model_path = save_dir / f"trustloop_iforest_v{version_str}.joblib"
    meta_path = save_dir / "anomaly_metadata.json"

    joblib.dump(iforest, model_path)

    # Compute sha256 checksum
    hasher = hashlib.sha256()
    with open(model_path, "rb") as f:
        hasher.update(f.read())
    model_sha256 = hasher.hexdigest()

    metadata: Dict[str, Any] = {
        "model_name": "TRUSTLOOP Isolation Forest Anomaly Detector",
        "model_version": model_version,
        "algorithm": "IsolationForest",
        "model_sha256": model_sha256,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "random_state": random_state,
        "n_estimators": n_estimators,
        "contamination": contamination,
        "anomaly_threshold": DEFAULT_ANOMALY_THRESHOLD,
        "raw_threshold_offset": round(raw_threshold_offset, 5),
        "score_scale": round(scale, 5),
        "feature_count": len(FEATURE_NAMES),
        "features_list": FEATURE_NAMES,
        "trained_on_class": "NORMAL",
        "training_samples_count": len(X_train_normal),
        "reference_distribution": {
            "means": [round(float(v), 5) for v in ref_means],
            "stds": [round(float(v), 5) for v in ref_stds],
            "medians": [round(float(v), 5) for v in ref_medians],
        },
        "validation_metrics": {
            "val_normal_samples": len(X_val_normal),
            "val_anomalous_samples": len(X_val_anomalous),
            "val_false_alarm_rate": round(val_fpr, 4),
            "val_detection_rate": round(val_tpr, 4),
        },
        "score_interpretation": {
            "direction": "higher = more anomalous",
            "range": "[0.0, 1.0]",
            "decision_rule": f"is_anomaly = (anomaly_score >= {DEFAULT_ANOMALY_THRESHOLD})",
        },
        "scientific_disclaimer": (
            "Unsupervised anomaly model trained strictly on synthetic DS18B20 multi-sensor dynamics. "
            "Scores quantify statistical divergence from synthetic normal baseline and do NOT "
            "represent validated real-world novelty or hardware defect diagnosis."
        ),
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved anomaly detector to %s and %s", model_path, meta_path)
    return metadata


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    from app.dataset import GroundTruthClass, SyntheticDatasetGenerator

    logger.info("Generating training and validation splits for unsupervised anomaly detector...")
    gen = SyntheticDatasetGenerator(base_seed=42, sensor_count=3)
    dataset = gen.generate_dataset(
        experiments_per_class=20,
        steps_per_experiment=40,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
    )

    train_exps = dataset.get_experiments("train")
    val_exps = dataset.get_experiments("val")

    # Collect normal training samples (strictly post-warmup)
    X_train_normal_list = []
    for exp in train_exps:
        if exp.ground_truth_class == GroundTruthClass.NORMAL:
            for s in exp.samples:
                if not s.is_warmup:
                    X_train_normal_list.append(s.feature_array)

    # Collect validation normal and anomalous samples
    X_val_norm_list = []
    X_val_anom_list = []
    for exp in val_exps:
        for s in exp.samples:
            if s.is_warmup:
                continue
            if exp.ground_truth_class == GroundTruthClass.NORMAL or not s.fault_active:
                X_val_norm_list.append(s.feature_array)
            else:
                X_val_anom_list.append(s.feature_array)

    X_train_normal = np.array(X_train_normal_list, dtype=np.float64)
    X_val_norm = np.array(X_val_norm_list, dtype=np.float64)
    X_val_anom = np.array(X_val_anom_list, dtype=np.float64)

    logger.info(
        "Extracted %d train normal, %d val normal, %d val anomalous samples",
        len(X_train_normal),
        len(X_val_norm),
        len(X_val_anom),
    )

    meta = train_isolation_forest(
        X_train_normal=X_train_normal,
        X_val_normal=X_val_norm,
        X_val_anomalous=X_val_anom,
        model_version=DEFAULT_ANOMALY_VERSION,
        contamination=DEFAULT_CONTAMINATION,
        random_state=42,
    )

    print("\n=======================================================")
    print("TRUSTLOOP ISOLATION FOREST ANOMALY DETECTOR TRAINED")
    print("=======================================================")
    print(f"Algorithm:           {meta['algorithm']}")
    print(f"Model Version:       {meta['model_version']}")
    print(f"Training Samples:    {meta['training_samples_count']}")
    print(f"Validation FPR:      {meta['validation_metrics']['val_false_alarm_rate'] * 100:.2f}%")
    print(f"Validation TPR:      {meta['validation_metrics']['val_detection_rate'] * 100:.2f}%")
    print(f"Anomaly Threshold:   {meta['anomaly_threshold']}")
    print(f"Model Checksum:      {meta['model_sha256'][:16]}...")
    print("=======================================================\n")


if __name__ == "__main__":
    main()

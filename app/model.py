"""TRUSTLOOP Model Manager and Inference Engine.

Provides thread-safe model loading, validation, single-sample/batch inference,
and graceful fallback handling when model artifacts are missing or corrupted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Union

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import sklearn
import sklearn.calibration
import sklearn.ensemble

from app.features import FEATURE_NAMES, FeatureVector

logger = logging.getLogger("trustloop.model")
MODELS_DIR = ROOT / "models"


@dataclass
class ModelPrediction:
    """Standardized output of the ML model inference."""

    predicted_class: str
    predicted_label: int
    probabilities: Dict[str, float]
    confidence: float
    is_calibrated: bool
    model_version: str
    inference_latency_ms: float
    status: str  # "LOADED", "UNAVAILABLE", "ERROR"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelManager:
    """Thread-safe singleton managing model lifecycle and inference."""

    _instance: Optional[ModelManager] = None
    _lock = threading.RLock()

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.model: Any = None
        self.metadata: Optional[Dict[str, Any]] = None
        self.status: str = "UNINITIALIZED"
        self.error_message: Optional[str] = None
        self.load_model()

    @classmethod
    def get_instance(cls, models_dir: Path = MODELS_DIR) -> ModelManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(models_dir=models_dir)
            return cls._instance

    def load_model(self, model_filename: Optional[str] = None) -> bool:
        """Safely load model artifact and accompanying metadata JSON."""
        with self._lock:
            try:
                metadata_path = self.models_dir / "model_metadata.json"
                if not metadata_path.exists():
                    self.status = "UNAVAILABLE"
                    self.error_message = f"Metadata file not found: {metadata_path}"
                    self.model = None
                    self.metadata = None
                    return False

                with open(metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)

                if model_filename:
                    model_path = self.models_dir / model_filename
                else:
                    latest_symlink = self.models_dir / "latest_model.joblib"
                    if latest_symlink.exists():
                        model_path = latest_symlink
                    else:
                        version = self.metadata.get("model_version", "1.0.0").replace(".", "_")
                        model_path = self.models_dir / f"trustloop_rf_v{version}.joblib"

                if not model_path.exists():
                    self.status = "UNAVAILABLE"
                    self.error_message = f"Model binary not found: {model_path}"
                    self.model = None
                    return False

                self.model = joblib.load(model_path)
                self.status = "LOADED"
                self.error_message = None
                logger.info("Successfully loaded TRUSTLOOP model version %s", self.metadata.get("model_version"))
                return True

            except Exception as exc:
                self.status = "ERROR"
                self.error_message = f"Failed to load model: {exc}"
                self.model = None
                logger.warning("Error loading model: %s", exc)
                return False

    def predict(
        self,
        features: Union[Dict[str, Any], FeatureVector, List[float], np.ndarray],
    ) -> ModelPrediction:
        """Execute single-sample inference with latency tracking and safe fallback."""
        t_start = time.perf_counter()

        with self._lock:
            if self.status != "LOADED" or self.model is None or self.metadata is None:
                return ModelPrediction(
                    predicted_class="NORMAL",
                    predicted_label=0,
                    probabilities={},
                    confidence=0.0,
                    is_calibrated=False,
                    model_version=self.metadata.get("model_version", "none") if self.metadata else "none",
                    inference_latency_ms=0.0,
                    status=self.status,
                    error=self.error_message or "Model not loaded",
                )

            try:
                # Format features into ordered 1D array matching FEATURE_NAMES
                if isinstance(features, FeatureVector):
                    row = features.to_array(fill_value=float("nan"))
                elif isinstance(features, dict):
                    row = [
                        float(features[name]) if (features.get(name) is not None and not (isinstance(features.get(name), bool) or isinstance(features.get(name), str))) else float("nan")
                        for name in FEATURE_NAMES
                    ]
                elif isinstance(features, (list, tuple, np.ndarray)):
                    row = [float(v) if v is not None else float("nan") for v in features]
                else:
                    raise TypeError(f"Unsupported features type: {type(features)}")

                X_input = np.array(row, dtype=np.float64).reshape(1, -1)

                probas = self.model.predict_proba(X_input)[0]
                pred_label = int(np.argmax(probas))
                confidence = float(probas[pred_label])

                label_to_class = self.metadata.get("label_to_class", {})
                pred_class_name = label_to_class.get(str(pred_label), f"CLASS_{pred_label}")

                prob_dict = {
                    label_to_class.get(str(i), f"CLASS_{i}"): round(float(p), 4)
                    for i, p in enumerate(probas)
                }

                latency_ms = (time.perf_counter() - t_start) * 1000.0

                return ModelPrediction(
                    predicted_class=pred_class_name,
                    predicted_label=pred_label,
                    probabilities=prob_dict,
                    confidence=round(confidence, 4),
                    is_calibrated=bool(self.metadata.get("is_calibrated", False)),
                    model_version=str(self.metadata.get("model_version", "1.0.0")),
                    inference_latency_ms=round(latency_ms, 2),
                    status="LOADED",
                    error=None,
                )

            except Exception as exc:
                latency_ms = (time.perf_counter() - t_start) * 1000.0
                logger.warning("Inference error: %s", exc)
                return ModelPrediction(
                    predicted_class="NORMAL",
                    predicted_label=0,
                    probabilities={},
                    confidence=0.0,
                    is_calibrated=False,
                    model_version=str(self.metadata.get("model_version", "1.0.0")),
                    inference_latency_ms=round(latency_ms, 2),
                    status="ERROR",
                    error=str(exc),
                )

    def get_status(self) -> Dict[str, Any]:
        """Return model metadata, operational health, and test metrics."""
        with self._lock:
            if self.metadata is None:
                return {
                    "status": self.status,
                    "model_version": None,
                    "error": self.error_message,
                    "is_calibrated": False,
                    "metrics": None,
                }

            return {
                "status": self.status,
                "model_version": self.metadata.get("model_version"),
                "algorithm": self.metadata.get("algorithm"),
                "created_at": self.metadata.get("created_at"),
                "is_calibrated": self.metadata.get("is_calibrated", False),
                "calibration_method": self.metadata.get("calibration_method"),
                "test_metrics": self.metadata.get("test_metrics"),
                "dataset_summary": self.metadata.get("dataset_summary"),
                "feature_count": self.metadata.get("feature_count", len(FEATURE_NAMES)),
                "scientific_disclaimer": self.metadata.get("scientific_disclaimer"),
                "error": self.error_message,
            }

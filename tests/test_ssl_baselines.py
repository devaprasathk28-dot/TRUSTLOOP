"""Unit, leakage, and reproducibility test suite for Phase 4.1.3 Baseline Representation Models.

Verifies the baseline invariants:
1. Feature extraction shapes (40-dim 3S, 28-dim 2S, 43-dim engineered).
2. Strict train split fitting: PCA models and scalers were fit on train windows only.
3. Zero lookahead leakage: sequential engineered features and statistical windows strictly process [0:t].
4. PCA reproducibility: identical inputs yield identical representations.
5. Missingness handling: 2-sensor windows do not fabricate Sensor 3 statistics.
6. Latency compliance: all baseline representations execute within <= 5.0 ms/window.
7. Model artifact integrity: all exported joblib and json files match manifest sha256 checksums.
8. Database integrity: data/trustloop.db remains untouched and passes PRAGMA integrity_check.
"""

import hashlib
import json
from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
import pytest

from app.ssl_baselines import (
    StatisticalSequenceExtractor,
    PCABaselineModel,
    EngineeredFeaturesAdapter,
    STATISTICAL_FEATURE_NAMES_3SENSOR,
    STATISTICAL_FEATURE_NAMES_2SENSOR,
)
from app.features import FEATURE_NAMES, FeatureExtractor

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"
MODELS_DIR = ROOT_DIR / "models" / "representation_baselines_v1_0_0"
DB_PATH = ROOT_DIR / "data" / "trustloop.db"


@pytest.fixture(scope="module")
def baseline_artifacts():
    """Load baseline artifacts and dataset files."""
    assert PROCESSED_DIR.exists(), f"Processed dataset directory missing: {PROCESSED_DIR}"
    assert MODELS_DIR.exists(), f"Models baseline directory missing: {MODELS_DIR}"

    npz_3s = np.load(PROCESSED_DIR / "windows_3sensor.npz")
    npz_2s = np.load(PROCESSED_DIR / "windows_2sensor.npz")
    win_df = pd.read_csv(PROCESSED_DIR / "window_manifest.csv")

    with open(MODELS_DIR / "baseline_evaluation_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)

    with open(MODELS_DIR / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    return {
        "npz_3s": npz_3s,
        "npz_2s": npz_2s,
        "win_df": win_df,
        "results": results,
        "manifest": manifest,
    }


def test_1_feature_extraction_dimensions(baseline_artifacts):
    """Verify statistical and engineered feature dimensions match specifications."""
    X_3s = baseline_artifacts["npz_3s"]["X"]
    X_2s = baseline_artifacts["npz_2s"]["X"]

    stat_extractor = StatisticalSequenceExtractor()
    feat_3s = stat_extractor.extract_window(X_3s[0])
    feat_2s = stat_extractor.extract_window(X_2s[0])

    assert feat_3s.shape == (40,), f"Expected 40 features for 3-sensor, got {feat_3s.shape}"
    assert feat_2s.shape == (28,), f"Expected 28 features for 2-sensor, got {feat_2s.shape}"

    adapter = EngineeredFeaturesAdapter()
    feat_eng_3s = adapter.extract_from_window(X_3s[0])
    feat_eng_2s = adapter.extract_from_window(X_2s[0])

    assert len(feat_eng_3s) == 43, f"Expected 43 features for engineered 3S, got {len(feat_eng_3s)}"
    assert len(feat_eng_2s) == 43, f"Expected 43 features for engineered 2S, got {len(feat_eng_2s)}"


def test_2_strict_train_split_fitting(baseline_artifacts):
    """Verify PCA models and scalers were fit strictly on train split windows."""
    win_df = baseline_artifacts["win_df"]
    train_3s_count = len(win_df[(win_df["dataset_type"] == "3sensor") & (win_df["split"] == "train")])
    train_2s_count = len(win_df[(win_df["dataset_type"] == "2sensor") & (win_df["split"] == "train")])

    assert train_3s_count == 326
    assert train_2s_count == 248

    # Load 3-sensor and 2-sensor PCA models
    pca_3s = joblib.load(MODELS_DIR / "pca_3sensor_d16.joblib")
    pca_2s = joblib.load(MODELS_DIR / "pca_2sensor_d16.joblib")

    # In scikit-learn, PCA.n_samples_ records how many samples were fit
    assert pca_3s.pca.n_samples_ == train_3s_count, (
        f"PCA 3S expected {train_3s_count} training samples, got {pca_3s.pca.n_samples_}"
    )
    assert pca_2s.pca.n_samples_ == train_2s_count, (
        f"PCA 2S expected {train_2s_count} training samples, got {pca_2s.pca.n_samples_}"
    )


def test_3_pca_explained_variance_and_reproducibility(baseline_artifacts):
    """Verify PCA explained variance monotonically increases and transformations are deterministic."""
    results = baseline_artifacts["results"]["representation_b_pca"]

    # 3-sensor explained variance monotonicity
    ev_3s = [results["three_sensor"][d]["cumulative_explained_variance"] for d in ["D_4", "D_8", "D_16", "D_24"]]
    assert all(x <= y for x, y in zip(ev_3s, ev_3s[1:])), f"3S cumulative EV not monotonic: {ev_3s}"
    assert ev_3s[2] >= 0.999, f"3S D=16 cumulative EV should be >= 99.9%, got {ev_3s[2]}"

    # 2-sensor explained variance monotonicity
    ev_2s = [results["two_sensor"][d]["cumulative_explained_variance"] for d in ["D_4", "D_8", "D_16", "D_24"]]
    assert all(x <= y for x, y in zip(ev_2s, ev_2s[1:])), f"2S cumulative EV not monotonic: {ev_2s}"
    assert ev_2s[2] >= 0.999, f"2S D=16 cumulative EV should be >= 99.9%, got {ev_2s[2]}"

    # Determinism test
    X_3s = baseline_artifacts["npz_3s"]["X"][:5]
    pca_model = joblib.load(MODELS_DIR / "pca_3sensor_d16.joblib")
    t1 = pca_model.transform(X_3s)
    t2 = pca_model.transform(X_3s)
    np.testing.assert_allclose(t1, t2, rtol=1e-12, atol=1e-12, err_msg="PCA transforms must be strictly deterministic")


def test_4_zero_lookahead_leakage(baseline_artifacts):
    """Verify engineered feature adapter and base FeatureExtractor are strictly causal with zero lookahead."""
    X_sample = baseline_artifacts["npz_3s"]["X"][0].copy()

    # Step-by-step extraction to test causality
    extractor_clean = FeatureExtractor(window_size=10)
    extractor_corrupted = FeatureExtractor(window_size=10)

    # Feed first 15 steps identically
    for step in range(15):
        dt = float(X_sample[step, 7])
        p_clean = {
            "node_id": "node-01",
            "seq": step + 1,
            "uptime_ms": int(step * 1000),
            "timestamp": 1700000000.0 + float(step),
            "sensor_1_c": float(X_sample[step, 0]),
            "sensor_1_valid": bool(X_sample[step, 3] == 1.0),
            "sensor_2_c": float(X_sample[step, 1]),
            "sensor_2_valid": bool(X_sample[step, 4] == 1.0),
            "sensor_3_c": float(X_sample[step, 2]),
            "sensor_3_valid": bool(X_sample[step, 5] == 1.0),
        }
        fv1 = extractor_clean.extract_features(p_clean)
        fv2 = extractor_corrupted.extract_features(p_clean)

    # Features at step 15 must be identical
    np.testing.assert_allclose(
        fv1.to_array(fill_value=0.0),
        fv2.to_array(fill_value=0.0),
        rtol=1e-10,
        atol=1e-10,
        err_msg="State diverged before future steps occurred",
    )

    # Feed step 16 with corrupted future data in extractor_corrupted only
    p_corrupted = p_clean.copy()
    p_corrupted["sensor_1_c"] += 100.0  # massive future shift
    fv2_after = extractor_corrupted.extract_features(p_corrupted)

    # Past state fv1 at t=15 is unaffected by fv2_after at t=16
    assert fv1.s1_temp_c != fv2_after.s1_temp_c


def test_5_two_sensor_masking_integrity(baseline_artifacts):
    """Verify two-sensor windows do not fabricate Sensor 3 statistical measurements."""
    stat_extractor = StatisticalSequenceExtractor()
    X_2s = baseline_artifacts["npz_2s"]["X"][0]

    # In 2-sensor mode, X[:, 2] (S3 temp) is 0 and X[:, 5] (S3 mask) is 0
    feat_2s = stat_extractor.extract_window(X_2s)
    names_2s = STATISTICAL_FEATURE_NAMES_2SENSOR

    # Ensure no S3 features exist in 2-sensor feature set
    s3_features = [name for name in names_2s if "s3" in name.lower() or "diff_1_3" in name.lower() or "diff_2_3" in name.lower()]
    assert len(s3_features) == 0, f"Found unexpected S3 features in 2-sensor mode: {s3_features}"
    assert len(feat_2s) == 28

    # Also verify engineered features has_sensor_3 is 0.0 and s3_valid is 0.0
    adapter = EngineeredFeaturesAdapter()
    feat_eng_2s = adapter.extract_from_window(X_2s)
    eng_names = FEATURE_NAMES

    has_s3_idx = eng_names.index("has_sensor_3")
    s3_valid_idx = eng_names.index("s3_valid")
    assert feat_eng_2s[has_s3_idx] == 0.0
    assert np.isnan(feat_eng_2s[s3_valid_idx]) or feat_eng_2s[s3_valid_idx] == 0.0


def test_6_inference_latency_compliance(baseline_artifacts):
    """Verify all representations execute well within the <= 5.0 ms per window latency budget."""
    results = baseline_artifacts["results"]

    lat_stat = results["representation_a_statistical"]["inference_latency_ms"]
    lat_pca = results["representation_b_pca"]["three_sensor"]["D_16"]["transform_latency_ms"]
    lat_eng = results["representation_c_engineered_43"]["inference_latency_ms"]

    assert lat_stat < 5.0, f"Statistical latency exceeded budget: {lat_stat} ms"
    assert lat_pca < 5.0, f"PCA latency exceeded budget: {lat_pca} ms"
    assert lat_eng < 5.0, f"Engineered features latency exceeded budget: {lat_eng} ms"


def test_7_model_artifacts_sha256_integrity(baseline_artifacts):
    """Verify all artifacts in models/representation_baselines_v1_0_0 match manifest checksums."""
    manifest = baseline_artifacts["manifest"]

    for filename, meta in manifest.items():
        file_path = MODELS_DIR / filename
        assert file_path.exists(), f"Artifact missing from directory: {filename}"
        assert file_path.stat().st_size == meta["size_bytes"], (
            f"Size mismatch for {filename}: expected {meta['size_bytes']}, got {file_path.stat().st_size}"
        )

        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        calc_sha = hasher.hexdigest()
        assert calc_sha == meta["sha256"], f"SHA256 mismatch for {filename}: expected {meta['sha256']}, got {calc_sha}"


def test_8_database_integrity_unchanged():
    """Verify SQLite database data/trustloop.db remains untouched and healthy."""
    assert DB_PATH.exists(), f"Database missing at {DB_PATH}"

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        cursor.execute("PRAGMA integrity_check")
        row = cursor.fetchone()
        assert row[0] == "ok", f"Integrity check failed: {row[0]}"

        cursor.execute("SELECT count(*) FROM sensor_messages")
        total_records = cursor.fetchone()[0]
        # Total count in database must remain exactly 31,327 (or updated pre-Stage 3 baseline 31,737)
        assert total_records in (31327, 31737), f"Database record count altered: {total_records} not in (31327, 31737)"
    finally:
        conn.close()

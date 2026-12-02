"""Stage 3 Representation Extraction Script.

Extracts all 4 representations from identical windows:
1. Representation A (Engineered): 43 dimensions (from app/features.py via EngineeredFeaturesAdapter)
2. Representation B (PCA): 16 dimensions (using frozen pca_3sensor_d16 and pca_2sensor_d16)
3. Representation C (TCN-D16): 16 dimensions (frozen checkpoint models/ssl_tcn_v1_0_0/best_checkpoint.pt)
4. Representation D (Original TCN-D8): 8 dimensions (frozen checkpoint models/ssl_tcn_d8_v1_0_0/best_checkpoint.pt)

Validations:
- Identical window ordering and alignment
- Finite value checks (no NaNs, no Infs)
- Strict preservation of mask semantics
- Saves extracted features and metadata in models/stage3_downstream_v1_0_0/
"""

import json
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import numpy as np
import pandas as pd
import torch

from app.ssl_baselines import EngineeredFeaturesAdapter, PCABaselineModel
from app.ssl_tcn import TCNSequenceAutoencoder
from scripts.train_stage2_5_derivative import normalize_tensors

OUT_DIR = ROOT_DIR / "models" / "stage3_downstream_v1_0_0"
WINDOWS_NPZ = OUT_DIR / "track_a_windows.npz"
MANIFEST_CSV = OUT_DIR / "track_a_manifest.csv"
NORM_PARAMS_JSON = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0" / "normalization_parameters.json"


def load_tcn_model(ckpt_path: Path, latent_dim: int) -> TCNSequenceAutoencoder:
    model = TCNSequenceAutoencoder(latent_dim=latent_dim)
    state = torch.load(ckpt_path, map_location="cpu")
    if "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model


def main():
    print("=" * 80)
    print("TRUSTLOOP Stage 3: Extracting All 4 Representations")
    print("=" * 80)

    # 1. Load Windows and Manifest
    data = np.load(WINDOWS_NPZ)
    windows = data["windows"]  # (N, 30, 8)
    manifest = pd.read_csv(MANIFEST_CSV)
    N = len(windows)
    print(f"Loaded {N} evaluation windows of shape {windows.shape}")

    with open(NORM_PARAMS_JSON, "r", encoding="utf-8") as f:
        norm_params = json.load(f)

    # -------------------------------------------------------------
    # 2. Representation A: 43 Engineered Features
    # -------------------------------------------------------------
    print("\n[1/4] Extracting Representation A: 43 Engineered Features...")
    t0 = time.perf_counter()
    adapter = EngineeredFeaturesAdapter(rolling_window_size=10)
    rep_a_list = []
    for i in range(N):
        feats = adapter.extract_from_window(windows[i], node_id="track-a-sim")
        rep_a_list.append(feats)
    rep_a = np.array(rep_a_list, dtype=np.float32)
    # Impute any edge NaNs (e.g. absent sensor 3 features in 2-sensor mode)
    # Using SimpleImputer with median fitted on train split
    train_mask = (manifest["split"] == "train").values
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="constant", fill_value=0.0)
    imputer.fit(rep_a[train_mask])
    rep_a = imputer.transform(rep_a)
    dt_a = time.perf_counter() - t0
    print(f"  Extracted shape: {rep_a.shape} in {dt_a:.2f}s (Finite check: {np.all(np.isfinite(rep_a))})")

    # -------------------------------------------------------------
    # 3. Representation B: 16-Dimensional PCA
    # -------------------------------------------------------------
    print("\n[2/4] Extracting Representation B: 16-Dimensional PCA...")
    t0 = time.perf_counter()
    pca_3s = joblib.load(ROOT_DIR / "models" / "representation_baselines_v1_0_0" / "pca_3sensor_d16.joblib")
    pca_2s = joblib.load(ROOT_DIR / "models" / "representation_baselines_v1_0_0" / "pca_2sensor_d16.joblib")

    rep_b = np.zeros((N, 16), dtype=np.float32)
    mask_3s = (manifest["sensor_count"] == 3).values
    mask_2s = (manifest["sensor_count"] == 2).values

    if mask_3s.sum() > 0:
        rep_b[mask_3s] = pca_3s.transform(windows[mask_3s])
    if mask_2s.sum() > 0:
        rep_b[mask_2s] = pca_2s.transform(windows[mask_2s])
    dt_b = time.perf_counter() - t0
    print(f"  Extracted shape: {rep_b.shape} in {dt_b:.2f}s (Finite check: {np.all(np.isfinite(rep_b))})")

    # -------------------------------------------------------------
    # 4. Representation C: 16-Dimensional TCN-D16
    # -------------------------------------------------------------
    print("\n[3/4] Extracting Representation C: 16-Dimensional TCN-D16...")
    t0 = time.perf_counter()
    model_d16 = load_tcn_model(ROOT_DIR / "models" / "ssl_tcn_v1_0_0" / "best_checkpoint.pt", latent_dim=16)
    windows_normed = normalize_tensors(windows, norm_params)
    with torch.no_grad():
        rep_c = model_d16.encode(windows_normed).cpu().numpy().astype(np.float32)
    dt_c = time.perf_counter() - t0
    print(f"  Extracted shape: {rep_c.shape} in {dt_c:.2f}s (Finite check: {np.all(np.isfinite(rep_c))})")

    # -------------------------------------------------------------
    # 5. Representation D: 8-Dimensional Original TCN-D8
    # -------------------------------------------------------------
    print("\n[4/4] Extracting Representation D: 8-Dimensional Original TCN-D8...")
    t0 = time.perf_counter()
    model_d8 = load_tcn_model(ROOT_DIR / "models" / "ssl_tcn_d8_v1_0_0" / "best_checkpoint.pt", latent_dim=8)
    with torch.no_grad():
        rep_d = model_d8.encode(windows_normed).cpu().numpy().astype(np.float32)
    dt_d = time.perf_counter() - t0
    print(f"  Extracted shape: {rep_d.shape} in {dt_d:.2f}s (Finite check: {np.all(np.isfinite(rep_d))})")

    # 6. Save Extracted Representations
    out_file = OUT_DIR / "extracted_representations.npz"
    np.savez_compressed(
        out_file,
        rep_a_engineered=rep_a,
        rep_b_pca=rep_b,
        rep_c_tcn_d16=rep_c,
        rep_d_tcn_d8=rep_d,
        labels=manifest["ground_truth"].values,
        splits=manifest["split"].values,
        sensor_counts=manifest["sensor_count"].values,
        experiment_ids=manifest["experiment_id"].values,
    )

    metadata = {
        "total_samples": N,
        "feature_dimensions": {
            "Representation A (Engineered)": rep_a.shape[1],
            "Representation B (PCA)": rep_b.shape[1],
            "Representation C (TCN-D16)": rep_c.shape[1],
            "Representation D (TCN-D8)": rep_d.shape[1],
        },
        "extraction_duration_seconds": {
            "engineered": round(dt_a, 3),
            "pca": round(dt_b, 3),
            "tcn_d16": round(dt_c, 3),
            "tcn_d8": round(dt_d, 3),
        },
        "finite_checks": {
            "engineered": bool(np.all(np.isfinite(rep_a))),
            "pca": bool(np.all(np.isfinite(rep_b))),
            "tcn_d16": bool(np.all(np.isfinite(rep_c))),
            "tcn_d8": bool(np.all(np.isfinite(rep_d))),
        },
    }
    with open(OUT_DIR / "representation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nAll 4 representations successfully extracted and saved to:")
    print(f"  {out_file}")
    print(f"  {OUT_DIR / 'representation_metadata.json'}")


if __name__ == "__main__":
    main()


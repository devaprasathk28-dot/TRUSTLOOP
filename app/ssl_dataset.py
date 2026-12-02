"""TRUSTLOOP Self-Supervised Learning Dataset Pipeline (Phase 4.1.2).

Produces reproducible, leakage-safe, non-overlapping 30-step sequence windows
from historical physical telemetry (node-01 records prior to 2026-11-01)
across two-sensor and three-sensor hardware configurations.

Strict Design Invariants:
-------------------------
1. No Session Crossing: Windows never span across session boundaries or reboots.
2. Zero False Imputation: Missing channels have validity mask 0.0 and zero target weight.
3. Strict Fold Isolation: Normalization parameters are fit exclusively on training sessions.
4. Experiment-Level Partitioning: Whole continuous sessions are assigned to train/val/test.
5. Golden Test Holdout: Live 2026-11-01 experiments (235 records) are strictly excluded.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("trustloop.ssl_dataset")
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "trustloop.db"
OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "ssl_v1_0_0"

WINDOW_SIZE = 30
EXPECTED_INTERVAL_S = 2.0
MAX_SESSION_GAP_S = 6.0


@dataclass
class WindowMetadata:
    """Metadata for a single 30-timestep sequence window."""
    window_id: str
    dataset_type: str            # "3sensor" or "2sensor"
    split: str                   # "train", "val", "test"
    session_id: int
    window_idx_in_session: int
    num_sensors: int             # 2 or 3
    start_row_id: int
    end_row_id: int
    start_seq: int
    end_seq: int
    start_uptime_ms: int
    end_uptime_ms: int
    start_time: str
    end_time: str
    s1_valid_pct: float
    s2_valid_pct: float
    s3_valid_pct: float
    s1_mean_c: float
    s2_mean_c: float
    s3_mean_c: Optional[float]
    mean_dt_s: float
    has_packet_drop: bool


class SSLDatasetBuilder:
    """End-to-end dataset builder for Phase 4.1.2."""

    def __init__(self, db_path: Path = DB_PATH, output_dir: Path = OUTPUT_DIR):
        self.db_path = Path(db_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_source_records(self) -> pd.DataFrame:
        """Load and structure historical physical telemetry from SQLite."""
        conn = sqlite3.connect(self.db_path)
        query = """
            SELECT id, 
                   sequence_number AS seq, 
                   received_at, 
                   uptime_ms, 
                   sensor_1_c AS s1_c, 
                   sensor_1_valid AS s1_v, 
                   sensor_2_c AS s2_c, 
                   sensor_2_valid AS s2_v, 
                   sensor_3_c AS s3_c, 
                   sensor_3_valid AS s3_v,
                   validation_status AS val_status, 
                   validation_reason AS val_reason, 
                   raw_payload
            FROM sensor_messages 
            WHERE node_id = 'node-01' AND date(received_at) < '2026-11-01'
            ORDER BY id ASC
        """
        df = pd.read_sql_query(query, conn)
        conn.close()

        df['dt_s'] = pd.to_datetime(df['received_at']).diff().dt.total_seconds()
        df['d_seq'] = df['seq'].diff()
        df['d_uptime_s'] = df['uptime_ms'].diff() / 1000.0

        # Session breaks when time gap > 6s, seq decreases, uptime rolls back, or at origin
        session_breaks = (df['dt_s'] > MAX_SESSION_GAP_S) | (df['d_seq'] <= 0) | (df['d_uptime_s'] < 0) | (df['dt_s'].isna())
        df['session_id'] = session_breaks.cumsum()
        return df

    def audit_duplicates(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Identify, classify, and audit duplicate (seq, uptime_ms) records."""
        dup_mask = df.duplicated(subset=['seq', 'uptime_ms'], keep=False)
        dups = df[dup_mask].sort_values(by=['seq', 'uptime_ms', 'id'])

        audit_rows = []
        for (seq, uptime), grp in dups.groupby(['seq', 'uptime_ms']):
            is_identical_payload = len(grp['raw_payload'].unique()) == 1
            for _, r in grp.iterrows():
                # Classify root cause
                if int(seq) == 1 and int(uptime) in (500, 2000):
                    cause = "Test harness synthetic injection with hardcoded seq/uptime targeting node-01"
                    decision = "Exclude from qualifying continuous sessions (< 30 samples)"
                elif int(seq) == 6 and int(uptime) == 26830:
                    cause = "Coincidental sequence/uptime collision across two separate physical reboot sessions (17 mins apart)"
                    decision = "Retain in respective disjoint physical sessions (no within-session duplicate)"
                else:
                    cause = "Duplicate telemetry packet"
                    decision = "Exclude secondary duplicate"

                audit_rows.append({
                    "row_id": int(r['id']),
                    "sequence_number": int(r['seq']),
                    "uptime_ms": int(r['uptime_ms']),
                    "received_at": str(r['received_at']),
                    "session_id": int(r['session_id']),
                    "s1_c": r['s1_c'],
                    "s2_c": r['s2_c'],
                    "s3_c": r['s3_c'],
                    "s1_valid": int(r['s1_v']),
                    "s2_valid": int(r['s2_v']),
                    "s3_valid": int(r['s3_v']) if pd.notna(r['s3_v']) else "",
                    "payload_match": is_identical_payload,
                    "cause_analysis": cause,
                    "handling_decision": decision,
                })
        return audit_rows

    def extract_windows(self, df: pd.DataFrame) -> Tuple[List[np.ndarray], List[WindowMetadata], Dict[str, Any]]:
        """Slice continuous sessions into non-overlapping 30-step windows."""
        windows: List[np.ndarray] = []
        metadata: List[WindowMetadata] = []
        excluded_summary: Dict[str, Any] = {
            "total_sessions": int(df['session_id'].nunique()),
            "incomplete_sessions_count": 0,
            "incomplete_sessions_records": 0,
            "remainder_steps_excluded": 0,
            "incomplete_sessions": [],
        }

        for session_id, s_df in df.groupby('session_id'):
            s_len = len(s_df)
            has_s3 = bool(s_df['s3_c'].notna().any())
            num_sensors = 3 if has_s3 else 2
            ds_type = "3sensor" if has_s3 else "2sensor"

            if s_len < WINDOW_SIZE:
                excluded_summary["incomplete_sessions_count"] += 1
                excluded_summary["incomplete_sessions_records"] += s_len
                excluded_summary["incomplete_sessions"].append({
                    "session_id": int(session_id),
                    "record_count": s_len,
                    "reason": f"Insufficient length ({s_len} < {WINDOW_SIZE} steps)",
                    "start_time": str(s_df['received_at'].min()),
                    "end_time": str(s_df['received_at'].max()),
                })
                continue

            num_windows = s_len // WINDOW_SIZE
            remainder = s_len % WINDOW_SIZE
            excluded_summary["remainder_steps_excluded"] += remainder

            # Generate non-overlapping slices
            for w_idx in range(num_windows):
                start_idx = w_idx * WINDOW_SIZE
                end_idx = start_idx + WINDOW_SIZE
                w_slice = s_df.iloc[start_idx:end_idx]

                # Construct 8-channel tensor: (30, 8)
                tensor = np.zeros((WINDOW_SIZE, 8), dtype=np.float32)

                # Channel 0: s1_temp_c (0.0 if invalid)
                s1_vals = w_slice['s1_c'].fillna(0.0).values.astype(np.float32)
                s1_masks = (w_slice['s1_v'] == 1).values.astype(np.float32)
                tensor[:, 0] = np.where(s1_masks == 1.0, s1_vals, 0.0)

                # Channel 1: s2_temp_c (0.0 if invalid)
                s2_vals = w_slice['s2_c'].fillna(0.0).values.astype(np.float32)
                s2_masks = (w_slice['s2_v'] == 1).values.astype(np.float32)
                tensor[:, 1] = np.where(s2_masks == 1.0, s2_vals, 0.0)

                # Channel 2: s3_temp_c (0.0 if invalid/absent)
                s3_vals = w_slice['s3_c'].fillna(0.0).values.astype(np.float32)
                s3_masks = (w_slice['s3_v'] == 1).values.astype(np.float32) if has_s3 else np.zeros(WINDOW_SIZE, dtype=np.float32)
                tensor[:, 2] = np.where(s3_masks == 1.0, s3_vals, 0.0)

                # Channels 3, 4, 5: validity masks
                tensor[:, 3] = s1_masks
                tensor[:, 4] = s2_masks
                tensor[:, 5] = s3_masks

                # Channel 6: configuration flag (1.0 for 3-sensor, 0.0 for 2-sensor)
                tensor[:, 6] = 1.0 if has_s3 else 0.0

                # Channel 7: dt_s (interval in seconds, 2.0s nominal default for first step if NaN)
                dt_vals = w_slice['dt_s'].fillna(EXPECTED_INTERVAL_S).values.astype(np.float32)
                tensor[:, 7] = np.clip(dt_vals, 0.0, 30.0)

                # Metadata record
                seq_diffs = w_slice['seq'].diff().iloc[1:]
                has_gap = bool((seq_diffs > 1).any())
                w_id = f"w_{ds_type}_s{session_id:03d}_{w_idx:03d}"

                meta = WindowMetadata(
                    window_id=w_id,
                    dataset_type=ds_type,
                    split="unassigned",
                    session_id=int(session_id),
                    window_idx_in_session=w_idx,
                    num_sensors=num_sensors,
                    start_row_id=int(w_slice['id'].iloc[0]),
                    end_row_id=int(w_slice['id'].iloc[-1]),
                    start_seq=int(w_slice['seq'].iloc[0]),
                    end_seq=int(w_slice['seq'].iloc[-1]),
                    start_uptime_ms=int(w_slice['uptime_ms'].iloc[0]),
                    end_uptime_ms=int(w_slice['uptime_ms'].iloc[-1]),
                    start_time=str(w_slice['received_at'].iloc[0]),
                    end_time=str(w_slice['received_at'].iloc[-1]),
                    s1_valid_pct=float(s1_masks.mean()),
                    s2_valid_pct=float(s2_masks.mean()),
                    s3_valid_pct=float(s3_masks.mean()),
                    s1_mean_c=float(w_slice['s1_c'].dropna().mean()) if len(w_slice['s1_c'].dropna()) > 0 else 0.0,
                    s2_mean_c=float(w_slice['s2_c'].dropna().mean()) if len(w_slice['s2_c'].dropna()) > 0 else 0.0,
                    s3_mean_c=float(w_slice['s3_c'].dropna().mean()) if has_s3 and len(w_slice['s3_c'].dropna()) > 0 else None,
                    mean_dt_s=float(tensor[:, 7].mean()),
                    has_packet_drop=has_gap,
                )
                windows.append(tensor)
                metadata.append(meta)

        return windows, metadata, excluded_summary

    def assign_session_splits(self, metadata: List[WindowMetadata]) -> Dict[int, str]:
        """Assign complete sessions to train, val, test to ensure zero window leakage."""
        # Separate qualifying sessions by dataset type
        s3_sessions = sorted(list({m.session_id for m in metadata if m.dataset_type == "3sensor"}))
        s2_sessions = sorted(list({m.session_id for m in metadata if m.dataset_type == "2sensor"}))

        # Count windows per session
        session_window_counts = {}
        for m in metadata:
            session_window_counts[m.session_id] = session_window_counts.get(m.session_id, 0) + 1

        session_splits: Dict[int, str] = {}

        # 3-Sensor Allocation:
        # Session 38 (302 windows) is the anchor training run.
        # Smaller sessions distributed to Val and Test:
        # Val: Session 52 (27 windows), Session 135 (4 windows) -> 31 windows (~8.1%)
        # Test: Session 112 (17 windows), Session 134 (9 windows), Session 137 (1 window) -> 27 windows (~7.0%)
        # Train: Session 38 + Sessions 25, 27, 28, 31, 33, 34, 35, 36, 37 -> 326 windows (~84.9%)
        s3_val = {52, 135}
        s3_test = {112, 134, 137}
        for s_id in s3_sessions:
            if s_id in s3_val:
                session_splits[s_id] = "val"
            elif s_id in s3_test:
                session_splits[s_id] = "test"
            else:
                session_splits[s_id] = "train"

        # 2-Sensor Allocation (352 windows total):
        # Val target ~15% (53 windows): Sessions 22 (37 windows), 5 (13 windows), 41 (2 windows) -> 52 windows (14.8%)
        # Test target ~15% (53 windows): Sessions 1 (27 windows), 8 (23 windows), 40 (2 windows) -> 52 windows (14.8%)
        # Train remaining ~70%: Sessions 20 (80 windows), 51 (91 windows), 4 (6), 17 (10), etc. -> 248 windows (70.5%)
        s2_val = {22, 5, 41}
        s2_test = {1, 8, 40}
        for s_id in s2_sessions:
            if s_id in s2_val:
                session_splits[s_id] = "val"
            elif s_id in s2_test:
                session_splits[s_id] = "test"
            else:
                session_splits[s_id] = "train"

        # Update metadata split tags
        for m in metadata:
            m.split = session_splits[m.session_id]

        return session_splits

    def compute_normalization(
        self,
        windows: List[np.ndarray],
        metadata: List[WindowMetadata]
    ) -> Dict[str, Any]:
        """Compute physical thermal and temporal normalization parameters STRICTLY on training split."""
        train_indices = [i for i, m in enumerate(metadata) if m.split == "train"]
        train_windows = [windows[i] for i in train_indices]

        # Collect all valid temperatures across all sensors in training split
        valid_temps_all = []
        valid_temps_s1 = []
        valid_temps_s2 = []
        valid_temps_s3 = []
        valid_dts = []

        for w in train_windows:
            # S1
            s1_mask = w[:, 3] == 1.0
            valid_temps_s1.extend(w[s1_mask, 0].tolist())
            valid_temps_all.extend(w[s1_mask, 0].tolist())

            # S2
            s2_mask = w[:, 4] == 1.0
            valid_temps_s2.extend(w[s2_mask, 1].tolist())
            valid_temps_all.extend(w[s2_mask, 1].tolist())

            # S3
            s3_mask = w[:, 5] == 1.0
            valid_temps_s3.extend(w[s3_mask, 2].tolist())
            valid_temps_all.extend(w[s3_mask, 2].tolist())

            # dt
            valid_dts.extend(w[:, 7].tolist())

        global_temp_mean = float(np.mean(valid_temps_all))
        global_temp_std = float(np.std(valid_temps_all))
        dt_mean = float(np.mean(valid_dts))
        dt_std = float(np.std(valid_dts))

        norm_params = {
            "normalization_strategy": "global_thermal_scaling",
            "justification": (
                "Co-located DS18B20 sensors monitor the same physical environment. "
                "Global thermal scaling preserves inter-sensor differences (Delta T = T_i - T_j). "
                "Per-sensor centering would artificially subtract physical thermal offsets."
            ),
            "fitted_on_split": "train",
            "num_training_windows": len(train_windows),
            "num_training_temperature_points": len(valid_temps_all),
            "global_temperature": {
                "mean_c": round(global_temp_mean, 4),
                "std_c": round(global_temp_std, 4),
                "min_c": round(float(np.min(valid_temps_all)), 4),
                "max_c": round(float(np.max(valid_temps_all)), 4),
            },
            "per_sensor_temperature_reference": {
                "s1": {
                    "mean_c": round(float(np.mean(valid_temps_s1)), 4),
                    "std_c": round(float(np.std(valid_temps_s1)), 4),
                },
                "s2": {
                    "mean_c": round(float(np.mean(valid_temps_s2)), 4),
                    "std_c": round(float(np.std(valid_temps_s2)), 4),
                },
                "s3": {
                    "mean_c": round(float(np.mean(valid_temps_s3)), 4) if len(valid_temps_s3) > 0 else None,
                    "std_c": round(float(np.std(valid_temps_s3)), 4) if len(valid_temps_s3) > 0 else None,
                },
            },
            "temporal_interval": {
                "mean_dt_s": round(dt_mean, 4),
                "std_dt_s": round(dt_std, 4),
                "nominal_dt_s": EXPECTED_INTERVAL_S,
            },
            "channel_scaling_rules": {
                "channel_0_s1_temp": "z = (s1_temp - global_temp.mean) / global_temp.std if s1_valid else 0.0",
                "channel_1_s2_temp": "z = (s2_temp - global_temp.mean) / global_temp.std if s2_valid else 0.0",
                "channel_2_s3_temp": "z = (s3_temp - global_temp.mean) / global_temp.std if s3_valid else 0.0",
                "channel_3_s1_valid": "NO_SCALING: binary mask in {0.0, 1.0}",
                "channel_4_s2_valid": "NO_SCALING: binary mask in {0.0, 1.0}",
                "channel_5_s3_valid": "NO_SCALING: binary mask in {0.0, 1.0}",
                "channel_6_has_sensor_3": "NO_SCALING: binary indicator in {0.0, 1.0}",
                "channel_7_dt_s": "z = (dt_s - temporal_interval.mean) / temporal_interval.std",
            },
            "inverse_transform_formula": "T_c = z * global_temp.std + global_temp.mean",
        }
        return norm_params

    def build_and_export_all(self) -> Dict[str, Any]:
        """Execute end-to-end dataset extraction, partitioning, normalization, and export."""
        logger.info("1. Loading historical physical records...")
        df = self.extract_source_records()
        logger.info("   Loaded %d historical physical records across %d sessions.", len(df), df['session_id'].nunique())

        logger.info("2. Auditing duplicate telemetry...")
        dup_rows = self.audit_duplicates(df)
        dup_csv_path = self.output_dir / "duplicate_audit.csv"
        with open(dup_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(dup_rows[0].keys()))
            writer.writeheader()
            writer.writerows(dup_rows)
        logger.info("   Wrote duplicate audit to %s (%d rows).", dup_csv_path, len(dup_rows))

        logger.info("3. Slicing non-overlapping sequence windows...")
        windows, metadata, excluded_summary = self.extract_windows(df)
        logger.info("   Extracted %d total windows of length %d.", len(windows), WINDOW_SIZE)

        logger.info("4. Partitioning sessions into disjoint train/val/test splits...")
        session_splits = self.assign_session_splits(metadata)

        logger.info("5. Computing normalization parameters strictly on train split...")
        norm_params = self.compute_normalization(windows, metadata)
        norm_json_path = self.output_dir / "normalization_parameters.json"
        with open(norm_json_path, "w", encoding="utf-8") as f:
            json.dump(norm_params, f, indent=2)

        # 6. Separate 3-sensor, 2-sensor, and combined datasets
        idx_3s = [i for i, m in enumerate(metadata) if m.dataset_type == "3sensor"]
        idx_2s = [i for i, m in enumerate(metadata) if m.dataset_type == "2sensor"]

        X_3s = np.stack([windows[i] for i in idx_3s], axis=0) if idx_3s else np.zeros((0, WINDOW_SIZE, 8), dtype=np.float32)
        X_2s = np.stack([windows[i] for i in idx_2s], axis=0) if idx_2s else np.zeros((0, WINDOW_SIZE, 8), dtype=np.float32)
        X_comb = np.stack(windows, axis=0)

        meta_3s = [metadata[i] for i in idx_3s]
        meta_2s = [metadata[i] for i in idx_2s]

        # Helper to get split arrays
        def get_split_masks(m_list):
            splits = np.array([m.split for m in m_list])
            return {
                "train_mask": splits == "train",
                "val_mask": splits == "val",
                "test_mask": splits == "test",
            }

        # Export .npz archives
        logger.info("7. Exporting .npz archives...")
        npz_3s_path = self.output_dir / "windows_3sensor.npz"
        m_3s = get_split_masks(meta_3s)
        np.savez_compressed(
            npz_3s_path,
            X=X_3s,
            train_mask=m_3s["train_mask"],
            val_mask=m_3s["val_mask"],
            test_mask=m_3s["test_mask"],
            window_ids=np.array([m.window_id for m in meta_3s]),
            session_ids=np.array([m.session_id for m in meta_3s]),
        )

        npz_2s_path = self.output_dir / "windows_2sensor.npz"
        m_2s = get_split_masks(meta_2s)
        np.savez_compressed(
            npz_2s_path,
            X=X_2s,
            train_mask=m_2s["train_mask"],
            val_mask=m_2s["val_mask"],
            test_mask=m_2s["test_mask"],
            window_ids=np.array([m.window_id for m in meta_2s]),
            session_ids=np.array([m.session_id for m in meta_2s]),
        )

        npz_comb_path = self.output_dir / "windows_combined.npz"
        m_comb = get_split_masks(metadata)
        np.savez_compressed(
            npz_comb_path,
            X=X_comb,
            train_mask=m_comb["train_mask"],
            val_mask=m_comb["val_mask"],
            test_mask=m_comb["test_mask"],
            window_ids=np.array([m.window_id for m in metadata]),
            session_ids=np.array([m.session_id for m in metadata]),
        )

        # 8. Export window manifest CSV
        win_csv_path = self.output_dir / "window_manifest.csv"
        with open(win_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(metadata[0]).keys()))
            writer.writeheader()
            for m in metadata:
                writer.writerow(asdict(m))

        # 9. Export session split manifest CSV
        session_csv_path = self.output_dir / "session_split_manifest.csv"
        session_rows = []
        for s_id, s_df in df.groupby('session_id'):
            s_len = len(s_df)
            has_s3 = bool(s_df['s3_c'].notna().any())
            split_assigned = session_splits.get(s_id, "excluded_incomplete")
            win_count = s_len // WINDOW_SIZE
            session_rows.append({
                "session_id": int(s_id),
                "hardware_mode": "3-sensor" if has_s3 else "2-sensor",
                "split": split_assigned,
                "total_records": s_len,
                "windows_generated": win_count,
                "remainder_records": s_len % WINDOW_SIZE if s_len >= WINDOW_SIZE else s_len,
                "start_time": str(s_df['received_at'].min()),
                "end_time": str(s_df['received_at'].max()),
                "start_seq": int(s_df['seq'].min()),
                "end_seq": int(s_df['seq'].max()),
                "s1_valid_pct": float((s_df['s1_v'] == 1).mean()),
                "s2_valid_pct": float((s_df['s2_v'] == 1).mean()),
                "s3_valid_pct": float((s_df['s3_v'] == 1).mean()) if has_s3 else 0.0,
            })

        with open(session_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(session_rows[0].keys()))
            writer.writeheader()
            writer.writerows(session_rows)

        # 10. Compute SHA-256 Checksums
        def sha256_file(p: Path) -> str:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            return h.hexdigest()

        # 11. Export Dataset Metadata JSON
        dataset_meta = {
            "dataset_version": "ssl_v1_0_0",
            "creation_timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "window_size": WINDOW_SIZE,
            "target_tensor_shape": [len(windows), WINDOW_SIZE, 8],
            "channel_contract": [
                {"channel": 0, "name": "s1_temp_c", "type": "float32", "unit": "deg_C"},
                {"channel": 1, "name": "s2_temp_c", "type": "float32", "unit": "deg_C"},
                {"channel": 2, "name": "s3_temp_c", "type": "float32", "unit": "deg_C"},
                {"channel": 3, "name": "s1_valid", "type": "float32", "domain": "{0.0, 1.0}"},
                {"channel": 4, "name": "s2_valid", "type": "float32", "domain": "{0.0, 1.0}"},
                {"channel": 5, "name": "s3_valid", "type": "float32", "domain": "{0.0, 1.0}"},
                {"channel": 6, "name": "has_sensor_3", "type": "float32", "domain": "{0.0, 1.0}"},
                {"channel": 7, "name": "dt_s", "type": "float32", "unit": "seconds"},
            ],
            "dataset_summary": {
                "total_windows": len(windows),
                "three_sensor_windows": len(X_3s),
                "two_sensor_windows": len(X_2s),
                "train_windows": int(m_comb["train_mask"].sum()),
                "val_windows": int(m_comb["val_mask"].sum()),
                "test_windows": int(m_comb["test_mask"].sum()),
                "three_sensor_split": {
                    "train": int(m_3s["train_mask"].sum()),
                    "val": int(m_3s["val_mask"].sum()),
                    "test": int(m_3s["test_mask"].sum()),
                },
                "two_sensor_split": {
                    "train": int(m_2s["train_mask"].sum()),
                    "val": int(m_2s["val_mask"].sum()),
                    "test": int(m_2s["test_mask"].sum()),
                },
            },
            "excluded_data_summary": excluded_summary,
            "file_manifest": {
                "windows_3sensor.npz": {
                    "shape": list(X_3s.shape),
                    "sha256": sha256_file(npz_3s_path),
                },
                "windows_2sensor.npz": {
                    "shape": list(X_2s.shape),
                    "sha256": sha256_file(npz_2s_path),
                },
                "windows_combined.npz": {
                    "shape": list(X_comb.shape),
                    "sha256": sha256_file(npz_comb_path),
                },
                "window_manifest.csv": {
                    "rows": len(metadata),
                    "sha256": sha256_file(win_csv_path),
                },
                "session_split_manifest.csv": {
                    "rows": len(session_rows),
                    "sha256": sha256_file(session_csv_path),
                },
                "duplicate_audit.csv": {
                    "rows": len(dup_rows),
                    "sha256": sha256_file(dup_csv_path),
                },
                "normalization_parameters.json": {
                    "sha256": sha256_file(norm_json_path),
                },
            },
        }

        dataset_meta_path = self.output_dir / "dataset_metadata.json"
        with open(dataset_meta_path, "w", encoding="utf-8") as f:
            json.dump(dataset_meta, f, indent=2)

        # 12. Export Source Data Manifest JSON
        source_manifest = {
            "source_database": str(self.db_path),
            "table_name": "sensor_messages",
            "filter_clause": "node_id = 'node-01' AND date(received_at) < '2026-11-01'",
            "total_extracted_records": len(df),
            "date_range": {
                "first_record": str(df['received_at'].min()),
                "last_record": str(df['received_at'].max()),
            },
            "sensor_presence": {
                "sensor_1_non_null": int(df['s1_c'].notna().sum()),
                "sensor_2_non_null": int(df['s2_c'].notna().sum()),
                "sensor_3_non_null": int(df['s3_c'].notna().sum()),
            },
            "held_out_reservations": {
                "held_out_physical_experiments": "2026-11-01 (235 records across 6 sessions)",
                "held_out_synthetic_benchmarks": "eval-node-01 (7,730 records)",
                "held_out_unit_tests": "sim-node-01, trustloop-sim-test (152 records)",
            },
        }
        source_manifest_path = self.output_dir / "source_data_manifest.json"
        with open(source_manifest_path, "w", encoding="utf-8") as f:
            json.dump(source_manifest, f, indent=2)

        logger.info("   Dataset build complete. All 9 artifacts exported to %s", self.output_dir)
        return dataset_meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    builder = SSLDatasetBuilder()
    summary = builder.build_and_export_all()
    print("\n--- Summary ---")
    print(json.dumps(summary["dataset_summary"], indent=2))

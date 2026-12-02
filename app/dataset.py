"""TRUSTLOOP Offline Synthetic Dataset Generator (Phase 2A).

Generates reproducible, leak-free, labeled time-series datasets across 5 ground-truth classes:
- NORMAL: Nominal thermal behavior with natural ambient noise and agreement.
- SENSOR_FAULT_DRIFT: Gradual unphysical divergence of a single sensor from healthy peers.
- SENSOR_FAULT_FLATLINE: A sensor locks up completely while peer sensors vary naturally.
- SENSOR_FAULT_SPIKE: Sudden rapid jump or drop in a single sensor with zero peer corroboration.
- REAL_EVENT_STEP: Genuine thermal transient where all available sensors react concordantly
                   with plausible thermal inertia / response lag differences.

Key Design Properties:
----------------------
1. 100% Offline:
   - Does NOT write to data/trustloop.db, touch MQTT, or require hardware.
2. Leakage-Safe Disjoint Splits:
   - Splits are assigned strictly by complete Experiment ID, never row-by-row.
   - Experiments in train, val, and test are completely disjoint.
3. Feature Engineering Integration:
   - Features are generated using the real `FeatureExtractor` from `app.features`.
4. Configurable Sensor Architecture:
   - Supports 2-sensor and 3-sensor modes.
5. Explicit Missing-Value & Warmup Handling:
   - Warmup rows (where sliding window is filling up) are explicitly flagged (`is_warmup`).
   - Missing features evaluate to `None` in dictionary view and configurable `nan` in matrices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.features import (
    FEATURE_NAMES,
    FeatureExtractor,
    FeatureVector,
    TelemetryRecord,
)


class GroundTruthClass(str, Enum):
    """Ground truth classification for IoT sensor reliability evaluation."""

    NORMAL = "NORMAL"
    SENSOR_FAULT_DRIFT = "SENSOR_FAULT_DRIFT"
    SENSOR_FAULT_FLATLINE = "SENSOR_FAULT_FLATLINE"
    SENSOR_FAULT_SPIKE = "SENSOR_FAULT_SPIKE"
    REAL_EVENT_STEP = "REAL_EVENT_STEP"


CLASS_TO_LABEL: Dict[GroundTruthClass, int] = {
    GroundTruthClass.NORMAL: 0,
    GroundTruthClass.SENSOR_FAULT_DRIFT: 1,
    GroundTruthClass.SENSOR_FAULT_FLATLINE: 2,
    GroundTruthClass.SENSOR_FAULT_SPIKE: 3,
    GroundTruthClass.REAL_EVENT_STEP: 4,
}

LABEL_TO_CLASS: Dict[int, GroundTruthClass] = {
    v: k for k, v in CLASS_TO_LABEL.items()
}


@dataclass
class DatasetSample:
    """A single evaluated time-series point with features and ground truth."""

    experiment_id: str
    step_idx: int
    timestamp: float
    ground_truth_class: str
    ground_truth_label: int
    is_warmup: bool
    fault_active: bool
    payload: Dict[str, Any]
    features: Dict[str, Any]
    feature_array: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Experiment:
    """A complete continuous time-series trial with consistent ground truth category."""

    experiment_id: str
    ground_truth_class: GroundTruthClass
    ground_truth_label: int
    sensor_count: int
    samples: List[DatasetSample] = field(default_factory=list)

    @property
    def num_samples(self) -> int:
        return len(self.samples)

    @property
    def num_active_fault_samples(self) -> int:
        return sum(1 for s in self.samples if s.fault_active)


@dataclass
class DatasetContainer:
    """Container holding disjoint train, validation, and test splits."""

    train_experiments: List[Experiment]
    val_experiments: List[Experiment]
    test_experiments: List[Experiment]
    sensor_count: int
    random_seed: int

    @property
    def total_experiments(self) -> int:
        return (
            len(self.train_experiments)
            + len(self.val_experiments)
            + len(self.test_experiments)
        )

    def get_experiments(self, split: str = "train") -> List[Experiment]:
        s = split.lower().strip()
        if s == "train":
            return self.train_experiments
        elif s in ("val", "validation", "valid"):
            return self.val_experiments
        elif s == "test":
            return self.test_experiments
        elif s == "all":
            return (
                self.train_experiments
                + self.val_experiments
                + self.test_experiments
            )
        raise ValueError(f"Unknown split: '{split}'. Use 'train', 'val', 'test', or 'all'.")

    def to_records(
        self,
        split: str = "train",
        include_warmup: bool = False,
    ) -> List[Dict[str, Any]]:
        """Return flat records for the specified split."""
        experiments = self.get_experiments(split)
        records: List[Dict[str, Any]] = []
        for exp in experiments:
            for s in exp.samples:
                if not include_warmup and s.is_warmup:
                    continue
                records.append(s.to_dict())
        return records

    def to_matrices(
        self,
        split: str = "train",
        include_warmup: bool = False,
        use_step_label: bool = False,
        fill_value: float = float("nan"),
    ) -> Tuple[List[List[float]], List[int], List[str]]:
        """Return (X, y, experiment_ids) ready for machine learning algorithms."""
        experiments = self.get_experiments(split)
        X: List[List[float]] = []
        y: List[int] = []
        exp_ids: List[str] = []

        for exp in experiments:
            for s in exp.samples:
                if not include_warmup and s.is_warmup:
                    continue

                row = [fill_value if math.isnan(v) else v for v in s.feature_array]
                X.append(row)

                if use_step_label:
                    label = (
                        exp.ground_truth_label
                        if s.fault_active
                        else CLASS_TO_LABEL[GroundTruthClass.NORMAL]
                    )
                else:
                    label = exp.ground_truth_label

                y.append(label)
                exp_ids.append(exp.experiment_id)

        return X, y, exp_ids

    def get_summary(self) -> Dict[str, Any]:
        """Return detailed statistics and counts across all splits."""
        def split_stats(exps: List[Experiment]) -> Dict[str, Any]:
            by_class: Dict[str, int] = {}
            total_samples = 0
            post_warmup_samples = 0
            for e in exps:
                c_name = e.ground_truth_class.value
                by_class[c_name] = by_class.get(c_name, 0) + 1
                total_samples += e.num_samples
                post_warmup_samples += sum(1 for s in e.samples if not s.is_warmup)
            return {
                "experiments": len(exps),
                "by_class": by_class,
                "total_samples": total_samples,
                "post_warmup_samples": post_warmup_samples,
            }

        return {
            "total_experiments": self.total_experiments,
            "sensor_count": self.sensor_count,
            "random_seed": self.random_seed,
            "feature_count": len(FEATURE_NAMES),
            "splits": {
                "train": split_stats(self.train_experiments),
                "val": split_stats(self.val_experiments),
                "test": split_stats(self.test_experiments),
            },
        }


class SyntheticDatasetGenerator:
    """Deterministic, physics-inspired generator for multi-sensor IoT time-series datasets."""

    def __init__(
        self,
        base_seed: int = 42,
        sampling_interval_s: float = 2.0,
        warmup_steps: int = 10,
        sensor_count: int = 3,
        window_size: int = 10,
    ):
        self.base_seed = base_seed
        self.sampling_interval_s = sampling_interval_s
        self.warmup_steps = warmup_steps
        self.sensor_count = sensor_count
        self.window_size = window_size

    def generate_experiment(
        self,
        experiment_id: str,
        ground_truth: GroundTruthClass,
        total_steps: int = 40,
        seed: Optional[int] = None,
    ) -> Experiment:
        """Generate a single time-series experiment with explicit ground truth physics."""
        rng = random.Random(seed if seed is not None else self.base_seed)

        # Baseline parameters for this experiment
        base_temp = rng.uniform(22.0, 27.0)
        # Small static calibration offset between sensors (realistic hardware differences)
        s1_cal = 0.0
        s2_cal = rng.uniform(-0.15, 0.15)
        s3_cal = rng.uniform(-0.15, 0.15) if self.sensor_count >= 3 else 0.0

        # Ambient drift per second (slow diurnal room variation)
        ambient_drift_rate = rng.uniform(-0.005, 0.005)

        # Fault parameters
        fault_onset_step = rng.randint(self.warmup_steps, max(self.warmup_steps + 1, total_steps - 12))
        faulty_sensor = rng.choice([1, 2] if self.sensor_count == 2 else [1, 2, 3])

        # State accumulators
        drift_accum = 0.0
        drift_rate_per_step = rng.uniform(0.12, 0.25)
        flatline_held_value: Optional[float] = None
        spike_magnitude = rng.choice([-1, 1]) * rng.uniform(3.5, 6.0)
        spike_step = fault_onset_step + rng.randint(2, 5)

        # Real event parameters
        event_magnitude = rng.uniform(2.5, 5.0) * rng.choice([-1.0, 1.0])
        event_duration_steps = rng.randint(4, 8)
        event_progress = 0.0

        # Dedicated feature extractor per experiment for complete window isolation
        extractor = FeatureExtractor(
            window_size=self.window_size,
            expected_interval_s=self.sampling_interval_s,
        )

        samples: List[DatasetSample] = []
        current_time = 1000000.0  # Synthetic fixed epoch reference

        for step in range(total_steps):
            t_elapsed = step * self.sampling_interval_s
            current_time += self.sampling_interval_s
            seq = step + 1
            uptime_ms = int(current_time * 1000) % 10000000

            # Ambient baseline with slow wandering and shared micro-fluctuations
            ambient = base_temp + (ambient_drift_rate * t_elapsed) + 0.10 * math.sin(step * 0.15)

            # Independent thermal sensor noise
            noise_1 = rng.gauss(0.0, 0.04)
            noise_2 = rng.gauss(0.0, 0.04)
            noise_3 = rng.gauss(0.0, 0.04)

            s1 = ambient + s1_cal + noise_1
            s2 = ambient + s2_cal + noise_2
            s3 = (ambient + s3_cal + noise_3) if self.sensor_count >= 3 else None

            s1_valid = True
            s2_valid = True
            s3_valid = True if self.sensor_count >= 3 else None

            is_warmup = step < self.warmup_steps
            fault_active = False

            # Inject scenario dynamics
            if not is_warmup and step >= fault_onset_step:
                if ground_truth == GroundTruthClass.NORMAL:
                    # Nominal: all sensors track ambient with healthy noise
                    fault_active = False

                elif ground_truth == GroundTruthClass.SENSOR_FAULT_DRIFT:
                    # Single sensor drifts unphysically while peer sensors track true ambient
                    fault_active = True
                    drift_accum += drift_rate_per_step
                    if faulty_sensor == 1:
                        s1 += drift_accum
                    elif faulty_sensor == 2:
                        s2 += drift_accum
                    elif faulty_sensor == 3 and s3 is not None:
                        s3 += drift_accum

                elif ground_truth == GroundTruthClass.SENSOR_FAULT_FLATLINE:
                    # Sensor locks to exact fixed value, losing thermal variance
                    fault_active = True
                    if flatline_held_value is None:
                        flatline_held_value = round(s1 if faulty_sensor == 1 else (s2 if faulty_sensor == 2 else s3), 2)
                    if faulty_sensor == 1:
                        s1 = flatline_held_value
                    elif faulty_sensor == 2:
                        s2 = flatline_held_value
                    elif faulty_sensor == 3 and s3 is not None:
                        s3 = flatline_held_value

                elif ground_truth == GroundTruthClass.SENSOR_FAULT_SPIKE:
                    # Rapid abrupt jump on single sensor with 0 peer corroboration
                    if step >= spike_step:
                        fault_active = True
                        if faulty_sensor == 1:
                            s1 += spike_magnitude
                        elif faulty_sensor == 2:
                            s2 += spike_magnitude
                        elif faulty_sensor == 3 and s3 is not None:
                            s3 += spike_magnitude

                elif ground_truth == GroundTruthClass.REAL_EVENT_STEP:
                    # Genuine physical thermal change: ALL sensors respond concordantly
                    fault_active = True
                    event_progress = min(1.0, event_progress + (1.0 / max(1, event_duration_steps)))
                    # Realistic small sensor thermal lag differences
                    lag_1 = event_progress
                    lag_2 = max(0.0, min(1.0, event_progress - 0.08))
                    lag_3 = max(0.0, min(1.0, event_progress - 0.04))

                    s1 += event_magnitude * lag_1
                    s2 += event_magnitude * lag_2
                    if s3 is not None:
                        s3 += event_magnitude * lag_3

            # Format payload matching gateway schema
            payload: Dict[str, Any] = {
                "node_id": experiment_id,
                "seq": seq,
                "uptime_ms": uptime_ms,
                "sensor_1_c": round(s1, 2) if s1 is not None else None,
                "sensor_1_valid": s1_valid,
                "sensor_2_c": round(s2, 2) if s2 is not None else None,
                "sensor_2_valid": s2_valid,
                "is_simulated": True,
                "timestamp": current_time,
            }
            if self.sensor_count >= 3:
                payload["sensor_3_c"] = round(s3, 2) if s3 is not None else None
                payload["sensor_3_valid"] = s3_valid

            # Extract features using the genuine FeatureExtractor
            feature_vector = extractor.extract_features(payload, received_timestamp=current_time)

            sample = DatasetSample(
                experiment_id=experiment_id,
                step_idx=step,
                timestamp=current_time,
                ground_truth_class=ground_truth.value,
                ground_truth_label=CLASS_TO_LABEL[ground_truth],
                is_warmup=is_warmup,
                fault_active=fault_active,
                payload=payload,
                features=feature_vector.to_dict(),
                feature_array=feature_vector.to_array(),
            )
            samples.append(sample)

        return Experiment(
            experiment_id=experiment_id,
            ground_truth_class=ground_truth,
            ground_truth_label=CLASS_TO_LABEL[ground_truth],
            sensor_count=self.sensor_count,
            samples=samples,
        )

    def generate_dataset(
        self,
        experiments_per_class: int = 20,
        steps_per_experiment: int = 40,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> DatasetContainer:
        """Generate balanced, disjoint train/val/test splits partitioned by Experiment ID."""
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"

        classes = [
            GroundTruthClass.NORMAL,
            GroundTruthClass.SENSOR_FAULT_DRIFT,
            GroundTruthClass.SENSOR_FAULT_FLATLINE,
            GroundTruthClass.SENSOR_FAULT_SPIKE,
            GroundTruthClass.REAL_EVENT_STEP,
        ]

        # Calculate integer experiment counts per split for balanced assignment
        n_train = max(1, int(round(experiments_per_class * train_ratio)))
        n_val = max(1, int(round(experiments_per_class * val_ratio)))
        n_test = max(1, experiments_per_class - n_train - n_val)

        train_exps: List[Experiment] = []
        val_exps: List[Experiment] = []
        test_exps: List[Experiment] = []

        global_exp_idx = 0

        for c in classes:
            for i in range(experiments_per_class):
                global_exp_idx += 1
                exp_seed = self.base_seed + (global_exp_idx * 1009)
                exp_id = f"exp-{c.value.lower()}-{i + 1:03d}"

                exp = self.generate_experiment(
                    experiment_id=exp_id,
                    ground_truth=c,
                    total_steps=steps_per_experiment,
                    seed=exp_seed,
                )

                # Deterministically assign disjoint experiment IDs to splits
                if i < n_train:
                    train_exps.append(exp)
                elif i < (n_train + n_val):
                    val_exps.append(exp)
                else:
                    test_exps.append(exp)

        # Shuffle each split deterministically
        rng = random.Random(self.base_seed)
        rng.shuffle(train_exps)
        rng.shuffle(val_exps)
        rng.shuffle(test_exps)

        return DatasetContainer(
            train_experiments=train_exps,
            val_experiments=val_exps,
            test_experiments=test_exps,
            sensor_count=self.sensor_count,
            random_seed=self.base_seed,
        )

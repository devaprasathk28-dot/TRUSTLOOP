"""TRUSTLOOP Novel & Challenging Anomaly Dataset Generator (Step 2).

Generates synthetic evaluation trials representing complex, unclassified, and difficult
operational patterns that go beyond the 5 canonical supervised training classes:

1. MULTI_SENSOR_DRIFT:
   - Multiple sensors diverging simultaneously in opposite thermal directions.
   - Violates mutual consistency without matching single-sensor drift signatures.
2. SUBTLE_INTERMITTENT_SPIKES:
   - Recurrent micro-spikes (0.6C to 1.2C) that stay below gross deterministic
     trip thresholds but violate physical continuity.
3. HIGH_AMBIENT_VALID_OPERATION:
   - Elevated ambient temperature (40C to 48C) within valid physical limits (-55C to 125C).
   - Sensors agree concordantly; represents in-distribution physics at an out-of-distribution
     thermal operating point.
4. ERRATIC_SENSOR_NOISE:
   - Excessive stochastic jitter / intermittent loose-wire connection (std 0.45C vs nominal 0.04C).
5. PACKET_BURST_LOSS:
   - Irregular telemetry bursts with clustered missing packets and timestamp jitter.

Guarantees:
-----------
- Strictly isolated experiment IDs.
- Deterministic random seed reproducibility.
- Provenance tracking with explicit synthetic data labeling.
- Uses the standard FeatureExtractor from app.features (no duplicate feature definitions).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
import random
from typing import Any, Dict, List, Optional, Tuple

from app.features import FEATURE_NAMES, FeatureExtractor


class NovelAnomalyScenario(str, Enum):
    """Novel & difficult operational scenarios for unsupervised anomaly evaluation."""

    MULTI_SENSOR_DRIFT = "MULTI_SENSOR_DRIFT"
    SUBTLE_INTERMITTENT_SPIKES = "SUBTLE_INTERMITTENT_SPIKES"
    HIGH_AMBIENT_VALID_OPERATION = "HIGH_AMBIENT_VALID_OPERATION"
    ERRATIC_SENSOR_NOISE = "ERRATIC_SENSOR_NOISE"
    PACKET_BURST_LOSS = "PACKET_BURST_LOSS"


# Ground-truth expectation: which scenarios represent abnormal behavior vs unusual-but-valid operation
SCENARIO_IS_ANOMALOUS: Dict[NovelAnomalyScenario, bool] = {
    NovelAnomalyScenario.MULTI_SENSOR_DRIFT: True,
    NovelAnomalyScenario.SUBTLE_INTERMITTENT_SPIKES: True,
    NovelAnomalyScenario.HIGH_AMBIENT_VALID_OPERATION: False,  # Physically valid, benign out-of-envelope
    NovelAnomalyScenario.ERRATIC_SENSOR_NOISE: True,
    NovelAnomalyScenario.PACKET_BURST_LOSS: True,
}


@dataclass
class NovelDatasetSample:
    """Evaluated sample from a novel scenario experiment."""

    experiment_id: str
    step_idx: int
    timestamp: float
    scenario: str
    is_anomaly: bool  # True if operationally abnormal, False if benign/valid
    is_warmup: bool
    payload: Dict[str, Any]
    feature_array: List[float]


@dataclass
class NovelExperiment:
    """Complete time-series experiment for a novel scenario."""

    experiment_id: str
    scenario: NovelAnomalyScenario
    is_anomaly: bool
    samples: List[NovelDatasetSample] = field(default_factory=list)


class NovelAnomalyGenerator:
    """Generates complex synthetic experiments for testing unsupervised anomaly detection."""

    def __init__(
        self,
        base_seed: int = 10042,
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
        scenario: NovelAnomalyScenario,
        total_steps: int = 40,
        seed: Optional[int] = None,
    ) -> NovelExperiment:
        """Generate a single time-series experiment for the requested novel scenario."""
        rng = random.Random(seed if seed is not None else self.base_seed)

        # Baseline ambient setup
        if scenario == NovelAnomalyScenario.HIGH_AMBIENT_VALID_OPERATION:
            base_temp = rng.uniform(42.0, 47.0)  # High ambient, but valid DS18B20 range
        else:
            base_temp = rng.uniform(22.0, 26.0)

        s1_cal = 0.0
        s2_cal = rng.uniform(-0.10, 0.10)
        s3_cal = rng.uniform(-0.10, 0.10) if self.sensor_count >= 3 else 0.0

        fault_onset_step = rng.randint(self.warmup_steps, self.warmup_steps + 3)
        drift1_accum = 0.0
        drift2_accum = 0.0

        extractor = FeatureExtractor(
            window_size=self.window_size,
            expected_interval_s=self.sampling_interval_s,
        )

        experiment = NovelExperiment(
            experiment_id=experiment_id,
            scenario=scenario,
            is_anomaly=SCENARIO_IS_ANOMALOUS[scenario],
        )

        current_time = 2000000.0  # Synthetic epoch reference distinct from standard dataset
        seq = 1

        for step in range(total_steps):
            is_warmup = step < self.warmup_steps
            step_active = (not is_warmup) and (step >= fault_onset_step)

            # Telemetry timing & packet gaps
            dt = self.sampling_interval_s
            if scenario == NovelAnomalyScenario.PACKET_BURST_LOSS and step_active:
                if rng.random() < 0.35:
                    # Burst drop: skip 2 to 4 sequence numbers and add time delay
                    skip = rng.randint(2, 4)
                    seq += skip
                    dt = self.sampling_interval_s * (skip + 1)
                else:
                    seq += 1
            else:
                seq += 1

            current_time += dt
            uptime_ms = int(current_time * 1000) % 10000000

            ambient = base_temp + 0.05 * math.sin(step * 0.2)

            # Baseline noise
            n_std = 0.04
            if scenario == NovelAnomalyScenario.ERRATIC_SENSOR_NOISE and step_active:
                # Sensor 1 suffers from heavy erratic thermal noise
                noise_1 = rng.gauss(0.0, 0.45)
            else:
                noise_1 = rng.gauss(0.0, n_std)

            noise_2 = rng.gauss(0.0, n_std)
            noise_3 = rng.gauss(0.0, n_std)

            s1 = ambient + s1_cal + noise_1
            s2 = ambient + s2_cal + noise_2
            s3 = (ambient + s3_cal + noise_3) if self.sensor_count >= 3 else None

            # Scenario specific injections
            if step_active:
                if scenario == NovelAnomalyScenario.MULTI_SENSOR_DRIFT:
                    # S1 drifts up, S2 drifts down, S3 tracks ambient
                    drift1_accum += rng.uniform(0.10, 0.18)
                    drift2_accum += rng.uniform(0.10, 0.18)
                    s1 += drift1_accum
                    s2 -= drift2_accum

                elif scenario == NovelAnomalyScenario.SUBTLE_INTERMITTENT_SPIKES:
                    # Every 4th step, S1 experiences an intermittent 0.8C to 1.2C jump
                    if (step - fault_onset_step) % 4 == 0:
                        s1 += rng.uniform(0.8, 1.2)

                elif scenario == NovelAnomalyScenario.HIGH_AMBIENT_VALID_OPERATION:
                    # All sensors perfectly track the high ambient temperature concordantly
                    pass

            payload: Dict[str, Any] = {
                "node_id": experiment_id,
                "seq": seq,
                "uptime_ms": uptime_ms,
                "sensor_1_c": round(s1, 2) if s1 is not None else None,
                "sensor_1_valid": True,
                "sensor_2_c": round(s2, 2) if s2 is not None else None,
                "sensor_2_valid": True,
                "is_simulated": True,
                "timestamp": current_time,
            }
            if self.sensor_count >= 3 and s3 is not None:
                payload["sensor_3_c"] = round(s3, 2)
                payload["sensor_3_valid"] = True

            feat = extractor.extract_features(payload, received_timestamp=current_time)
            feature_array = feat.to_array(fill_value=float("nan"))

            sample = NovelDatasetSample(
                experiment_id=experiment_id,
                step_idx=step,
                timestamp=current_time,
                scenario=scenario.value,
                is_anomaly=experiment.is_anomaly,
                is_warmup=is_warmup,
                payload=payload,
                feature_array=feature_array,
            )
            experiment.samples.append(sample)

        return experiment

    def generate_suite(
        self,
        experiments_per_scenario: int = 5,
        total_steps: int = 40,
    ) -> List[NovelExperiment]:
        """Generate a complete test suite of novel and challenging anomaly scenarios."""
        experiments: List[NovelExperiment] = []
        for s_idx, scenario in enumerate(NovelAnomalyScenario):
            for i in range(experiments_per_scenario):
                exp_id = f"novel_{scenario.value.lower()}_{i:02d}"
                seed = self.base_seed + (s_idx * 100) + i
                exp = self.generate_experiment(
                    experiment_id=exp_id,
                    scenario=scenario,
                    total_steps=total_steps,
                    seed=seed,
                )
                experiments.append(exp)
        return experiments

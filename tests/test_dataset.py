"""Tests for TRUSTLOOP Synthetic Dataset Generator (app/dataset.py).

Verifies:
- Reproducibility for a fixed random seed.
- Representation of all 5 ground-truth classes with valid labels.
- Physics behavior: drift divergence, flatline lockup, single-sensor spike, concordant real event.
- Feature matrix dimensions strictly matching FEATURE_NAMES.
- Startup-window (warmup) flagging and exclusion.
- Completely disjoint experiment IDs across train, val, and test splits.
- 100% offline execution without database modification.
"""

import math
import os
import unittest

from app.dataset import (
    CLASS_TO_LABEL,
    GroundTruthClass,
    LABEL_TO_CLASS,
    SyntheticDatasetGenerator,
)
from app.features import FEATURE_NAMES


class TestSyntheticDataset(unittest.TestCase):
    def setUp(self):
        self.generator_3s = SyntheticDatasetGenerator(
            base_seed=123,
            sampling_interval_s=2.0,
            warmup_steps=10,
            sensor_count=3,
            window_size=10,
        )
        self.generator_2s = SyntheticDatasetGenerator(
            base_seed=123,
            sampling_interval_s=2.0,
            warmup_steps=10,
            sensor_count=2,
            window_size=10,
        )

    def test_class_enum_and_label_mappings(self):
        """Ensure all 5 classes map deterministically to integers 0..4."""
        self.assertEqual(len(GroundTruthClass), 5)
        for c in GroundTruthClass:
            self.assertIn(c, CLASS_TO_LABEL)
            label = CLASS_TO_LABEL[c]
            self.assertEqual(LABEL_TO_CLASS[label], c)
            self.assertTrue(0 <= label <= 4)

    def test_reproducibility_fixed_seed(self):
        """Two generators with identical seeds must produce bit-for-bit identical datasets."""
        gen1 = SyntheticDatasetGenerator(base_seed=999, sensor_count=3)
        gen2 = SyntheticDatasetGenerator(base_seed=999, sensor_count=3)

        ds1 = gen1.generate_dataset(experiments_per_class=2, steps_per_experiment=20)
        ds2 = gen2.generate_dataset(experiments_per_class=2, steps_per_experiment=20)

        X1, y1, ids1 = ds1.to_matrices(split="train", include_warmup=True)
        X2, y2, ids2 = ds2.to_matrices(split="train", include_warmup=True)

        self.assertEqual(ids1, ids2)
        self.assertEqual(y1, y2)
        self.assertEqual(len(X1), len(X2))

        for row1, row2 in zip(X1, X2):
            self.assertEqual(len(row1), len(row2))
            for v1, v2 in zip(row1, row2):
                if math.isnan(v1):
                    self.assertTrue(math.isnan(v2))
                else:
                    self.assertEqual(v1, v2)

    def test_all_five_classes_present(self):
        """All five classes must be present in the generated dataset."""
        ds = self.generator_3s.generate_dataset(experiments_per_class=4, steps_per_experiment=25)
        all_exps = ds.get_experiments("all")

        observed_classes = {e.ground_truth_class for e in all_exps}
        self.assertEqual(observed_classes, set(GroundTruthClass))
        self.assertEqual(len(all_exps), 20)

    def test_drift_sensor_physics(self):
        """Drift experiment must accumulate significant divergence between faulty and healthy sensors."""
        exp = self.generator_3s.generate_experiment(
            experiment_id="exp-drift-test",
            ground_truth=GroundTruthClass.SENSOR_FAULT_DRIFT,
            total_steps=40,
            seed=42,
        )
        self.assertEqual(exp.ground_truth_class, GroundTruthClass.SENSOR_FAULT_DRIFT)

        # Pre-warmup sample should have low divergence
        early_sample = exp.samples[5]
        self.assertTrue(early_sample.is_warmup)
        self.assertFalse(early_sample.fault_active)
        self.assertLess(early_sample.features["max_pairwise_diff_c"], 1.0)

        # Late sample must show substantial divergence and active fault
        late_sample = exp.samples[-1]
        self.assertFalse(late_sample.is_warmup)
        self.assertTrue(late_sample.fault_active)
        self.assertGreater(late_sample.features["max_pairwise_diff_c"], 1.5)
        self.assertEqual(late_sample.features["exceeds_agreement_threshold"], 1.0)

    def test_flatline_sensor_physics(self):
        """Flatline experiment must show zero span on faulty sensor while peers fluctuate."""
        exp = self.generator_3s.generate_experiment(
            experiment_id="exp-flatline-test",
            ground_truth=GroundTruthClass.SENSOR_FAULT_FLATLINE,
            total_steps=40,
            seed=101,
        )
        late_sample = exp.samples[-1]
        self.assertTrue(late_sample.fault_active)

        # One of s1_flatline_indicator, s2_flatline_indicator, or s3_flatline_indicator must be 1.0
        flatline_indicators = [
            late_sample.features.get("s1_flatline_indicator", 0.0),
            late_sample.features.get("s2_flatline_indicator", 0.0),
            late_sample.features.get("s3_flatline_indicator", 0.0),
        ]
        self.assertIn(1.0, flatline_indicators)

    def test_spike_sensor_physics(self):
        """Spike experiment must show unphysical rate of change and low rate concordance."""
        exp = self.generator_3s.generate_experiment(
            experiment_id="exp-spike-test",
            ground_truth=GroundTruthClass.SENSOR_FAULT_SPIKE,
            total_steps=40,
            seed=202,
        )
        spike_samples = [s for s in exp.samples if s.fault_active]
        self.assertGreater(len(spike_samples), 0)

        # Find sample with maximum rate of change
        max_rate_sample = max(spike_samples, key=lambda s: s.features.get("max_abs_rate_c_s") or 0.0)
        self.assertGreater(max_rate_sample.features["max_abs_rate_c_s"], 1.0)
        # Sibling sensors did not move concordantly, so concordance must be low
        self.assertLess(max_rate_sample.features["rate_concordance"], 0.5)

    def test_real_event_concordance_physics(self):
        """Genuine thermal event must induce high rate concordance across all sensors."""
        exp = self.generator_3s.generate_experiment(
            experiment_id="exp-event-test",
            ground_truth=GroundTruthClass.REAL_EVENT_STEP,
            total_steps=40,
            seed=303,
        )
        event_samples = [s for s in exp.samples if s.fault_active]
        self.assertGreater(len(event_samples), 0)

        # During transient step change, rate concordance should be strongly positive
        concordances = [
            s.features["rate_concordance"]
            for s in event_samples
            if s.features.get("rate_concordance") is not None
        ]
        self.assertTrue(any(c > 0.7 for c in concordances))

    def test_matrix_dimensions_match_feature_names(self):
        """Dimensions of X must strictly match len(FEATURE_NAMES)."""
        ds = self.generator_3s.generate_dataset(experiments_per_class=2, steps_per_experiment=20)
        X, y, exp_ids = ds.to_matrices(split="train", include_warmup=False)

        self.assertGreater(len(X), 0)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), len(exp_ids))

        expected_dim = len(FEATURE_NAMES)
        for row in X:
            self.assertEqual(len(row), expected_dim)

    def test_warmup_filtering(self):
        """Warmup steps should be correctly flagged and excludable."""
        exp = self.generator_3s.generate_experiment(
            experiment_id="exp-warmup",
            ground_truth=GroundTruthClass.NORMAL,
            total_steps=30,
            seed=42,
        )
        warmup_samples = [s for s in exp.samples if s.is_warmup]
        self.assertEqual(len(warmup_samples), 10)

        ds = self.generator_3s.generate_dataset(experiments_per_class=2, steps_per_experiment=30)
        X_with, _, _ = ds.to_matrices(split="train", include_warmup=True)
        X_no, _, _ = ds.to_matrices(split="train", include_warmup=False)

        # Each experiment has 10 warmup samples excluded
        n_train_exps = len(ds.train_experiments)
        self.assertEqual(len(X_with) - len(X_no), n_train_exps * 10)

    def test_disjoint_experiment_ids_across_splits(self):
        """Experiment IDs in train, val, and test MUST be strictly disjoint."""
        ds = self.generator_3s.generate_dataset(
            experiments_per_class=10,
            steps_per_experiment=30,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        )
        train_ids = {e.experiment_id for e in ds.train_experiments}
        val_ids = {e.experiment_id for e in ds.val_experiments}
        test_ids = {e.experiment_id for e in ds.test_experiments}

        self.assertEqual(len(train_ids.intersection(val_ids)), 0)
        self.assertEqual(len(train_ids.intersection(test_ids)), 0)
        self.assertEqual(len(val_ids.intersection(test_ids)), 0)
        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), 50)

    def test_two_sensor_mode(self):
        """2-sensor mode marks has_sensor_3 as 0.0 and s3 slots as NaN in feature arrays."""
        ds = self.generator_2s.generate_dataset(experiments_per_class=2, steps_per_experiment=20)
        X, _, _ = ds.to_matrices(split="train", include_warmup=False)

        idx_has_s3 = FEATURE_NAMES.index("has_sensor_3")
        idx_s3_temp = FEATURE_NAMES.index("s3_temp_c")

        for row in X:
            self.assertEqual(row[idx_has_s3], 0.0)
            self.assertTrue(math.isnan(row[idx_s3_temp]))

    def test_offline_safety_no_db_modification(self):
        """Generation runs purely in-memory; data/trustloop.db is untouched."""
        db_path = "data/trustloop.db"
        mtime_before = os.path.getmtime(db_path) if os.path.exists(db_path) else None

        gen = SyntheticDatasetGenerator(base_seed=777)
        ds = gen.generate_dataset(experiments_per_class=2, steps_per_experiment=20)
        _ = ds.to_records(split="all")

        mtime_after = os.path.getmtime(db_path) if os.path.exists(db_path) else None
        self.assertEqual(mtime_before, mtime_after)


if __name__ == "__main__":
    unittest.main()

"""Synthetic regression tests for the ordinary window-level RF."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.feature_extraction.contamination_candidates import MORPHOLOGY_COLUMNS
from src.feature_extraction.real_model_selection import (
    RF_FEATURE_SET, _grouped_training_folds, best_f1_threshold,
    random_forest_features, select_binary_classifier,
)


def fixture():
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 48)
    groups = np.repeat(np.arange(6), 16)
    columns = {}
    for name in MORPHOLOGY_COLUMNS:
        field = name.split("_", 3)[-1]
        value = {
            "height": 15 + 45*y, "snr": 5 + 15*y, "duration": 15 - 6*y,
            "neighbor_mirror": .6 - .5*y, "reference_mirror": .5 - .4*y,
            "signed_shift": .3 - .2*y, "distant_mirror": .5 - .4*y,
            "recurrence_error": 2 + 6*y, "edge_distance": 3 + 4*y,
            "neighbor_valid": 2 + 0*y,
        }.get(field, 1. + y)
        columns[name] = value + rng.uniform(0, .01, len(y))
    frame = pd.DataFrame(columns, index=np.arange(100, 100+len(y)))
    return frame, y, groups


class RandomForestSelectionTests(unittest.TestCase):
    def test_feature_shape_order_and_missing_candidates(self):
        frame, _, _ = fixture()
        frame.loc[frame.index[0], "morph_quality_1_height"] = np.nan
        ordered = random_forest_features(frame)
        self.assertEqual(ordered.shape, (len(frame), 72))
        self.assertTrue(all(dtype == np.float32 for dtype in ordered.dtypes))
        self.assertTrue(ordered.iloc[0, :9].isna().all())
        self.assertTrue(ordered.iloc[0, 9:].notna().all())
        pd.testing.assert_frame_equal(ordered, random_forest_features(frame.iloc[:, ::-1]))
        pd.testing.assert_frame_equal(
            ordered, random_forest_features(frame.assign(class_label=1, ch4_dip_depth_adc=999)),
        )
        self.assertEqual(ordered.index.tolist(), frame.index.tolist())
        with self.assertRaisesRegex(ValueError, "Пересчитайте"):
            random_forest_features(frame.drop(columns=[MORPHOLOGY_COLUMNS[0]]))

    def test_fold_archives_are_disjoint(self):
        frame, y, groups = fixture()
        _, _, folds = _grouped_training_folds(frame, y, groups, 3, 42)
        covered = []
        for left, right in folds:
            self.assertTrue(set(groups[left]).isdisjoint(groups[right]))
            covered.extend(right)
        self.assertEqual(sorted(covered), list(range(len(frame))))

    def test_one_forest_no_ensemble_and_compatible_predict_api(self):
        frame, y, groups = fixture()
        # No previous classifier may be trained by the default RF entry point.
        with patch(
            "src.feature_extraction.real_model_selection.SoftConjunctionClassifier.fit",
            side_effect=AssertionError("Unexpected soft model fit"),
        ):
            result = select_binary_classifier(frame, y, groups, cv_folds=3, n_jobs=2)
        self.assertEqual(result.feature_set, RF_FEATURE_SET)
        self.assertEqual(len(result.members), 1)
        self.assertIsInstance(result.members[0].model.steps[-1][1], RandomForestClassifier)
        self.assertEqual(len(result.members[0].columns), 72)
        self.assertEqual(len(result.trials), 11)
        self.assertEqual(result.oof_f1, max(trial["oof_f1"] for trial in result.trials))
        p = result.predict_proba(frame)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(p, result.predict_proba(frame.iloc[:, ::-1]))
        np.testing.assert_array_equal(result.predict(frame), (p[:, 1] >= result.threshold).astype(int))
        self.assertGreater(result.oof_f1, .95)

    def test_threshold_is_f1_optimum_and_recall_constraint(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([.1, .4, .5, .8])
        t, _ = best_f1_threshold(y, p, min_recall=1.)
        self.assertEqual(t, .4)
        self.assertEqual((p[y == 1] >= t).mean(), 1.)


if __name__ == "__main__":
    unittest.main()

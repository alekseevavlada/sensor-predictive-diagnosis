import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.feature_extraction.real_feature_extractor import RealFeatureExtractor, select_real_model_features
from src.feature_extraction.real_model_selection import best_f1_threshold, select_binary_classifier


class RealModelSelectionTest(unittest.TestCase):
    def test_best_f1_cutoff_checks_all_candidates_and_uses_the_larger_tie(self):
        cutoff, score = best_f1_threshold(np.array([1, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.6]))
        self.assertEqual(cutoff, 0.9)
        self.assertAlmostEqual(score, 2 / 3)

    def test_unilateral_envelope_strength_is_measured_before_label_rules(self):
        depth = np.zeros((2, 100))
        depth[0, 40:47] = 70
        extractor = RealFeatureExtractor()
        unilateral = extractor.extract_envelope_features(depth)
        depth[1, 40:47] = 70
        mirrored = extractor.extract_envelope_features(depth)
        self.assertGreater(unilateral['env_local_3'], mirrored['env_local_3'])
        self.assertGreater(unilateral['env_candidate_score'], mirrored['env_candidate_score'])

    def test_model_selector_preserves_prediction_on_new_archive_with_raw_label_inputs_removed(self):
        labels = np.tile([0, 1, 0, 1], 6)
        archives = np.repeat([f'archive-{i}' for i in range(6)], 4)
        table = pd.DataFrame({
            'archive': archives, 'class_label': labels,
            'ch5_dip_depth_adc': labels * 40,
            'ch5_env_local_3': labels * 20 + np.arange(len(labels)) % 3,
            'ch7_env_local_3': labels * 15,
        })
        features = select_real_model_features(table)
        self.assertNotIn('ch5_dip_depth_adc', features)
        with patch('src.feature_extraction.real_model_selection._candidates',
                   return_value={'Logistic': LogisticRegression()}):
            result = select_binary_classifier(features, labels, archives, cv_folds=3)
        self.assertEqual(result.archive_folds, 3)
        self.assertEqual(len(result.trials), 3)
        self.assertEqual(result.oof_f1, 1)
        held_out = pd.DataFrame({'ch5_env_local_3': [1, 21], 'ch7_env_local_3': [0, 15]})
        probabilities = result.predict_proba(held_out)
        self.assertEqual(probabilities.shape, (2, 2))
        np.testing.assert_array_equal(probabilities[:, 1] >= result.threshold, [False, True])


if __name__ == '__main__':
    unittest.main()

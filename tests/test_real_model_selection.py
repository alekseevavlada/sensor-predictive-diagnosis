import unittest
import json
import tempfile
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from src.feature_extraction.real_model_selection import (
    CHANNELS, _feature_views, best_f1_threshold, select_binary_classifier,
)
from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, select_real_model_features, validate_real_feature_cache, REAL_FEATURE_SCHEMA_VERSION,
)


def fixture():
    rng = np.random.default_rng(42)
    y = np.tile([0, 1], 60)
    groups = np.repeat(np.arange(6), 20)
    columns = {}
    for ch in CHANNELS:
        for name in ('peak', 'candidate_score', 'new_area', 'norm_peak', 'norm_candidate_score'):
            columns[f'ch{ch}_env_{name}'] = y * 3 + rng.random(len(y))
        for rank in ('best', 'second', 'largest'):
            for name in ('height', 'score', 'width'):
                columns[f'ch{ch}_env_event_{rank}_{name}'] = y * 3 + rng.random(len(y))
    columns['cross_new_corr_max'] = rng.random(len(y))
    return pd.DataFrame(columns), y, groups


class SelectionTests(unittest.TestCase):
    def test_cache_version_and_thresholds(self):
        ex = RealFeatureExtractor()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'thresholds.json'
            path.write_text(json.dumps(ex.label_thresholds))
            frame = pd.DataFrame({'feature_schema_version': [REAL_FEATURE_SCHEMA_VERSION]})
            validate_real_feature_cache(frame, path, ex)
            with self.assertRaisesRegex(ValueError, 'Устаревшие'):
                validate_real_feature_cache(frame.assign(feature_schema_version=1), path, ex)
            ex.label_thresholds['contamination_min_depth_adc'] = 20
            with self.assertRaisesRegex(ValueError, 'Пороги'):
                validate_real_feature_cache(frame, path, ex)

    def test_fragmentation_warning(self):
        frame, _, _ = fixture()
        fragmented = pd.concat([frame, pd.DataFrame({
            f'cross_new_{i}': np.ones(len(frame)) for i in range(110)
        })], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter('error', pd.errors.PerformanceWarning)
            _feature_views(fragmented)

    def test_real_example_when_raw_available(self):
        path = Path(__file__).resolve().parents[1] / 'data/real/raw/truedata_010926.zip'
        if not path.is_file() or path.stat().st_size < 1024:
            self.skipTest('Raw archive not downloaded (Git LFS)')
        ex = RealFeatureExtractor()
        channels = ex.parser.load_episode(path, 1, 11)
        signal = next(c.w1 for c in channels['components'] if c.name == '4+7')
        old = RealFeatureExtractor(label_config={'contamination_symmetry_ratio': .25})
        self.assertEqual(old.extract_period_features(signal)['dip_depth_adc'], 0)
        features = ex.extract_period_features(signal)
        self.assertEqual(features['dip_depth_adc'], 59)
        self.assertEqual(features['dip_periods'], 14)

    def test_threshold(self):
        threshold, score = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4]))
        self.assertEqual(threshold, .3)
        self.assertEqual(score, 1.)
        threshold, _ = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([.1, .3, .2, .4]), min_recall=1.)
        self.assertLessEqual(threshold, .2)

    def test_feature_views_no_rule_features(self):
        frame, _, _ = fixture()
        frame['ch1_dip_depth_adc'] = 99
        frame['class_label'] = 1
        frame['feature_schema_version'] = REAL_FEATURE_SCHEMA_VERSION
        views = _feature_views(select_real_model_features(frame))
        self.assertNotIn('ch1_dip_depth_adc', views['envelope_all_new'])
        self.assertNotIn('class_label', views['envelope_all_new'])
        self.assertIn('event_height_1_height', views['event_dual_rank'])
        self.assertNotIn('feature_schema_version', views['event_dual_rank'])
        self.assertNotIn('ch1_env_new_area', views['envelopes'])
        self.assertIn('ch1_env_new_area', views['envelope_shape'])
        self.assertIn('norm_peak_max_to_second', views['envelope_all_new'])
        self.assertIn('event_global_1_score', views['event_global_shape'])
        self.assertNotIn('ch1_env_event_best_score', views['envelopes'])
        self.assertNotIn('ch1_dip_depth_adc', views['event_global_shape'])

    def test_stale_features_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, 'Пересчитайте'):
            _feature_views(pd.DataFrame({'ch1_env_peak': [1.]}))

    def test_train_and_predict_column_order(self):
        frame, y, groups = fixture()
        result = select_binary_classifier(frame, y, groups, cv_folds=3)
        self.assertGreaterEqual(len(result.trials), 7)
        self.assertEqual(result.archive_folds, 3)
        p = result.predict_proba(frame)
        np.testing.assert_allclose(p.sum(axis=1), 1.)
        np.testing.assert_allclose(p, result.predict_proba(frame[frame.columns[::-1]]))
        self.assertTrue(np.isfinite(p).all())

    def test_period_features_for_short_and_valid_signal(self):
        extractor = RealFeatureExtractor()
        self.assertTrue(np.isnan(extractor.extract_period_features(np.zeros(10))['amplitude_adc']))
        n = np.arange(10000)
        data = 2048 + 500 * np.sin(2 * np.pi * n / 100)
        data[4500:4800] -= 100 * np.maximum(np.sin(2 * np.pi * n[4500:4800] / 100),0)
        features = extractor.extract_period_features(data)
        self.assertGreater(features['env_new_area'], 0)
        self.assertGreater(features['env_new_width'], 0)
        self.assertTrue(np.isfinite(features['env_new_local_snr']))
        self.assertGreater(features['env_event_best_height'], 0)
        self.assertGreater(features['env_event_best_area'], 0)

    def test_symmetric_excursion_not_contamination(self):
        ex = RealFeatureExtractor()
        n = np.arange(20000)
        carrier = np.sin(2*np.pi*n/100)
        ideal = 2048 + 400*carrier
        symmetric = ideal.copy()
        symmetric[5000:6000] = 2048 + 340*carrier[5000:6000]
        asymmetric = ideal.copy()
        asymmetric[5000:6000] -= 60*np.maximum(carrier[5000:6000], 0)
        self.assertEqual(ex.extract_period_features(ideal)['dip_depth_adc'], 0)
        self.assertEqual(ex.extract_period_features(symmetric)['dip_depth_adc'], 0)
        self.assertAlmostEqual(ex.extract_period_features(asymmetric)['dip_depth_adc'], 60)

    def test_review_queue_does_not_change_labels(self):
        frame = pd.DataFrame({
            'archive': ['a', 'b'], 'episode': [0, 0], 'part': [0, 0], 'class_label': [0, 1],
            'ch4_env_event_largest_height': [50., 60.], 'ch4_dip_depth_adc': [0., 60.],
            'ch4_env_event_largest_score': [20., 30.],
        })
        queue = RealFeatureExtractor().review_ideal_candidates(frame)
        self.assertEqual(queue.archive.tolist(), ['a'])
        self.assertEqual(queue.channel.tolist(), [4])
        self.assertEqual(frame.class_label.tolist(), [0, 1])

    def test_event_features_empty_and_no_label_rule(self):
        ex = RealFeatureExtractor()
        f = ex.extract_event_features(np.zeros((2, 80)))
        self.assertEqual(f['env_event_count'], 0)
        self.assertEqual(f['env_event_best_score'], 0)
        self.assertFalse(any('dip_depth' in name or 'class_label' in name for name in f))


if __name__ == '__main__':
    unittest.main()

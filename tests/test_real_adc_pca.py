import unittest

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor,
    pca_diagnostics,
    select_real_model_features,
)


class RealAdcPcaTest(unittest.TestCase):
    def test_absolute_adc_envelope_is_distinct_from_half_range(self):
        extractor = RealFeatureExtractor()
        phase = 2 * np.pi * np.arange(10_000) / 100
        measured = [
            extractor.extract_period_features(np.rint(2551 + 792 * np.sin(phase))),
            extractor.extract_period_features(np.rint(2529.5 + 680 * np.cos(phase))),
        ]
        self.assertEqual(measured[0]['lower_envelope_adc'], 1759)
        self.assertEqual(measured[0]['upper_envelope_adc'], 3343)
        self.assertEqual(measured[0]['amplitude_adc'], 792)

        normal = {'sin_SNR_dB': 25, 'cos_SNR_dB': 25, 'ellipse_phase_shift_deg': 90}
        for channel, figures in zip((1, 3), measured):
            normal.update({f'ch{channel}_{key}': value for key, value in figures.items()})
        loss = {**normal, 'ch1_amplitude_adc': 700}
        labeled = extractor.auto_label_features(pd.DataFrame([normal, loss]))
        self.assertEqual(labeled['class_label'].tolist(), [0, 2])
        audit = extractor.threshold_diagnostics(labeled)['amplitude_by_channel']['1']
        self.assertEqual(audit['reference_half_range_adc'], 800.25)
        self.assertEqual(audit['rows_above_loss_threshold'], 1)

    def test_absolute_peak_is_rejected_as_a_twelve_bit_half_range_reference(self):
        with self.assertRaisesRegex(ValueError, 'полуразмах'):
            RealFeatureExtractor(label_config={'reference_amplitude_adc': {1: 3500}})

    def test_pca_scales_the_same_numeric_inputs_used_for_the_model(self):
        features = pd.DataFrame({
            'class_label': [0, 0, 1, 1, 2, 2],
            'archive': ['a', 'a', 'b', 'b', 'c', 'c'],
            'episode': [0, 1, 2, 3, 4, 5],
            'ch1_upper_envelope_adc': [3500, 3250, 3200, 3400, 3400, 3300],
            'ch1_lower_envelope_adc': [1750, 1750, 1700, 1700, 1700, 1700],
            'sin_RMS': [0.23, 0.17, 0.03, 0.7, 0.21, 0.3],
            'cos_kurtosis': [2.2, 1.7, 5.0, 1.3, 3.2, 1.1],
        })
        inputs = select_real_model_features(features)
        self.assertEqual(inputs.columns.tolist(), ['sin_RMS', 'cos_kurtosis'])
        projection, report = pca_diagnostics(features)
        expected = PCA(n_components=2, svd_solver='full').fit_transform(StandardScaler().fit_transform(inputs))
        np.testing.assert_allclose(projection[['PC1', 'PC2']], expected)
        self.assertEqual(report['feature_scaling'], 'standard')


if __name__ == '__main__':
    unittest.main()

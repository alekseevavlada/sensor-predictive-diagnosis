import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, pca_diagnostics, plot_pca_projection,
)


def waveform(amplitude, events=(), samples_per_period=100):
    period = np.arange(100 * samples_per_period) // samples_per_period
    phase = 2 * np.pi * np.arange(period.size) / samples_per_period
    signal = amplitude * np.sin(phase)
    for event_definition in events:
        start, duration, side, *scale = event_definition
        event = (period >= start) & (period < start + duration)
        if side:
            event &= signal * side > 0
        signal[event] *= scale[0] if scale else 0.65
    return np.rint(signal + 2048).astype(np.uint16)


def pack_channels(first, second):
    return np.column_stack([
        first & 0xFF,
        (first >> 8) | ((second & 0x0F) << 4),
        second >> 4,
    ]).astype(np.uint8).tobytes()


class RealFeatureExtractorTest(unittest.TestCase):
    def test_local_dips_reject_symmetry_and_repeated_distortion(self):
        extractor = RealFeatureExtractor()
        cases = [
            ('upper', [(23, 1, 1)], 1),
            ('lower', [(35, 20, -1)], 20),
            ('overlong', [(35, 21, 1)], 0),
            ('symmetric', [(35, 5, 0)], 0),
            ('mirrored', [(35, 1, 1), (39, 1, -1)], 0),
            ('periodic', [(23, 2, 1), (33, 2, 1), (43, 2, 1)], 0),
        ]
        for name, events, periods in cases:
            with self.subTest(name=name):
                features = extractor.extract_period_features(waveform(800, events, samples_per_period=125))
                self.assertEqual(features['dip_periods'], periods)
                self.assertEqual(features['amplitude_adc'], 800)
                self.assertEqual(features['dip_depth_adc'] >= 80, periods > 0)

    def test_delayed_mirror_can_be_below_the_main_threshold(self):
        signal = waveform(800, [(34, 1, 1, 0.83), (39, 1, -1, 0.91)])
        features = RealFeatureExtractor().extract_period_features(signal)
        self.assertEqual(features['dip_periods'], 0)

    def test_shallow_edges_count_in_the_duration(self):
        signal = waveform(800, [(34, 24, 1, 0.91), (40, 6, 1, 0.86)])
        features = RealFeatureExtractor().extract_period_features(signal)
        self.assertEqual(features['dip_periods'], 0)

    @staticmethod
    def features_from_waveform(extractor, signal):
        primary = extractor.extract_period_features(signal)
        secondary = extractor.extract_period_features(waveform(693))
        return {
            **{f'ch1_{name}': value for name, value in primary.items()},
            **{f'ch3_{name}': value for name, value in secondary.items()},
            'sin_SNR_dB': 24, 'cos_SNR_dB': 24, 'ellipse_phase_shift_deg': 90,
        }

    def test_labels_shallow_isolated_dip_and_obeys_configured_threshold(self):
        small_dip = waveform(800, [(30, 2, 1, 0.93)])
        extractor = RealFeatureExtractor()
        features = self.features_from_waveform(extractor, small_dip)
        labeled = extractor.auto_label_features(pd.DataFrame([features]))
        self.assertEqual(labeled.loc[0, 'class_label'], 1)
        self.assertLess(labeled.loc[0, 'ch1_dip_depth_adc'], 80)

        stricter = RealFeatureExtractor(label_config={'contamination_min_depth_adc': 80})
        label = stricter.auto_label_features(pd.DataFrame([features]))
        self.assertEqual(label.loc[0, 'class_label'], 0)

    def test_distant_mirror_with_comparable_shape_is_rejected(self):
        mirrored = waveform(800, [(24, 5, 1, 0.92), (70, 5, -1, 0.956)])
        extractor = RealFeatureExtractor()
        features = self.features_from_waveform(extractor, mirrored)
        labeled = extractor.auto_label_features(pd.DataFrame([features]))
        self.assertEqual(labeled.loc[0, 'class_label'], 0)
        self.assertEqual(labeled.loc[0, 'ch1_dip_periods'], 0)

    def test_full_scale_outliers_from_sum_or_component_are_unlabeled(self):
        normal = pack_channels(waveform(800), np.roll(waveform(693), 25))
        full_scale = waveform(2000) - 48
        extractor = RealFeatureExtractor()
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'truedata_test.zip'
            with ZipFile(archive, 'w') as output:
                output.writestr('ADC_CH1+3_PART0_EP0.bin', normal)
                output.writestr('ADC_CH1+3_PART0_EP1.bin', pack_channels(full_scale, waveform(693)))
                output.writestr('ADC_CH1+3_PART0_EP2.bin', normal)
                output.writestr('ADC_CH5+9_PART0_EP2.bin', pack_channels(waveform(529), full_scale))
            labeled = extractor.auto_label_features(pd.DataFrame(extractor.process_archive(archive)))
        self.assertEqual(labeled['class_label'].tolist(), [0, -1, -1])
        report = extractor.threshold_diagnostics(labeled)
        self.assertEqual([row['adc_outlier_channels'] for row in report['adc_outliers']], ['1', '9'])


    def test_reads_both_component_pairs_and_ignores_archive_name(self):
        first = waveform(800)
        second = np.roll(waveform(693), 25)
        packed_sum = pack_channels(first, second)
        fat_entry = b'AD~26081BIN \x00'
        corrupt = packed_sum[:30] + fat_entry + packed_sum[30 + len(fat_entry):]
        extractor = RealFeatureExtractor()

        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'truedata_test.zip'
            with ZipFile(archive, 'w') as output:
                for episode in range(3):
                    output.writestr(
                        f'dirtydata_test/ADC_CH1+3_PART0_EP{episode}.bin', b'12345678' + packed_sum
                    )
                output.writestr(
                    'dirtydata_test/ADC_CH5+9_PART0_EP1.bin',
                    pack_channels(waveform(529), waveform(553, [(35, 3, -1)])),
                )
                output.writestr(
                    'dirtydata_test/ADC_CH4+7_PART0_EP2.bin',
                    pack_channels(waveform(398, [(35, 3, 1)]), waveform(570)),
                )
                output.writestr('dirtydata_test/ADC_CH1+3_PART0_EP3.bin', corrupt)

            channels = extractor.parser.load_episode(archive, episode=0)
            np.testing.assert_array_equal(channels['sum'].w1, first)
            np.testing.assert_array_equal(channels['sum'].w2, second)
            features = pd.DataFrame(extractor.process_archive(archive))

        labeled = extractor.auto_label_features(features)
        self.assertEqual(labeled['episode'].tolist(), [0, 1, 2])
        self.assertEqual(labeled['class_label'].tolist(), [0, 1, 1])
        self.assertEqual(labeled.loc[1, 'ch9_dip_periods'], 3)
        self.assertEqual(labeled.loc[2, 'ch4_dip_periods'], 3)

    def test_auto_label_applies_adc_thresholds_and_preserves_class_ids(self):
        normal = {
            'ch1_amplitude_adc': 800.25,
            'ch3_amplitude_adc': 692.5,
            'ch1_dip_depth_adc': 0,
            'ch3_dip_depth_adc': 0,
            'ch1_dip_periods': 0,
            'ch3_dip_periods': 0,
            'sin_SNR_dB': 25.0,
            'cos_SNR_dB': 25.0,
            'ellipse_phase_shift_deg': -90.0,
        }
        features = pd.DataFrame([
            normal,
            {**normal, 'ch1_amplitude_adc': 700.5},
            {**normal, 'ch1_amplitude_adc': 700.25},
            {**normal, 'ch9_amplitude_adc': 503.0},
            {**normal, 'ch9_amplitude_adc': 503.0, 'ch5_dip_depth_adc': 120, 'ch5_dip_periods': 20},
            {**normal, 'ch9_dip_depth_adc': 120, 'ch9_dip_periods': 21},
            {**normal, 'sin_SNR_dB': 12.0, 'cos_SNR_dB': 13.0},
            {**normal, 'ellipse_phase_shift_deg': -80.0},
            {**normal, 'ch3_amplitude_adc': np.inf},
        ])

        labeled = RealFeatureExtractor().auto_label_features(features)
        self.assertEqual(labeled['class_label'].tolist(), [0, 0, 2, 2, 5, 0, 3, 4, -1])

    def test_all_combined_class_ids(self):
        combinations = [
            (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4),
            (1, 2, 3), (1, 2, 4), (1, 3, 4), (2, 3, 4), (1, 2, 3, 4),
        ]
        rows = [
            {
                'ch1_amplitude_adc': 800,
                'ch3_amplitude_adc': 692,
                'ch5_amplitude_adc': 450 if 2 in defects else 528,
                'ch1_dip_depth_adc': 140 if 1 in defects else 0,
                'ch1_dip_periods': 3 if 1 in defects else 0,
                'ch3_dip_depth_adc': 0,
                'ch3_dip_periods': 0,
                'sin_SNR_dB': 12 if 3 in defects else 25,
                'cos_SNR_dB': 12 if 3 in defects else 25,
                'ellipse_phase_shift_deg': 80 if 4 in defects else 90,
            }
            for defects in combinations
        ]
        extractor = RealFeatureExtractor()
        labels = extractor.auto_label_features(pd.DataFrame(rows))
        self.assertEqual(labels['class_label'].tolist(), [*range(5, 15), -1])
        self.assertEqual(extractor.threshold_diagnostics(labels)['cooccurrence_counts']['noise']['contamination'], 4)

    def test_pca_excludes_rule_inputs_and_reports_rare_classes(self):
        features = pd.DataFrame({
            'class_label': [0, 0, 5, 5, 8],
            'archive': ['a', 'b', 'a', 'b', 'a'],
            'episode': [0, 1, 2, 3, 4],
            'part': [0, 1, 2, 3, 4],
            'ch5_amplitude_adc': [520, 520, 460, 460, 460],
            'ch5_dip_depth_adc': [0, 0, 100, 100, 0],
            'sin_SNR_dB': [20, 20, 20, 20, 10],
            'ellipse_phase_shift_deg': [90, 91, 89, 88, 90],
            'sin_RMS': [0.1, 0.2, 0.3, 0.9, 0.5],
            'cos_kurtosis': [0.2, 0.1, 0.9, 0.9, 0.5],
        })
        projection, report = pca_diagnostics(features)
        self.assertEqual(report['features'], ['sin_RMS', 'cos_kurtosis'])
        self.assertEqual(report['class_counts'], {'0': 2, '5': 2, '8': 1})
        self.assertIsNone(report['silhouette_by_class']['8'])
        self.assertEqual(projection['class_label'].tolist(), features['class_label'].tolist())

    def test_diagnostic_pca_does_not_fit_on_labels_and_uses_previous_format(self):
        extractor = RealFeatureExtractor()
        rows = pd.DataFrame([
            self.features_from_waveform(extractor, waveform(800)),
            self.features_from_waveform(extractor, waveform(740, [(30, 2, 1, 0.93)])),
            self.features_from_waveform(extractor, waveform(600)),
        ])
        rows['class_label'] = [0, 1, 2]
        before, report = pca_diagnostics(rows, extractor)
        after, _ = pca_diagnostics(rows.assign(class_label=[1, 2, 0]), extractor)
        np.testing.assert_allclose(before[['PC1', 'PC2']], after[['PC1', 'PC2']])
        self.assertEqual(report['feature_scaling'], 'physical_thresholds')
        fig = plot_pca_projection(before, report, {0: 'Ideal', 1: 'Contamination', 2: 'AmpLoss'})
        np.testing.assert_array_equal(fig.get_size_inches(), [10, 8])
        self.assertEqual(fig.axes[0].collections[0].get_alpha(), 0.7)
        self.assertEqual([text.get_text() for text in fig.axes[0].get_legend().texts],
                         ['Ideal', 'Contamination', 'AmpLoss'])
        plt.close(fig)

    def test_previous_feature_tables_require_period_extraction(self):
        features = pd.DataFrame([{'sin_RMS': 0.27, 'cos_RMS': 0.22, 'class_label': 1}])
        labeled = RealFeatureExtractor().auto_label_features(features)
        self.assertEqual(labeled['class_label'].tolist(), [-1])


if __name__ == '__main__':
    unittest.main()

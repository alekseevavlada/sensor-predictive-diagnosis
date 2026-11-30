import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.feature_extraction.real_feature_extractor import RealFeatureExtractor


def waveform(amplitude, events=(), samples_per_period=100):
    period = np.arange(100 * samples_per_period) // samples_per_period
    phase = 2 * np.pi * np.arange(period.size) / samples_per_period
    signal = amplitude * np.sin(phase)
    for start, duration, side in events:
        event = (period >= start) & (period < start + duration)
        if side:
            event &= signal * side > 0
        signal[event] *= 0.65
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

    def test_previous_feature_tables_require_period_extraction(self):
        features = pd.DataFrame([{'sin_RMS': 0.27, 'cos_RMS': 0.22, 'class_label': 1}])
        labeled = RealFeatureExtractor().auto_label_features(features)
        self.assertEqual(labeled['class_label'].tolist(), [-1])


if __name__ == '__main__':
    unittest.main()

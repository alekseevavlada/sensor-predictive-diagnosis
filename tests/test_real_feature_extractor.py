import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from src.feature_extraction.real_feature_extractor import RealFeatureExtractor


class RealFeatureExtractorTest(unittest.TestCase):
    def test_reads_recording_condition_and_excludes_corrupt_adc(self):
        phase = 2 * np.pi * np.arange(2000) / 100
        sin = np.rint(2048 + 800 * np.sin(phase)).astype(np.uint16)
        cos = np.rint(2048 + 660 * np.cos(phase)).astype(np.uint16)
        packed = np.column_stack([
            sin & 0xFF,
            (sin >> 8) | ((cos & 0x0F) << 4),
            cos >> 4,
        ]).astype(np.uint8).tobytes()
        fat_entry = b'AD~26081BIN \x00'
        corrupt = packed[:30] + fat_entry + packed[30 + len(fat_entry):]
        extractor = RealFeatureExtractor()

        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / 'truedata_test.zip'
            with ZipFile(archive, 'w') as output:
                output.writestr('dirtydata_test/ADC_CH1+3_PART0_EP0.bin', b'12345678' + packed)
                output.writestr('truedata_test/ADC_CH1+3_PART0_EP1.bin', packed)
                output.writestr('truedata_test/ADC_CH1+3_PART0_EP2.bin', corrupt)

            channels = extractor.parser.load_episode(archive, episode=0)
            np.testing.assert_array_equal(channels['sum'].w1, sin)
            np.testing.assert_array_equal(channels['sum'].w2, cos)
            features = pd.DataFrame(extractor.process_archive(archive))

        labeled = extractor.auto_label_features(features)
        self.assertEqual(labeled['episode'].tolist(), [0, 1])
        self.assertEqual(labeled['class_label'].tolist(), [1, 0])

    def test_detects_independent_defects_and_leaves_invalid_rows_unlabeled(self):
        normal = {
            'recording_condition': 'reference',
            'sin_RMS': 0.276,
            'cos_RMS': 0.228,
            'sin_SNR_dB': 25.0,
            'cos_SNR_dB': 25.0,
            'ellipse_phase_shift_deg': -90.0,
        }
        features = pd.DataFrame([
            normal,
            {**normal, 'cos_RMS': 0.21},
            {**normal, 'sin_RMS': 0.20, 'cos_RMS': 0.18},
            {**normal, 'sin_SNR_dB': 12.0, 'cos_SNR_dB': 13.0},
            {**normal, 'ellipse_phase_shift_deg': -80.0},
            {**normal, 'recording_condition': 'contaminated', 'ellipse_phase_shift_deg': -80.0},
            {**normal, 'cos_RMS': np.inf},
        ])

        labeled = RealFeatureExtractor().auto_label_features(features)
        self.assertEqual(labeled['class_label'].tolist(), [0, 0, 2, 3, 4, 7, -1])

    def test_legacy_contamination_fallback_pairs_depth_and_duration(self):
        normal = {
            'sin_RMS': 0.276,
            'cos_RMS': 0.228,
            'sin_SNR_dB': 25.0,
            'cos_SNR_dB': 25.0,
            'ellipse_phase_shift_deg': 90.0,
            'comp_5+9_w1_max_deviation_depth': 0.40,
            'comp_5+9_w1_max_deviation_duration_periods': 1,
            'comp_5+9_w2_max_deviation_depth': 0.15,
            'comp_5+9_w2_max_deviation_duration_periods': 4,
        }
        features = pd.DataFrame([
            normal,
            {**normal, 'comp_5+9_w1_max_deviation_duration_periods': 17},
            {**normal, 'recording_condition': 'reference',
             'comp_5+9_w1_max_deviation_duration_periods': 17},
        ])
        features['recording_condition'] = features['recording_condition'].astype('string')

        labeled = RealFeatureExtractor().auto_label_features(features)
        self.assertEqual(labeled['class_label'].tolist(), [0, 1, 0])


if __name__ == '__main__':
    unittest.main()

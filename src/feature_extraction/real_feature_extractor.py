# src/feature_extraction/real_feature_extractor.py
# python -m src.feature_extraction.real_feature_extractor   
import os
import zipfile
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import StandardScaler
from typing import Dict, Iterator, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone

from src.feature_extraction.contamination_candidates import cycle_morphology, summarize_candidates
from pathlib import Path
from itertools import combinations
import logging
import yaml
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SignalConfig:
    fs: int = 200000
    f_sig: int = 2000
    adc_bits: int = 12        
    adc_max: int = 4095      
    dtype: np.dtype = np.dtype('uint8') 
    normalize: bool = True

@dataclass
class ChannelData:
    name: str
    w1: np.ndarray  
    w2: np.ndarray  
    normalized_w1: np.ndarray  
    normalized_w2: np.ndarray 
    episode: int
    part: int

    @property
    def raw(self) -> np.ndarray:
        return self.w1
    
    @property
    def normalized(self) -> np.ndarray:
        return self.normalized_w1


class RealSignalParser:
    FILE_PATTERN = re.compile(
        r'ADC_CH(?P<channels>\d+\+\d+)_PART(?P<part>\d+)_EP(?P<episode>\d+)\.bin',
        re.IGNORECASE
    )
    FAT_DIRECTORY_ENTRY = re.compile(rb'AD~[0-9A-F]{5}BIN\x20\x00')
    
    def __init__(self, config: SignalConfig = None):
        self.config = config or SignalConfig()
        
    def discover_archives(self, raw_dir: str) -> List[Path]:
        raw_path = Path(raw_dir)
        archives = sorted([*raw_path.glob('truedata_*.zip'), *raw_path.glob('dirtydata_*.zip')])
        logger.info(f"Найдено {len(archives)} архивов в {raw_dir}")
        return archives

    def parse_filename(self, filename: str) -> Optional[Dict]:
        basename = os.path.basename(filename)

        match = self.FILE_PATTERN.fullmatch(basename)
        if not match:
            return None
        
        channels_str = match.group('channels')
        ch1, ch2 = map(int, channels_str.split('+'))
        
        return {
            'channels': (ch1, ch2),
            'channels_str': channels_str,
            'part': int(match.group('part')),
            'episode': int(match.group('episode')),
            'is_sum': (ch1, ch2) == (1, 3),  
            'is_quadrature': (ch1, ch2) == (14, 15),
            'is_component': not ((ch1, ch2) == (1, 3) or (ch1, ch2) == (14, 15))
        }
    
    def read_binary_file(self, zip_path: Path, filename: str) -> Tuple[np.ndarray, np.ndarray]:
        with zipfile.ZipFile(zip_path) as archive:
            return self._decode_binary(archive.read(filename), filename)

    def _decode_binary(self, data: bytes, filename: str) -> Tuple[np.ndarray, np.ndarray]:
        if self.FAT_DIRECTORY_ENTRY.search(data):
            logger.warning("В записи %s найдены данные каталога FAT", filename)
            return np.array([]), np.array([])

        # В архивах встречаются записи без заголовка и с 8-байтным
        # заголовком. Каждая пара 12-битных отсчетов занимает 3 байта
        remainder = len(data) % 3
        if remainder == 0:
            offset = 0
        elif remainder == 2:
            offset = 8
        else:
            logger.warning("Некорректный размер записи %s: %d байт", filename, len(data))
            return np.array([]), np.array([])

        samples_per_period = int(self.config.fs / self.config.f_sig)
        n_samples = (len(data) - offset) // 3
        if n_samples < samples_per_period * 10:
            logger.warning("В записи %s меньше 10 периодов (%d отсчётов)", filename, n_samples)
            return np.array([]), np.array([])

        low, middle, high = np.frombuffer(data, dtype=np.uint8, offset=offset).reshape(-1, 3).T
        low, middle, high = (channel.astype(np.uint16) for channel in (low, middle, high))
        w1 = low | ((middle & 0x0F) << 8)
        w2 = (middle >> 4) | (high << 4)
        return w1.astype(np.float64), w2.astype(np.float64)

    def normalize_adc(self, data: np.ndarray) -> np.ndarray:
        if not self.config.normalize or len(data) == 0:
            return data

        data_centered = data - np.mean(data)

        return data_centered / 2047.5
    
    def load_episode(self, zip_path: Path, episode: int, part: int = 0) -> Dict[str, ChannelData]:
        with zipfile.ZipFile(zip_path) as archive:
            entries = []
            for filename in archive.namelist():
                parsed = self.parse_filename(filename)
                if parsed and (parsed['episode'], parsed['part']) == (episode, part):
                    entries.append((filename, parsed))
            return self._load_channels(archive, entries)

    def _load_channels(self, archive: zipfile.ZipFile, entries: List[Tuple[str, Dict]]) -> Dict[str, ChannelData]:
        channels = {}
        for filename, parsed in entries:
            w1, w2 = self._decode_binary(archive.read(filename), filename)
            if not w1.size:
                continue
            channel = ChannelData(
                name=parsed['channels_str'],
                w1=w1,
                w2=w2,
                normalized_w1=self.normalize_adc(w1),
                normalized_w2=self.normalize_adc(w2),
                episode=parsed['episode'],
                part=parsed['part'],
            )
            if parsed['is_sum']:
                channels['sum'] = channel
            elif parsed['is_quadrature']:
                channels['quadrature'] = channel
            else:
                channels.setdefault('components', []).append(channel)
        return channels

    def iter_episodes(self, zip_path: Path) -> Iterator[Dict]:
        with zipfile.ZipFile(zip_path) as archive:
            episodes = {}
            for filename in archive.namelist():
                parsed = self.parse_filename(filename)
                if parsed:
                    key = (parsed['episode'], parsed['part'])
                    episodes.setdefault(key, []).append((filename, parsed))

            if not episodes:
                logger.warning("В %s нет файлов ADC_CH", zip_path.name)
                return
            logger.info("Найдено %d частей эпизодов в %s", len(episodes), zip_path.name)

            for (episode, part), entries in sorted(episodes.items()):
                channels = self._load_channels(archive, entries)
                if channels:
                    yield {
                        'episode': episode,
                        'part': part,
                        'channels': channels,
                        'archive': zip_path.name,
                    }

    def load_all_episodes(self, zip_path: Path) -> List[Dict]:
        return list(self.iter_episodes(zip_path))

    def analyze_archive_structure(self, zip_path: Path) -> Dict:
        structure = {
            'total_files': 0,
            'channels_found': set(),
            'episodes': set(),
            'parts': set(),
            'has_sum': False,
            'has_quadrature': False,
            'component_channels': []
        }
        
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for filename in zf.namelist():
                parsed = self.parse_filename(filename)
                if parsed is None:
                    continue
                
                structure['total_files'] += 1
                structure['channels_found'].add(parsed['channels_str'])
                structure['episodes'].add(parsed['episode'])
                structure['parts'].add(parsed['part'])
                
                if parsed['is_sum']:
                    structure['has_sum'] = True
                elif parsed['is_quadrature']:
                    structure['has_quadrature'] = True
                elif parsed['is_component']:
                    structure['component_channels'].append(parsed['channels_str'])
        
        structure['channels_found'] = sorted(structure['channels_found'])
        structure['episodes'] = sorted(structure['episodes'])
        structure['parts'] = sorted(structure['parts'])
        structure['component_channels'] = sorted(set(structure['component_channels']))
        
        return structure


class RotationDirectionDetector:
    """Определение направления вращения"""

    @staticmethod
    def detect_direction(sin_signal: np.ndarray, cos_signal: np.ndarray) -> int:
        sin_signal = np.real(np.asarray(sin_signal, dtype=np.float64))
        cos_signal = np.real(np.asarray(cos_signal, dtype=np.float64))

        analytic_signal = sin_signal + 1j * cos_signal

        phase = np.unwrap(np.angle(analytic_signal))
        phase_diff = np.diff(phase)
        median_diff = np.median(phase_diff)
        
        return 1 if median_diff > 0 else -1
    
    @staticmethod
    def correct_direction(sin_signal: np.ndarray, cos_signal: np.ndarray, 
                         target_direction: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        current_dir = RotationDirectionDetector.detect_direction(sin_signal, cos_signal)
        
        if current_dir != target_direction:
            cos_corrected = -cos_signal
            logger.info("Направление вращения скорректировано (инверсия cos)")
            return sin_signal, cos_corrected
        
        return sin_signal, cos_signal


REAL_FEATURE_SCHEMA_VERSION = 4


class RealFeatureExtractor:
    SUM_CHANNELS = (1, 3)
    COMPONENT_PAIRS = {'5+9': (5, 9), '4+7': (4, 7)}
    DIAGNOSTIC_CHANNELS = (1, 3, 4, 5, 7, 9)

    def __init__(self, config: SignalConfig = None, feature_config: Dict = None, label_config: Dict = None):
        self.config = config or SignalConfig()
        self.feature_config = feature_config or {}
        self.parser = RealSignalParser(config)
        self.direction_detector = RotationDirectionDetector()
        # Опорные амплитуды медианы полуразмаха в штатных сериях truedata
        overrides = {
            **self.feature_config.get('real', {}).get('auto_label', {}),
            **(label_config or {}),
        }
        reference_amplitude = {1: 800.25, 3: 692.5, 4: 397.5, 5: 528.5, 7: 569.5, 9: 553.0}
        reference_amplitude.update({
            int(channel): float(value) for channel, value in overrides.get('reference_amplitude_adc', {}).items()
        })
        if any(not 0 < value <= self.config.adc_max / 2 for value in reference_amplitude.values()):
            raise ValueError("reference_amplitude_adc задаёт полуразмах в пределах 0 < A <= adc_max / 2.")
        self.label_thresholds = {
            'amplitude_loss_sum_adc': 100,
            'amplitude_loss_component_adc': 50,
            'adc_outlier_span_fraction': 0.95,
            'contamination_min_depth_adc': 35,
            'contamination_max_periods': 20,
            'contamination_symmetry_gap_periods': 12,
            'contamination_symmetry_ratio': 0.40,
            'contamination_distant_mirror_ratio': 0.50,
            'noise_snr_db': 15.0,
            'phase_deviation_deg': 5.0,
            **overrides,
            'reference_amplitude_adc': reference_amplitude,
        }
        self._cycle_band = (
            0.45 * self.config.f_sig, min(2.3 * self.config.f_sig, 0.49 * self.config.fs)
        )
        self._cycle_filter = butter(
            3, self._cycle_band, btype='bandpass', fs=self.config.fs, output='sos'
        )
        
    def extract_spectral_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        n = len(signal)
        if n == 0:
            return features

        dc_level = float(np.mean(signal))
        features[f'{prefix}DC_level'] = dc_level
        signal_ac = signal - dc_level

        window = np.hanning(n)
        fft_vals = fft(signal_ac * window)
        fft_freqs = fftfreq(n, d=1.0/self.config.fs)
        
        window_sum = np.sum(window)
        fft_magnitude = (2.0 * np.abs(fft_vals)) / window_sum
        
        pos_freqs = fft_freqs[:n//2]
        pos_mag = fft_magnitude[:n//2]
        freq_resolution = self.config.fs / n

        expected_freq = self.config.f_sig
        min_search_freq = expected_freq * 0.5
        max_search_freq = expected_freq * 2.0
        
        search_start = max(1, int(min_search_freq / freq_resolution))
        search_end = min(n // 2, int(max_search_freq / freq_resolution))
        
        candidate_idx = search_start + np.argmax(pos_mag[search_start:search_end])
        candidate_freq = pos_freqs[candidate_idx]
        candidate_amp = pos_mag[candidate_idx]
        
        # Проверка на субгармоники
        if candidate_freq > expected_freq * 1.5:
            for divisor in [2, 3]:
                sub_freq = candidate_freq / divisor
                if sub_freq < min_search_freq: continue
                
                sub_idx = int(sub_freq / freq_resolution)
                window_bins = max(1, int(50.0 / freq_resolution))
                sub_start = max(search_start, sub_idx - window_bins)
                sub_end = min(search_end, sub_idx + window_bins)
                
                if sub_start < sub_end:
                    sub_peak_idx = sub_start + np.argmax(pos_mag[sub_start:sub_end])
                    sub_peak_amp = pos_mag[sub_peak_idx]
                    if sub_peak_amp > candidate_amp * 0.3:
                        candidate_idx = sub_peak_idx
                        candidate_freq = sub_freq
                        candidate_amp = sub_peak_amp
                        break
        
        fundamental_idx = candidate_idx
        fundamental_freq = float(candidate_freq)
        fundamental_amp = float(candidate_amp)

        features[f'{prefix}expected_rms'] = float(fundamental_amp / 1.414)
        
        signal_band_half_width_hz = 500.0 
        signal_band_start = max(0, fundamental_idx - int(signal_band_half_width_hz / freq_resolution))
        signal_band_end = min(n//2, fundamental_idx + int(signal_band_half_width_hz / freq_resolution))
        signal_power = np.sum(pos_mag[signal_band_start:signal_band_end]**2)

        noise_mask = np.ones(n//2, dtype=bool)
        noise_mask[signal_band_start:signal_band_end] = False

        for h in range(2, 6):
            harm_idx = int(fundamental_freq * h / freq_resolution)
            harm_start = max(0, harm_idx - int(100/freq_resolution))
            harm_end = min(n//2, harm_idx + int(100/freq_resolution))
            noise_mask[harm_start:harm_end] = False

        noise_mask[:int(100/freq_resolution)] = False
        
        noise_power = np.sum(pos_mag[noise_mask]**2)

        if noise_power > 1e-10:
            snr_db = float(10 * np.log10(signal_power / noise_power))
        else:
            snr_db = 100.0  
        
        features[f'{prefix}SNR_dB'] = snr_db

        if signal_power > 1e-10:
            features[f'{prefix}noise_to_signal_ratio'] = float(np.sqrt(noise_power / signal_power))
        else:
            features[f'{prefix}noise_to_signal_ratio'] = 0.0

        harmonics = []
        max_harmonic = self.feature_config.get('classical', {}).get('max_harmonic', 5)

        for h in range(2, max_harmonic + 1):
            target_freq = fundamental_freq * h
            if target_freq > self.config.fs / 2:
                break
            
            freq_idx = np.argmin(np.abs(pos_freqs - target_freq))
            window_bins = 2
            start = max(fundamental_idx + 1, freq_idx - window_bins)
            end = min(n//2, freq_idx + window_bins)
            
            if start < end:
                harmonic_amp = float(np.max(pos_mag[start:end]))
            else:
                harmonic_amp = 0.0
                
            harmonics.append(harmonic_amp)
            features[f'{prefix}H{h}_amplitude'] = harmonic_amp
        
        if fundamental_amp > 1e-6:
            thd = np.sqrt(sum(h**2 for h in harmonics)) / fundamental_amp
            features[f'{prefix}THD_percent'] = float(thd * 100)
            features[f'{prefix}THD_dB'] = float(20 * np.log10(thd + 1e-10))
        else:
            features[f'{prefix}THD_percent'] = 0.0
            features[f'{prefix}THD_dB'] = -100.0
        
        features[f'{prefix}H1_amplitude'] = fundamental_amp
        features[f'{prefix}H1_frequency'] = fundamental_freq
        
        return features
    
    def extract_statistical_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        features[f'{prefix}mean'] = np.mean(signal)
        features[f'{prefix}median'] = np.median(signal)
        features[f'{prefix}std'] = np.std(signal)
        features[f'{prefix}variance'] = np.var(signal)
        features[f'{prefix}RMS'] = np.sqrt(np.mean(signal**2))
        features[f'{prefix}skewness'] = stats.skew(signal)
        features[f'{prefix}kurtosis'] = stats.kurtosis(signal)

        try:
            skew_val = stats.skew(signal)
            features[f'{prefix}skewness'] = float(skew_val) if not np.isnan(skew_val) else 0.0
        except Exception:
            features[f'{prefix}skewness'] = 0.0
            
        try:
            kurt_val = stats.kurtosis(signal)
            features[f'{prefix}kurtosis'] = float(kurt_val) if not np.isnan(kurt_val) else 0.0
        except Exception:
            features[f'{prefix}kurtosis'] = 0.0
        
        peak = np.max(np.abs(signal))
        rms = features[f'{prefix}RMS']
        features[f'{prefix}crest_factor'] = peak / (rms + 1e-10)
        features[f'{prefix}zero_crossing_rate'] = np.sum(np.diff(np.signbit(signal))) / len(signal)
        
        envelope = np.abs(hilbert(signal))
        features[f'{prefix}envelope_mean'] = np.mean(envelope)
        features[f'{prefix}envelope_std'] = np.std(envelope)
        features[f'{prefix}envelope_max'] = np.max(envelope)
        features[f'{prefix}envelope_min'] = np.min(envelope)
        features[f'{prefix}envelope_variance'] = np.var(envelope)
        return features

    def extract_stability_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        n = len(signal)
        samples_per_period = int(self.config.fs / self.config.f_sig)
        min_periods = 15
        
        if n < samples_per_period * min_periods:
            features[f'{prefix}thd_cv'] = 0.0
            features[f'{prefix}rms_cv'] = 0.0
            return features

        segment_length = samples_per_period * 10 
        n_segments = max(1, (n - segment_length) // (segment_length // 2) + 1)  
        
        thd_values, rms_values = [], []
        
        for i in range(n_segments):
            start = i * (segment_length // 2)
            end = min(start + segment_length, n)
            seg = signal[start:end]
            
            if len(seg) < samples_per_period * 2:
                continue

            dc = np.mean(seg)
            seg_ac = seg - dc

            fft_vals = fft(seg_ac * np.hanning(len(seg)))
            fft_freqs = fftfreq(len(seg), d=1.0/self.config.fs)
            fft_mag = (2.0 * np.abs(fft_vals)) / np.sum(np.hanning(len(seg)))
            
            pos_idx = np.where(fft_freqs > 100.0)[0] # Игнорируем < 100 Гц
            if len(pos_idx) == 0:
                continue

            pos_mag = fft_mag[pos_idx]
            
            fund_idx_local = pos_idx[np.argmax(pos_mag)]
            fund_amp = fft_mag[fund_idx_local]
            fund_freq = fft_freqs[fund_idx_local]
            
            harmonics_sq_sum = 0.0
            for h in range(2, 6):
                target_f = fund_freq * h
                if target_f > self.config.fs / 2: break
                
                h_idx = np.argmin(np.abs(fft_freqs - target_f))
                w_bins = 2
                h_start = max(fund_idx_local + 1, h_idx - w_bins)
                h_end = min(len(fft_freqs)//2, h_idx + w_bins)
                
                if h_start < h_end:
                    h_amp = float(np.max(fft_mag[h_start:h_end]))
                    harmonics_sq_sum += h_amp**2
                    
            seg_thd = np.sqrt(harmonics_sq_sum) / (fund_amp + 1e-10) if fund_amp > 1e-6 else 0.0
            thd_values.append(seg_thd * 100)
            rms_values.append(np.sqrt(np.mean(seg**2)))
        
        if len(thd_values) > 2 and np.mean(thd_values) > 1e-6:
            features[f'{prefix}thd_cv'] = float(np.std(thd_values) / np.mean(thd_values))
        else:
            features[f'{prefix}thd_cv'] = 0.0
            
        if len(rms_values) > 2 and np.mean(rms_values) > 1e-6:
            features[f'{prefix}rms_cv'] = float(np.std(rms_values) / np.mean(rms_values))
        else:
            features[f'{prefix}rms_cv'] = 0.0
            
        return features

    @staticmethod
    def _runs(mask: np.ndarray) -> np.ndarray:
        return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)

    @staticmethod
    def extract_envelope_features(depth: np.ndarray) -> Dict[str, float]:
        """Измерения формы огибающей до порогов и отбраковки событий авторазметкой."""
        observed = np.nan_to_num(depth, nan=0.0)
        depressions = np.maximum(observed, 0.0)
        peak = depressions.max(axis=1)
        side = int(np.argmax(peak))
        p98 = np.quantile(depressions, 0.98, axis=1)
        features = {}
        for duration in (1, 3, 9, 17):
            averaged = uniform_filter1d(depressions, size=duration, axis=1, mode='nearest')
            nearby_mirror = maximum_filter1d(averaged[::-1], size=25, axis=1, mode='nearest')
            global_mirror = averaged[::-1].max(axis=1, keepdims=True)
            features[f'env_local_{duration}'] = float(max(0.0, (averaged - 0.8 * nearby_mirror).max()))
            features[f'env_global_{duration}'] = float(max(0.0, (averaged - 0.65 * global_mirror).max()))

        peaks = [find_peaks(trace, height=0, prominence=6, width=(None, None)) for trace in observed]
        candidates = [(0.0, 0.0, 0.0, 0.0, 0.0)]
        for polarity, (positions, attributes) in enumerate(peaks):
            heights = attributes['peak_heights']
            widths = attributes['widths']
            if not len(positions):
                continue
            opposite = peaks[1 - polarity][1]
            nearby = maximum_filter1d(depressions[1 - polarity], size=25, mode='nearest')[positions]
            distant = np.zeros(len(positions))
            if opposite['widths'].size:
                similarity = np.minimum(
                    widths[:, None] / opposite['widths'],
                    opposite['widths'] / widths[:, None],
                )
                distant = (similarity * opposite['peak_heights']).max(axis=1)
            noise = np.median(np.abs(observed[polarity] - np.median(observed[polarity]))) * 1.4826
            score = (
                (heights - nearby).clip(min=0)
                / (1 + (widths / 18) ** 4)
                * (heights / (heights + 4 * noise + 1))
                / (1 + distant / (heights + 1))
            )
            best = int(np.argmax(score))
            height = heights[best]
            candidates.append((score[best], height, widths[best], nearby[best], distant[best]))

        score, height, width, nearby, distant = max(candidates)
        features.update({
            'env_peak': float(peak[side]),
            'env_opposite': float(peak[1 - side]),
            'env_p98': float(p98[side]),
            'env_opposite_p98': float(p98[1 - side]),
            'env_repeat_fraction': float(np.mean(observed[side] >= 0.5 * peak[side])) if peak[side] else 0.0,
            'env_peak_count': int((peaks[side][1]['peak_heights'] >= 0.5 * peak[side]).sum()),
            'env_candidate_score': float(score),
            'env_candidate_height': float(height),
            'env_candidate_width': float(width),
            'env_candidate_nearby_mirror': float(nearby),
            'env_candidate_distant_mirror': float(distant),
        })
        return features

    @staticmethod
    def extract_event_features(depth: np.ndarray) -> Dict[str, float]:
        """Continuous candidate descriptors before rule-based event acceptance.

        Measure the individual peak, its neighborhood, repeated peaks, and
        opposite-polarity events. No auto-label decision or dip score is used.
        """
        observed = np.nan_to_num(depth, nan=0.0)
        positive = np.maximum(observed, 0.0)
        eps = 1e-8
        candidates = []
        peaks = [find_peaks(t, height=0, prominence=5, width=(None, None)) for t in observed]
        for side, (positions, props) in enumerate(peaks):
            other_pos, other_props = peaks[1 - side]
            for i, p in enumerate(positions):
                h = float(props['peak_heights'][i])
                if h <= 0:
                    continue
                width = float(props['widths'][i])
                prom = float(props['prominences'][i])
                # A local excursion to 40% of peak height; no label threshold.
                t = positive[side]
                mask = t >= 0.4 * h
                left = right = int(p)
                while left > 0 and mask[left - 1]:
                    left -= 1
                while right + 1 < len(t) and mask[right + 1]:
                    right += 1
                duration = right - left + 1
                area = float(t[left:right+1].sum())
                l, r = max(0, left - 12), min(len(t), right + 13)
                local_mirror = float(positive[1-side, l:r].max()) / (h + eps)
                signed_mirror = float(np.median(observed[1-side, left:right+1])) / (h + eps)
                distant_mirror = 0.0
                if len(other_pos):
                    widths = other_props['widths']
                    similarity = np.minimum(width / np.maximum(widths, eps), widths / max(width, eps))
                    distant_mirror = float(np.max(other_props['peak_heights'] * similarity)) / (h + eps)
                # Repeat similarity at the other peaks on this polarity.
                offsets = positions - p
                heights = props['peak_heights']
                widths = props['widths']
                similarity = np.minimum(heights / h, h / np.maximum(heights, eps))
                similarity *= np.minimum(widths / max(width, eps), width / np.maximum(widths, eps))
                similarity[i] = 0.
                repeat_max = float(similarity.max()) if len(similarity) else 0.
                repeat_count = float((similarity >= .35).sum())
                regularity = 0.
                other = np.flatnonzero((np.abs(offsets) >= 2) & (similarity >= .2))
                for j in other:
                    equal_lag = (np.abs(offsets - 2 * offsets[j]) <= 1) | (np.abs(offsets + offsets[j]) <= 1)
                    equal_lag[i] = False
                    equal_lag[j] = False
                    if equal_lag.any():
                        regularity = max(regularity, float(min(similarity[j], similarity[equal_lag].max())))
                # Distinguish a sustained one-sided excursion from common-mode
                # changes and periodic fluctuations, without accepting/rejecting it.
                opposite = observed[1-side]
                opposite_inside = opposite[left:right+1]
                opposite_context = np.r_[opposite[l:left], opposite[right+1:r]]
                context_median = float(np.median(opposite_context)) if len(opposite_context) else 0.
                opposite_excess = float(np.max(opposite_inside) - context_median) / (h + eps)
                mirror_inside = float(np.max(opposite_inside)) / (h + eps)
                surrounding = np.r_[t[l:left], t[right+1:r]]
                surroundings_ratio = float(np.percentile(surrounding, 90)) / (h + eps) if len(surrounding) else 0.
                half_area = float(np.sum(np.maximum(t[left:right+1] - .5*h, 0))) / (h*duration + eps)
                # Independent robust background scatter.
                noise = max(1., 1.4826 * np.median(np.abs(t - np.median(t))))
                snr = h / noise
                edge = float(min(left, len(t)-1-right))
                # Soft scores do not reject events or reuse the physical label threshold.
                score = h / (1+local_mirror) / (1+distant_mirror) / (1+2*regularity)
                score *= 1 / (1 + (duration / 22)**4)
                score *= min(1., snr / 8)
                score *= min(1., (edge+1)/3)
                score *= 1 / (1+max(0., -signed_mirror))
                candidates.append((score, h, {
                    'height':h, 'prominence':prom, 'width':width, 'duration':duration,
                    'area':area, 'local_mirror':local_mirror, 'signed_mirror':signed_mirror,
                    'distant_mirror':distant_mirror, 'repeat_max':repeat_max,
                    'repeat_count':repeat_count, 'regularity':regularity,
                    'snr':snr, 'edge':edge, 'score':score,
                    'opposite_excess': opposite_excess, 'mirror_inside': mirror_inside,
                    'surroundings_ratio': surroundings_ratio, 'half_area': half_area,
                    'shape_ratio':area/(h*max(duration,1)), 'position':p/max(1,len(t)-1),
                }))
        names = ('height','prominence','width','duration','area','local_mirror',
                 'signed_mirror','distant_mirror','repeat_max','repeat_count','regularity',
                 'snr','edge','score','shape_ratio','position',
                 'opposite_excess','mirror_inside','surroundings_ratio','half_area')
        result = {'env_event_count': float(len(candidates))}
        # Select by peak height and by soft morphology, not by accepted label events.
        ranked = sorted(candidates, key=lambda c: (c[0], c[1]), reverse=True)
        by_height = sorted(candidates, key=lambda c: c[1], reverse=True)
        for rank, candidate in [('best',ranked[0] if ranked else None),
                                ('second',ranked[1] if len(ranked)>1 else None),
                                ('largest',by_height[0] if by_height else None)]:
            for name in names:
                result[f'env_event_{rank}_{name}'] = candidate[2][name] if candidate else 0.
        return result

    def extract_period_features(self, signal: np.ndarray) -> Dict[str, float]:
        """Измеряет полуразмах, локальные просадки и форму огибающей."""
        features, _ = self._extract_period_features_with_trace(signal)
        return features

    def _extract_period_features_with_trace(self, signal: np.ndarray):
        """Возвращает признаки и временной ряд глубины для межканального анализа."""
        empty = {
            'amplitude_adc': np.nan, 'lower_envelope_adc': np.nan, 'upper_envelope_adc': np.nan,
            'dip_depth_adc': np.nan, 'dip_periods': np.nan,
        }
        if len(signal) < max(22, self.config.fs / self.config.f_sig * 10):
            return empty, None

        # Фильтр применяется только для границ циклов. Экстремумы берём из исходного АЦП
        carrier = sosfiltfilt(self._cycle_filter, signal)
        crossings = np.flatnonzero((carrier[:-1] < 0) & (carrier[1:] >= 0)) + 1
        widths = np.diff(crossings)
        low, high = self._cycle_band
        valid = (widths >= 0.8 * self.config.fs / high) & (widths <= 1.15 * self.config.fs / low)
        if len(widths) < 10 or valid.mean() < 0.85:
            return empty, None

        upper = np.maximum.reduceat(signal, crossings)[:-1].astype(float)
        lower = np.minimum.reduceat(signal, crossings)[:-1].astype(float)
        envelope = np.array([upper, -lower])
        envelope[:, ~valid] = np.nan
        amplitude = float(np.nanmedian((upper[valid] - lower[valid]) / 2))

        max_periods = self.label_thresholds['contamination_max_periods']
        gap = self.label_thresholds['contamination_symmetry_gap_periods']
        # Окно содержит достаточно здоровых циклов по обе стороны от короткой просадки
        baseline = pd.DataFrame(envelope.T).rolling(
            window=4 * max_periods + 1, center=True, min_periods=10
        ).median().to_numpy().T
        depth = baseline - envelope
        mad = np.nanmedian(np.abs(depth - np.nanmedian(depth, axis=1, keepdims=True)), axis=1)
        # Измеряем и просадки ниже порога разметки, если они различимы на фоне шума.
        detection_floor = max(16.0, 0.028 * amplitude)
        cutoff = np.maximum(detection_floor, 4 * 1.4826 * mad)
        mirror_ratio = self.label_thresholds['contamination_symmetry_ratio']
        distant_ratio = self.label_thresholds['contamination_distant_mirror_ratio']

        best_depth = 0.0
        best_duration = 0
        for side, side_depth in enumerate(depth):
            for first, last in self._runs(side_depth >= cutoff[side]):
                peak = first + np.argmax(side_depth[first:last])
                peak_depth = float(side_depth[peak])

                # Измеряем всю просадку до возврата огибающей, включая её более мелкие края
                above = side_depth >= max(detection_floor / 2, 0.40 * peak_depth)
                above[1:-1] |= above[:-2] & above[2:] & valid[1:-1]
                runs = self._runs(above)
                event = np.searchsorted(runs[:, 1], peak, side='right')
                start, end = runs[event]
                duration = end - start
                if duration > max_periods or start == 0 or end == len(valid):
                    continue
                if not (valid[start - 1] and valid[end]):
                    continue

                # Слабые повторения тоже учитываем, даже если они не пересекли порог запуска
                offsets = runs[:, 0] - start
                candidate_lags = offsets[np.abs(offsets) >= 2]
                if any(
                    (np.abs(offsets - 2 * lag) <= 1).any() or (np.abs(offsets + lag) <= 1).any()
                    for lag in candidate_lags
                ):
                    continue

                other_side = envelope[1 - side]
                left, right = max(0, start - gap), min(len(valid), end + gap)
                mirror_limit = mirror_ratio * peak_depth
                if (depth[1 - side, left:right] >= mirror_limit).any():
                    continue
                before = other_side[left:start]
                after = other_side[end:right]
                if np.isfinite(before).sum() >= 3 and np.isfinite(after).sum() >= 3:
                    reference = min(np.nanmedian(before), np.nanmedian(after))
                    if (reference - other_side[start:end] >= mirror_limit).any():
                        continue
                # Сдвиг нуля перемещает оба экстремума в одну сторону
                opposite = depth[1 - side]
                if np.median(opposite[start:end]) < -0.65 * np.median(side_depth[start:end]):
                    continue

                # Сопоставимая просадка на другой стороне может быть в другой части записи.
                mirror_runs = self._runs(opposite >= max(detection_floor / 2, 0.35 * peak_depth))
                if any(
                    0.5 * duration <= other_end - other_start <= 2.0 * duration + 1
                    and opposite[other_start:other_end].max() >= distant_ratio * peak_depth
                    for other_start, other_end in mirror_runs
                ):
                    continue
                if peak_depth > best_depth:
                    best_depth = peak_depth
                    best_duration = duration

        features = {
            'amplitude_adc': amplitude,
            'lower_envelope_adc': float(np.median(lower[valid])),
            'upper_envelope_adc': float(np.median(upper[valid])),
            'dip_depth_adc': best_depth, 'dip_periods': best_duration,
            **self.extract_envelope_features(depth),
        }

        # The shape measurements do not use the rule-filtered dip_depth_adc,
        # dip_periods, or class label.
        positive = np.maximum(np.nan_to_num(depth, nan=0.0), 0.0)
        peak = positive.max(axis=1)
        side = int(np.argmax(peak))
        d = positive[side]
        p = int(np.argmax(d))
        height = features['env_candidate_height']
        width = features['env_candidate_width']
        scale = max(1.0, 1.4826 * mad[side])
        mask = d >= max(1.0, 0.4 * d[p])
        left = right = p
        if d[p] > 0:
            while left > 0 and mask[left - 1]:
                left -= 1
            while right + 1 < len(d) and mask[right + 1]:
                right += 1
        down, up = p - left, right - p
        features.update({
            'env_new_asymmetry': (peak[side] - peak[1 - side]) / (peak.sum() + 1e-8),
            'env_new_mirror_ratio': features['env_candidate_nearby_mirror'] / (height + 1),
            'env_new_distant_ratio': features['env_candidate_distant_mirror'] / (height + 1),
            'env_new_candidate_area': height * width,
            'env_new_peak_to_p98': peak[side] / (features['env_p98'] + 1),
            'env_new_local_snr': d[p] / scale,
            'env_new_area': float(d[left:right + 1].sum()) if d[p] else 0.0,
            'env_new_fall_rate': d[p] / max(1, down),
            'env_new_recovery_rate': d[p] / max(1, up),
            'env_new_time_ratio': (down + 1) / (up + 1),
            'env_new_width': right - left + 1 if d[p] else 0,
            'env_new_valid_fraction': valid.mean(),
            **{f'env_new_p{q}': np.percentile(d, q) for q in (90, 95, 99)},
        })
        features.update(self.extract_event_features(depth))
        trace = (crossings[:-1][valid], positive[:, valid].max(axis=0), int(crossings[p]))
        return features, trace

    def _cross_channel_features(self, traces) -> Dict[str, float]:
        """Compare envelopes on a common sample grid (shared acquisition origin)."""
        traces = [t for t in traces if t is not None and len(t[0]) >= 3]
        corrs, shifts = [], []
        for a, b in combinations(traces, 2):
            lo, hi = max(a[0][0], b[0][0]), min(a[0][-1], b[0][-1])
            if hi <= lo:
                continue
            grid = np.linspace(lo, hi, min(256, len(a[0]), len(b[0])))
            x, y = np.interp(grid, a[0], a[1]), np.interp(grid, b[0], b[1])
            if x.std() > 1e-8 and y.std() > 1e-8:
                corrs.append(np.corrcoef(x, y)[0, 1])
            shifts.append(abs(a[2] - b[2]) / self.config.fs)
        return {
            'cross_new_corr_max': max(corrs, default=np.nan),
            'cross_new_corr_mean': np.mean(corrs) if corrs else np.nan,
            'cross_new_lag_min_sec': min(shifts, default=np.nan),
            'cross_new_lag_median_sec': np.median(shifts) if shifts else np.nan,
        }

    def extract_elliptical_features(self, sin_signal: np.ndarray, cos_signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        sin_signal = np.nan_to_num(np.real(np.asarray(sin_signal, dtype=np.float64)), nan=0.0, posinf=0.0, neginf=0.0)
        cos_signal = np.nan_to_num(np.real(np.asarray(cos_signal, dtype=np.float64)), nan=0.0, posinf=0.0, neginf=0.0)

        dc_sin, dc_cos = float(np.mean(sin_signal)), float(np.mean(cos_signal))
        sin_centered, cos_centered = sin_signal - dc_sin, cos_signal - dc_cos
        
        if np.var(sin_centered) < 1e-8 or np.var(cos_centered) < 1e-8:
            for key in ['center_x', 'center_y', 'semi_major', 'semi_minor', 'rotation_angle_rad', 'rotation_angle_deg', 'ellipticity', 'phase_shift_rad', 'phase_shift_deg', 'area', 'perimeter', 'fitting_quality', 'amplitude_modulation']:
                features[f'{prefix}{key}'] = 0.0
            features[f'{prefix}center_x'], features[f'{prefix}center_y'] = dc_sin, dc_cos
            return features
        
        try:
            features[f'{prefix}center_x'], features[f'{prefix}center_y'] = dc_sin, dc_cos
            amp_sin, amp_cos = np.std(sin_centered), np.std(cos_centered)
            
            sin_norm = sin_centered / amp_sin if amp_sin > 1e-10 else sin_centered
            cos_norm = cos_centered / amp_cos if amp_cos > 1e-10 else cos_centered
            
            cov_matrix = np.cov(sin_norm, cos_norm)
            cov_matrix = np.real((cov_matrix + cov_matrix.T) / 2.0)
            
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            
            semi_major = float(np.sqrt(2.0 * np.max(eigenvalues)))
            semi_minor = float(np.sqrt(2.0 * np.min(eigenvalues)))
            
            major_axis_idx = int(np.argmax(eigenvalues))
            angle_rad = float(np.arctan2(eigenvectors[1, major_axis_idx], eigenvectors[0, major_axis_idx]))
            features[f'{prefix}rotation_angle_rad'] = angle_rad
            features[f'{prefix}rotation_angle_deg'] = float(np.degrees(angle_rad))
            
            features[f'{prefix}ellipticity'] = 1.0 - float(np.sqrt(max(0.0, 1.0 - (semi_minor / (semi_major + 1e-10))**2))) if semi_major > 1e-10 else 0.0
            
            # Фаза через кросс-спектр
            fft_sin = fft(sin_centered * np.hanning(len(sin_centered)))
            fft_cos = fft(cos_centered * np.hanning(len(cos_centered)))
            cross_spectrum = np.conj(fft_sin) * fft_cos
            
            freqs = fftfreq(len(sin_centered), d=1.0/self.config.fs)
            pos_freqs_idx = np.where(freqs > 100.0)[0] # Автопоиск > 100 Гц
            if len(pos_freqs_idx) > 0:
                mag_sin = np.abs(fft_sin[pos_freqs_idx])
                fundamental_idx_local = pos_freqs_idx[np.argmax(mag_sin)]
                phase_at_fundamental = np.angle(cross_spectrum[fundamental_idx_local])
                phase_shift_deg = float(np.degrees(phase_at_fundamental))
                phase_shift_deg = (phase_shift_deg + 180) % 360 - 180
            else:
                phase_shift_deg = 90.0
                
            features[f'{prefix}phase_shift_rad'] = float(np.radians(phase_shift_deg))
            features[f'{prefix}phase_shift_deg'] = phase_shift_deg
            features[f'{prefix}area'] = float(np.pi * semi_major * semi_minor)
            
            h = ((semi_major - semi_minor) / (semi_major + semi_minor + 1e-10))**2
            features[f'{prefix}perimeter'] = float(np.pi * (semi_major + semi_minor) * (1 + 3*h / (10 + np.sqrt(max(0.0, 4 - 3*h)))))
            
            if semi_major > 1e-10 and semi_minor > 1e-10:
                radius = np.sqrt((sin_centered/semi_major)**2 + (cos_centered/semi_minor)**2)
                std_radius = float(np.std(radius - 1.0))
                # Защита от Inf/NaN при делении или вырожденном эллипсе
                if np.isnan(std_radius) or np.isinf(std_radius):
                    std_radius = 0.0
                features[f'{prefix}fitting_quality'] = 1.0 / (1.0 + std_radius)
            else:
                features[f'{prefix}fitting_quality'] = 0.0
                
            features[f'{prefix}amplitude_modulation'] = float(np.std(np.sqrt(sin_centered**2 + cos_centered**2)))
        except Exception as e:
            logger.error(f"Ошибка в эллиптических признаках: {e}")
            for key in ['center_x', 'center_y', 'semi_major', 'semi_minor', 'rotation_angle_rad', 'rotation_angle_deg', 'ellipticity', 'phase_shift_rad', 'phase_shift_deg', 'area', 'perimeter', 'fitting_quality', 'amplitude_modulation']:
                features[f'{prefix}{key}'] = 0.0
        return features

    def extract_all_features(self, sin_signal: np.ndarray, cos_signal: np.ndarray, direction: int = 1) -> Dict[str, float]:
        features = {}
        if direction == -1:
            cos_signal = -cos_signal
        
        features.update(self.extract_spectral_features(sin_signal, 'sin_'))
        features.update(self.extract_spectral_features(cos_signal, 'cos_'))
        features.update(self.extract_statistical_features(sin_signal, 'sin_'))
        features.update(self.extract_statistical_features(cos_signal, 'cos_'))
        features.update(self.extract_stability_features(sin_signal, 'sin_'))
        features.update(self.extract_stability_features(cos_signal, 'cos_'))
        features.update(self.extract_elliptical_features(sin_signal, cos_signal, 'ellipse_'))
        
        features['cross_correlation'] = float(np.corrcoef(sin_signal, cos_signal)[0, 1])
        features['amplitude_ratio'] = float(np.std(sin_signal) / (np.std(cos_signal) + 1e-10))
        features['phase_orthogonality_error'] = abs(abs(features['ellipse_phase_shift_deg']) - 90.0)
        return features
    
    def process_archive(self, zip_path: Path) -> List[Dict]:
        logger.info(f"Обработка архива: {zip_path.name}")
        results = []

        for ep_data in self.parser.iter_episodes(zip_path):
            channels = ep_data['channels']
            if 'sum' not in channels:
                continue
            
            try:
                sum_channel = channels['sum']
                signals = dict(zip(self.SUM_CHANNELS, (sum_channel.w1, sum_channel.w2)))
                for channel in channels.get('components', []):
                    if channel.name in self.COMPONENT_PAIRS:
                        signals.update(zip(self.COMPONENT_PAIRS[channel.name], (channel.w1, channel.w2)))
                metadata = {
                    'archive': ep_data['archive'], 'episode': ep_data['episode'], 'part': ep_data['part'],
                    'feature_schema_version': REAL_FEATURE_SCHEMA_VERSION,
                }
                full_scale = self.config.adc_max * self.label_thresholds['adc_outlier_span_fraction']
                spans = {channel: int(np.ptp(raw)) for channel, raw in signals.items()}
                outliers = [str(channel) for channel, span in spans.items() if span >= full_scale]
                if outliers:
                    metadata['adc_outlier_channels'] = ','.join(outliers)
                    metadata['adc_outlier_span_adc'] = max(spans.values())
                    results.append(metadata)
                    continue

                sin_signal, cos_signal = sum_channel.normalized_w1, sum_channel.normalized_w2
                if len(sin_signal) < 10 or len(cos_signal) < 10:
                    continue
                direction = self.direction_detector.detect_direction(sin_signal, cos_signal)
                features = self.extract_all_features(sin_signal, cos_signal, direction)
                features.update(metadata)

                component_dips = []
                traces = []
                for channel, raw_signal in signals.items():
                    period_features, trace = self._extract_period_features_with_trace(raw_signal)
                    traces.append(trace)
                    features.update({f'ch{channel}_{name}': value for name, value in period_features.items()})
                    amplitude = period_features['amplitude_adc']
                    if channel not in self.SUM_CHANNELS and np.isfinite(amplitude) and amplitude > 0:
                        component_dips.append((
                            period_features['dip_depth_adc'] / amplitude, period_features['dip_periods']
                        ))
                depth, duration = max(component_dips, default=(0.0, 0))
                features['comp_max_deviation_depth'] = depth
                features['comp_max_deviation_duration_periods'] = duration
                features.update({'rotation_direction': direction, 'sin_channel': f"{sum_channel.name}_w1",
                                 'cos_channel': f"{sum_channel.name}_w2", 'signal_length': len(sin_signal)})
                for channel in self.DIAGNOSTIC_CHANNELS:
                    reference = self.label_thresholds['reference_amplitude_adc'][channel]
                    for key in ('peak', 'candidate_score', 'candidate_height', 'new_area'):
                        name = f'ch{channel}_env_{key}'
                        if name in features:
                            features[f'ch{channel}_env_norm_{key}'] = features[name] / reference
                features.update(self._cross_channel_features(traces))
                # The candidate measurements are independent of accepted dip scores and
                # of the configured physical label thresholds.
                features.update(summarize_candidates({
                    channel: cycle_morphology(signal, self) for channel, signal in signals.items()
                }))
                results.append(features)
            except Exception as e:
                logger.error(f"Ошибка в эпизоде {ep_data['episode']}, части {ep_data['part']}: {e}")
                continue
        return results
    
    def process_directory(self, raw_dir: str, output_path: str = None) -> pd.DataFrame:
        archives = self.parser.discover_archives(raw_dir)
        
        all_features = []
        for archive in archives:
            try:
                features = self.process_archive(archive)
                all_features.extend(features)
            except Exception as e:
                logger.error(f"Ошибка обработки {archive.name}: {e}")
                continue
        
        df = pd.DataFrame(all_features)
        
        if output_path and len(df) > 0:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            df.to_csv(output_path, sep=';', index=False)
            logger.info(f"Сохранено {len(df)} записей в {output_path}")
        
        return df

    def _defect_scores(self, df_features: pd.DataFrame) -> pd.DataFrame:
        thresholds = self.label_thresholds
        channels = self.DIAGNOSTIC_CHANNELS
        amplitude_columns = [f'ch{channel}_amplitude_adc' for channel in channels]
        depth_columns = [f'ch{channel}_dip_depth_adc' for channel in channels]
        period_columns = [f'ch{channel}_dip_periods' for channel in channels]
        snr = ['sin_SNR_dB', 'cos_SNR_dB']
        phase = 'ellipse_phase_shift_deg'
        primary = [
            f'ch{channel}_{name}'
            for channel in self.SUM_CHANNELS
            for name in ('amplitude_adc', 'dip_depth_adc', 'dip_periods')
        ]
        if not set(primary).issubset(df_features):
            logger.warning("В таблице нет признаков по периодам. Пересчитайте признаки из raw.")

        measures = (
            df_features.reindex(columns=snr + [phase] + amplitude_columns + depth_columns + period_columns)
            .apply(pd.to_numeric, errors='coerce').astype('float64')
        )
        amplitudes = measures[amplitude_columns].set_axis(channels, axis=1)
        valid = (
            np.isfinite(measures[snr + [phase] + primary]).all(axis=1)
            & measures[phase].abs().le(180.0)
            & amplitudes[list(self.SUM_CHANNELS)].gt(0).all(axis=1)
        )
        if 'adc_outlier_channels' in df_features:
            valid &= df_features['adc_outlier_channels'].fillna('').eq('')
        depths = measures[depth_columns].set_axis(channels, axis=1)
        periods = measures[period_columns].set_axis(channels, axis=1)
        dip_depth = depths.where(
            np.isfinite(depths) & periods.ge(1) & periods.le(thresholds['contamination_max_periods'])
        ).max(axis=1).fillna(0.0)
        amplitude_drop = pd.Series(thresholds['reference_amplitude_adc']) - amplitudes.where(
            np.isfinite(amplitudes) & amplitudes.gt(0)
        )
        components = [channel for channel in channels if channel not in self.SUM_CHANNELS]
        return pd.DataFrame({
            'contamination_min_depth_adc': dip_depth,
            'amplitude_loss_sum_adc': amplitude_drop[list(self.SUM_CHANNELS)].max(axis=1),
            'amplitude_loss_component_adc': amplitude_drop[components].max(axis=1),
            'noise_snr_db': measures[snr].max(axis=1),
            'phase_deviation_deg': (measures[phase].abs() - 90.0).abs(),
        }).where(valid)

    @staticmethod
    def _defect_flags(scores: pd.DataFrame, thresholds: Dict) -> pd.DataFrame:
        return pd.DataFrame({
            'contamination': (
                scores['contamination_min_depth_adc'].gt(0)
                & scores['contamination_min_depth_adc'].ge(thresholds['contamination_min_depth_adc'])
            ),
            'amplitude_loss': (
                scores['amplitude_loss_sum_adc'].ge(thresholds['amplitude_loss_sum_adc'])
                | scores['amplitude_loss_component_adc'].ge(thresholds['amplitude_loss_component_adc'])
            ),
            'noise': scores['noise_snr_db'].lt(thresholds['noise_snr_db']),
            'phase_imbalance': scores['phase_deviation_deg'].gt(thresholds['phase_deviation_deg']),
        })

    def threshold_diagnostics(self, df_labeled: pd.DataFrame) -> Dict:
        """Показывает, какие признаки пересекли пороги и где они пересеклись вместе."""
        scores = self._defect_scores(df_labeled)
        thresholds = self.label_thresholds
        flags = self._defect_flags(scores, thresholds)
        counts = df_labeled['class_label'].value_counts()
        sensitivity = {}
        steps = {
            'contamination_min_depth_adc': (-10, 10),
            'amplitude_loss_sum_adc': (-25, 25),
            'amplitude_loss_component_adc': (-10, 10),
            'noise_snr_db': (-3, 3),
            'phase_deviation_deg': (-2, 2),
        }
        for name, offsets in steps.items():
            sensitivity[name] = []
            for offset in offsets:
                candidate = max(0, thresholds[name] + offset)
                changed = self._defect_flags(scores, {**thresholds, name: candidate})
                sensitivity[name].append({
                    'threshold': candidate,
                    'defect_counts': {defect: int(count) for defect, count in changed.sum().items()},
                    'combined_rows': int(changed.sum(axis=1).gt(1).sum()),
                })
        amplitude_checks = {}
        valid_rows = scores['phase_deviation_deg'].notna()
        for channel in self.DIAGNOSTIC_CHANNELS:
            columns = [f'ch{channel}_{name}' for name in ('amplitude_adc', 'lower_envelope_adc', 'upper_envelope_adc')]
            measurements = df_labeled.loc[valid_rows].reindex(columns=columns).apply(pd.to_numeric, errors='coerce')
            amplitudes = measurements[columns[0]].where(lambda values: np.isfinite(values) & values.gt(0))
            reference = thresholds['reference_amplitude_adc'][channel]
            loss_threshold = thresholds[
                'amplitude_loss_sum_adc' if channel in self.SUM_CHANNELS else 'amplitude_loss_component_adc'
            ]
            drops = reference - amplitudes
            amplitude_checks[str(channel)] = {
                'reference_half_range_adc': reference,
                'loss_threshold_adc': loss_threshold,
                'median_half_range_adc': float(amplitudes.median()) if amplitudes.notna().any() else None,
                'max_drop_adc': float(drops.max()) if drops.notna().any() else None,
                'rows_above_loss_threshold': int(drops.ge(loss_threshold).sum()),
                **{
                    name: float(values.median())
                    for name, column in zip(('median_lower_adc', 'median_upper_adc'), columns[1:])
                    if not (values := measurements[column].dropna()).empty
                },
            }
        rejected = df_labeled.get('adc_outlier_channels', pd.Series('', index=df_labeled.index))
        outlier_records = df_labeled.reindex(
            columns=['archive', 'episode', 'part', 'adc_outlier_channels', 'adc_outlier_span_adc']
        )
        return {
            'class_counts': {str(cls): int(counts.get(cls, 0)) for cls in range(15)},
            'unlabeled_rows': int(counts.get(-1, 0)),
            'amplitude_by_channel': amplitude_checks,
            'adc_outliers': outlier_records.loc[rejected.fillna('').ne('')].to_dict(orient='records'),
            'defect_counts': {defect: int(count) for defect, count in flags.sum().items()},
            'cooccurrence_counts': (flags.astype(int).T @ flags.astype(int)).to_dict(),
            'observed_scores': {
                name: {'min': float(values.min()), 'median': float(values.median()),
                       'p99': float(values.quantile(0.99)), 'max': float(values.max())}
                for name in scores if not (values := scores[name].dropna()).empty
            },
            'sensitivity_on_extracted_features': sensitivity,
        }

    def pca_features(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Измерения в единицах физических порогов, без использования class_label."""
        thresholds = self.label_thresholds
        scores = self._defect_scores(df_features)
        amplitudes = scores[['amplitude_loss_sum_adc', 'amplitude_loss_component_adc']]
        relative_loss = amplitudes.div(pd.Series({name: thresholds[name] for name in amplitudes}))
        return pd.DataFrame({
            'dip_depth': scores['contamination_min_depth_adc'] / thresholds['contamination_min_depth_adc'],
            'amplitude_loss': relative_loss.max(axis=1).clip(lower=0),
            'noise_ratio': 10 ** ((thresholds['noise_snr_db'] - scores['noise_snr_db']) / 20),
            'phase_deviation': scores['phase_deviation_deg'] / thresholds['phase_deviation_deg'],
        })

    def auto_label_features(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """Присваивает классы по измеренным признакам каждой части эпизода."""
        if df_features.empty:
            df_features['class_label'] = pd.Series(dtype='int64')
            return df_features

        thresholds = self.label_thresholds
        scores = self._defect_scores(df_features)
        defects = self._defect_flags(scores, thresholds)
        valid = scores['phase_deviation_deg'].notna()
        logger.info("Пороги авторазметки: %s", thresholds)

        DEFECT_TO_CLASS = {
            frozenset():                                      0,   
            frozenset({'contamination'}):                     1,
            frozenset({'amplitude_loss'}):                    2,
            frozenset({'noise'}):                             3,
            frozenset({'phase_imbalance'}):                   4,
            frozenset({'contamination', 'amplitude_loss'}):   5,
            frozenset({'contamination', 'noise'}):            6,
            frozenset({'contamination', 'phase_imbalance'}):  7,
            frozenset({'amplitude_loss', 'noise'}):           8,
            frozenset({'amplitude_loss', 'phase_imbalance'}): 9,
            frozenset({'noise', 'phase_imbalance'}):          10,
            frozenset({'contamination', 'amplitude_loss', 'noise'}):                  11,
            frozenset({'contamination', 'amplitude_loss', 'phase_imbalance'}):        12,
            frozenset({'contamination', 'noise', 'phase_imbalance'}):                 13,
            frozenset({'amplitude_loss', 'noise', 'phase_imbalance'}):                14,
        }

        df_features = df_features.copy()
        df_features['class_label'] = defects.apply(
            lambda row: DEFECT_TO_CLASS.get(frozenset(row.index[row]), -1), axis=1
        ).where(valid, -1)
        df_features.attrs['auto_label_thresholds'] = thresholds

        class_dist = df_features['class_label'].value_counts().sort_index()
        logger.info(f"Распределение классов после разметки:")
        for cls, cnt in class_dist.items():
            logger.info(f"  Class {int(cls):2d}: {cnt:5d} ({cnt/len(df_features)*100:5.2f}%)")

        n_unlabeled = (df_features['class_label'] == -1).sum()
        if n_unlabeled > 0:
            logger.warning(f"Не размечено (недостаточно данных или неизвестная комбинация): {n_unlabeled}")

        return df_features

    def review_ideal_candidates(self, df_labeled: pd.DataFrame) -> pd.DataFrame:
        """Rank class-0 windows with a substantial excursion rejected by the physical filters.

        This is a manual-review queue, not a new class label: symmetric or repeated
        excursions can be valid. Never use the queue itself as a model target.
        """
        columns = ['archive', 'episode', 'part', 'channel', 'observed_peak_adc',
                   'accepted_depth_adc', 'soft_score', 'class_label']
        ideal = df_labeled.loc[df_labeled['class_label'].eq(0)]
        records = []
        limit = self.label_thresholds['contamination_min_depth_adc']
        for channel in self.DIAGNOSTIC_CHANNELS:
            prefix = f'ch{channel}_'
            names = [prefix + 'env_event_largest_height', prefix + 'dip_depth_adc',
                     prefix + 'env_event_largest_score']
            if not set(names).issubset(ideal):
                continue
            flagged = ideal.loc[ideal[names[0]].ge(limit), ['archive', 'episode', 'part', *names]].copy()
            flagged.columns = ['archive', 'episode', 'part', 'observed_peak_adc', 'accepted_depth_adc', 'soft_score']
            records.append(flagged.assign(channel=channel, class_label=0))
        if not records:
            return pd.DataFrame(columns=columns)
        return (pd.concat(records, ignore_index=True)[columns]
                .sort_values(['soft_score', 'observed_peak_adc'], ascending=False)
                .reset_index(drop=True))

    def balance_classes(self, df: pd.DataFrame, strategy: str = 'oversample', random_state: int = 42) -> pd.DataFrame:
        """
        Балансировка классов для равномерного распределения.
        """
        rng = np.random.default_rng(random_state)
        class_counts = df['class_label'].value_counts()

        if strategy == 'oversample':
            target_size = class_counts.max()
        elif strategy == 'undersample':
            target_size = class_counts.min()
        elif strategy == 'fixed':
            target_size = int(class_counts.median())
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        balanced_parts = []
        for cls, cnt in class_counts.items():
            cls_df = df[df['class_label'] == cls]
            if cnt >= target_size:
                balanced_parts.append(cls_df.sample(n=target_size, random_state=random_state))
            else:
                extra = cls_df.sample(n=target_size - cnt, replace=True, random_state=random_state)
                balanced_parts.append(pd.concat([cls_df, extra], ignore_index=True))

        df_balanced = pd.concat(balanced_parts, ignore_index=True)
        df_balanced = df_balanced.sample(frac=1, random_state=random_state).reset_index(drop=True)

        logger.info(f"Балансировка ({strategy}): целевой размер = {target_size}, "
                    f"итого = {len(df_balanced)} записей")
        logger.info(f"Новое распределение:\n{df_balanced['class_label'].value_counts().sort_index()}")

        return df_balanced

    def plot_sample_signals_by_class(self, df_labeled: pd.DataFrame, raw_dir: str, output_dir: str, max_samples):
        logger.info(f"Сохранение графиков сигналов (макс. {max_samples} на класс) в {output_dir}...")
        os.makedirs(output_dir, exist_ok=True)
        
        for class_label, group in df_labeled.groupby('class_label'):
            class_dir = os.path.join(output_dir, f"class_{class_label}")
            os.makedirs(class_dir, exist_ok=True)
        
            samples = group.head(max_samples)
            
            for idx, row in samples.iterrows():
                archive_name = row['archive']
                episode = int(row['episode'])
                part = int(row['part'])
                
                zip_path = Path(raw_dir) / archive_name
                if not zip_path.exists():
                    continue
                
                episode_data = self.parser.load_episode(zip_path, episode, part)

                if 'sum' not in episode_data:
                    continue
                
                w1 = episode_data['sum'].w1
                w2 = episode_data['sum'].w2
 
                plt.figure(figsize=(10, 4))
                plt.plot(w1, label='CH1+3 (w1 / sin)', linewidth=0.8, color='blue')
                plt.plot(w2, label='CH1+3 (w2 / cos)', linewidth=0.8, color='red')
                plt.title(f"Class {class_label} | Archive: {archive_name}\nEpisode: {episode}, Part: {part}")
                plt.xlabel("Samples")
                plt.ylabel("ADC Value")
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                save_path = os.path.join(class_dir, f"{zip_path.stem}_ep{episode}_part{part}.png")
                plt.savefig(save_path, dpi=150)
                plt.close()

                if 'components' in episode_data:
                    for comp_channel in episode_data['components']:
                        if comp_channel.name not in self.COMPONENT_PAIRS:
                            continue
                        plt.figure(figsize=(12, 4))
                        plt.plot(comp_channel.w1, label=f'CH{comp_channel.name} (w1)', linewidth=0.8, color='green')
                        plt.plot(comp_channel.w2, label=f'CH{comp_channel.name} (w2)', linewidth=0.8, color='orange')
                        
                        plt.title(f"Class {class_label} | Component CH{comp_channel.name}\nArchive: {archive_name} | Ep: {episode}, Part: {part}")
                        plt.xlabel("Samples")
                        plt.ylabel("ADC Value")
                        plt.legend()
                        plt.grid(True, alpha=0.3)
                        plt.tight_layout()
 
                        safe_name = comp_channel.name.replace('+', '_')
                        save_path_comp = os.path.join(class_dir, f"{zip_path.stem}_ep{episode}_part{part}_COMP_{safe_name}.png")
                        plt.savefig(save_path_comp, dpi=150)
                        plt.close()


def validate_real_feature_cache(df: pd.DataFrame, thresholds_path, extractor: RealFeatureExtractor):
    """Reject stale cycle measurements or class labels, rather than silently training on them."""
    command = 'python -m src.feature_extraction.real_feature_extractor'
    version = df.get('feature_schema_version')
    if version is None or df.empty or not version.eq(REAL_FEATURE_SCHEMA_VERSION).all():
        raise ValueError(f'Устаревшие признаки. Пересчитайте таблицу из raw: {command}')
    try:
        with open(thresholds_path, encoding='utf-8') as f:
            stored = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f'Нет актуальных порогов авторазметки. Выполните: {command}') from exc
    current = json.loads(json.dumps(extractor.label_thresholds))
    if stored != current:
        raise ValueError(f'Пороги авторазметки изменены. Пересчитайте таблицу из raw: {command}')


def select_real_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Исключает метаданные и признаки, напрямую определяющие автоматические метки."""
    excluded = {
        'class_label', 'archive', 'episode', 'part', 'filename', 'signal_length',
        'rotation_direction', 'sin_channel', 'cos_channel',
        'adc_outlier_channels', 'adc_outlier_span_adc', 'feature_schema_version',
        'sin_SNR_dB', 'cos_SNR_dB', 'sin_noise_to_signal_ratio', 'cos_noise_to_signal_ratio',
        'ellipse_phase_shift_rad', 'ellipse_phase_shift_deg', 'phase_orthogonality_error',
    }
    rule_columns = re.compile(
        r'^(?:ch\d+_(?:amplitude_adc|(?:lower|upper)_envelope_adc|dip_.*)|comp_.*deviation.*)$'
    )
    columns = [
        name for name in df.select_dtypes(include='number').columns
        if name not in excluded and not rule_columns.fullmatch(name)
    ]
    return df[columns].replace([np.inf, -np.inf], np.nan)


def pca_diagnostics(
    df: pd.DataFrame, extractor: Optional[RealFeatureExtractor] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Описательная проекция признаков без подгонки по меткам."""
    features = extractor.pca_features(df) if extractor is not None else select_real_model_features(df)
    features = features.loc[:, features.nunique() > 1]
    if min(features.shape) < 2:
        return pd.DataFrame(), {}
    scaled = SimpleImputer(strategy='median').fit_transform(features)
    if extractor is None:
        scaled = StandardScaler().fit_transform(scaled)
    model = PCA(n_components=2, svd_solver='full')
    coordinates = model.fit_transform(scaled)

    columns = [name for name in ('archive', 'episode', 'part', 'class_label') if name in df]
    projection = df[columns].copy()
    projection[['PC1', 'PC2']] = coordinates
    labels = projection['class_label']
    counts = labels.value_counts().sort_index()
    eligible = labels.isin(counts[counts >= 2].index)
    silhouette = {str(cls): None for cls in counts.index}
    if labels[eligible].nunique() >= 2:
        values = silhouette_samples(coordinates[eligible], labels[eligible])
        for cls, mean in pd.Series(values, index=labels[eligible].to_numpy()).groupby(level=0).mean().items():
            silhouette[str(cls)] = float(mean)
    return projection, {
        'feature_scaling': 'physical_thresholds' if extractor is not None else 'standard',
        'features': features.columns.tolist(),
        'explained_variance_ratio': model.explained_variance_ratio_.tolist(),
        'class_counts': {str(cls): int(count) for cls, count in counts.items()},
        'pc1_ranges_by_class': {
            str(cls): [float(group['PC1'].min()), float(group['PC1'].max())]
            for cls, group in projection.groupby('class_label')
        },
        'silhouette_by_class': silhouette,
    }


def plot_pca_projection(projection: pd.DataFrame, report: Dict, class_names: Dict = None):
    class_names = class_names or {}
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap('tab10')
    for cls, group in projection.groupby('class_label'):
        ax.scatter(group['PC1'], group['PC2'], color=cmap(int(cls) % cmap.N), alpha=0.7,
                   label=class_names.get(cls, str(cls)))
    ax.legend()
    ax.grid(True, alpha=0.3)
    return fig


def load_config(config_path: str = None) -> Dict:
    """Загрузить конфигурацию из config.yaml"""
    if config_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        candidates = [
            os.path.join(base_dir, 'configs', 'config.yaml'),
            os.path.join(base_dir, 'config.yaml'),
            'config.yaml',
            '../config.yaml',
        ]
        
        for path in candidates:
            if os.path.exists(path):
                config_path = path
                break
    
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    return {}


if __name__ == "__main__":
    config = load_config()
    
    signal_config = SignalConfig(
        fs=config.get('signal', {}).get('fs', 200000),
        f_sig=config.get('signal', {}).get('f_sig', 2000),
        adc_bits=12,
        adc_max=4095,
        dtype=np.dtype('uint8'),
        normalize=True
    )
    
    real_config = config.get('data', {}).get('real', {})
    extractor = RealFeatureExtractor(signal_config, config.get('features'), real_config.get('auto_label'))

    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = real_config.get('raw_dir', 'data/real/raw')
    if not os.path.isabs(raw_dir):
        raw_dir = os.path.join(base_dir, raw_dir)
    
    processed_dir = real_config.get('processed_dir', 'data/real/processed')
    if not os.path.isabs(processed_dir):
        processed_dir = os.path.join(base_dir, processed_dir)
    
    output_csv = os.path.join(processed_dir, 'real_features.csv')
    df_features = extractor.process_directory(raw_dir, output_csv)
    
    if df_features.empty:
        raise SystemExit("Нет пригодных записей. Проверьте содержимое архива и загрузку Git LFS.")

    df_labeled = extractor.auto_label_features(df_features)
    # Балансировка выполняется на обучающей части после разделения выборки
    df_train = df_labeled[df_labeled['class_label'] >= 0]
    if df_train.empty:
        raise SystemExit("Ни одной записи не удалось разметить.")

    features_filename = real_config.get('features_file', 'real_features_auto_labeled.csv')
    final_output_csv = os.path.join(processed_dir, features_filename)
    df_train.to_csv(final_output_csv, sep=';', index=False)
    logger.info("Размеченные данные сохранены в %s (%d записей)", final_output_csv, len(df_train))

    with open(os.path.join(processed_dir, 'auto_label_thresholds.json'), 'w', encoding='utf-8') as f:
        json.dump(df_labeled.attrs['auto_label_thresholds'], f, indent=2)

    review = extractor.review_ideal_candidates(df_labeled)
    review.to_csv(os.path.join(processed_dir, 'ideal_review_candidates.csv'), sep=';', index=False)
    logger.info("Кандидаты для ручной проверки класса Ideal: %d событий по каналам", len(review))

    threshold_report = extractor.threshold_diagnostics(df_labeled)
    with open(os.path.join(processed_dir, 'threshold_diagnostics.json'), 'w', encoding='utf-8') as f:
        json.dump(threshold_report, f, indent=2)

    projection, pca_report = pca_diagnostics(df_train)
    class_names = {cls: info['name'] for cls, info in config.get('defect_classes', {}).items()}
    if not projection.empty:
        projection.to_csv(os.path.join(processed_dir, 'pca_projection.csv'), sep=';', index=False)
        with open(os.path.join(processed_dir, 'pca_report.json'), 'w', encoding='utf-8') as f:
            json.dump(pca_report, f, indent=2)
        if config.get('output', {}).get('save_plots', True):
            figure = plot_pca_projection(projection, pca_report, class_names)
            figure.savefig(os.path.join(processed_dir, 'pca_projection.png'), dpi=160)
            plt.close(figure)

    metadata = {
        'total_episodes': len(df_features),
        'total_features': df_features.shape[1],
        'feature_schema_version': REAL_FEATURE_SCHEMA_VERSION,
        'labeled_rows': len(df_train),
        'archives_processed': df_features['archive'].nunique() if 'archive' in df_features.columns else 0,
        'mean_thd_sin': float(df_features['sin_THD_percent'].mean()) if 'sin_THD_percent' in df_features.columns else 0,
        'mean_ellipticity': float(df_features['ellipse_ellipticity'].mean()) if 'ellipse_ellipticity' in df_features.columns else 0,
        'config': {
            'fs': signal_config.fs,
            'f_sig': signal_config.f_sig,
            'raw_dir': raw_dir,
            'processed_dir': processed_dir
        }
    }

    with open(os.path.join(processed_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"\nМетаданные сохранены в {os.path.join(processed_dir, 'metadata.json')}")

    if config.get('output', {}).get('save_plots', True):
        # A changed class must never leave an old PNG in the current run.
        # Preserve earlier output directories rather than deleting user files.
        plots_root = Path(base_dir) / 'outputs' / 'real_signals'
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        plots_output_dir = plots_root / f'schema_{REAL_FEATURE_SCHEMA_VERSION}_{timestamp}'
        extractor.plot_sample_signals_by_class(df_train, raw_dir, str(plots_output_dir), max_samples=50)
        (plots_root / 'latest_run.json').write_text(json.dumps({
            'directory': plots_output_dir.name,
            'feature_schema_version': REAL_FEATURE_SCHEMA_VERSION,
            'auto_label_thresholds': extractor.label_thresholds,
        }, indent=2), encoding='utf-8')
        logger.info("Графики актуальной разметки: %s", plots_output_dir)
# src/feature_extraction/real_feature_extractor.py
import os
import zipfile
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.signal import hilbert
from scipy.fft import fft, fftfreq
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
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
    
    def __init__(self, config: SignalConfig = None):
        self.config = config or SignalConfig()
        
    def discover_archives(self, raw_dir: str) -> List[Path]:
        raw_path = Path(raw_dir)
        archives = sorted(raw_path.glob('truedata_*.zip'))
        # archives = sorted(raw_path.glob('truedata_220926.zip'))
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
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(filename) as f:
                ba = f.read()

        if len(ba) < 11:
            logger.warning(f"Файл {filename} слишком короткий: {len(ba)} байт")
            return np.array([]), np.array([])
        
        try:
            containsTs = ba[6] == 0 and ba[7] == 0
            offset = 8 if containsTs else 0

            samples_per_period = int(self.config.fs / self.config.f_sig) 
            target_samples = 2048 * samples_per_period      

            max_available = (len(ba) - offset) // 3
            n_samples = min(target_samples, max_available)   

            if n_samples < samples_per_period * 10:
                 logger.warning(f"Файл {filename} содержит менее 10 периодов ({n_samples} сэмплов)")
                 return np.array([]), np.array([])         

            w1 = np.array([ba[x] + ((ba[x + 1] & 0x0F) * 256) 
                        for x in range(offset, len(ba) - 2, 3)], dtype=np.float64)

            w2 = np.array([((ba[x + 1] >> 4) + (ba[x + 2] * 16)) 
                        for x in range(offset, len(ba) - 2, 3)], dtype=np.float64)

            basename = os.path.basename(filename)
            is_component_file = not ('CH1+3' in basename or 'CH14+15' in basename)

            if 'EP0' in basename and 'PART0' in basename:
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.plot(w1, linewidth=0.8)
                ax.plot(w2, 'r', linewidth=0.8)

                title_suffix = "Component Channel" if is_component_file else "Sum/Quadrature Channel"
                ax.set_title(f"{title_suffix}: {basename}")

                ax.set_xlabel("Samples")
                ax.set_ylabel("ADC Value")
                ax.grid(True, alpha=0.3)
                fig.tight_layout()

                save_name = basename.replace(".bin", ".png")
                if is_component_file:
                    save_name = f"COMP_{save_name}"
                    
                save_path = f'outputs/debug_{save_name}'
                # fig.savefig(save_path, dpi=150)
                plt.close(fig)
                logger.info(f"График сохранен в {save_path}")
            
            return w1, w2
            
        except Exception as e:
            logger.error(f"Ошибка распаковки {filename}: {e}")
            return np.array([]), np.array([])


    def normalize_adc(self, data: np.ndarray) -> np.ndarray:
        if not self.config.normalize or len(data) == 0:
            return data

        data_centered = data - np.mean(data)

        return data_centered / 2047.5
    
    def load_episode(self, zip_path: Path, episode: int, part: int = 0) -> Dict[str, ChannelData]:
        channels = {}
        
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for filename in zf.namelist():
                parsed = self.parse_filename(filename)
                if parsed is None:
                    continue
                
                if parsed['episode'] != episode or parsed['part'] != part:
                    continue

                w1, w2 = self.read_binary_file(zip_path, filename)

                norm_w1 = self.normalize_adc(w1)
                norm_w2 = self.normalize_adc(w2)

                norm_w1 = np.real(norm_w1)
                norm_w2 = np.real(norm_w2)

                norm_w1 = np.nan_to_num(norm_w1, nan=0.0, posinf=1.0, neginf=-1.0)
                norm_w2 = np.nan_to_num(norm_w2, nan=0.0, posinf=1.0, neginf=-1.0)
                
                channel = ChannelData(
                    name=parsed['channels_str'],
                    w1=w1,
                    w2=w2,
                    normalized_w1=norm_w1,
                    normalized_w2=norm_w2,
                    episode=episode,
                    part=part
                )
                
                if parsed['is_sum']:
                    channels['sum'] = channel
                elif parsed['is_quadrature']:
                    channels['quadrature'] = channel
                elif parsed['is_component']:
                    if 'components' not in channels:
                        channels['components'] = []
                    channels['components'].append(channel)
        
        return channels
    
    def load_all_episodes(self, zip_path: Path) -> List[Dict]:
        episodes = {}
        parsed_count = 0
        
        with zipfile.ZipFile(zip_path, 'r') as zf:
            file_list = zf.namelist()
            
            for filename in file_list:
                parsed = self.parse_filename(filename)
                if parsed:
                    parsed_count += 1
                    key = (parsed['episode'], parsed['part'])
                    if key not in episodes:
                        episodes[key] = []
                    episodes[key].append(parsed)
        
        if not episodes:
            logger.warning(f"Не найдено файлов по шаблону в {zip_path.name}!")
            logger.warning(f"Первые 10 файлов в архиве: {file_list[:10]}")
            logger.warning(f"Всего файлов в архиве: {len(file_list)}")
        else:
            logger.info(f"Найдено {parsed_count} файлов в {zip_path.name}, "
                    f"эпизодов: {len(episodes)}")
        
        results = []
        for (episode, part), files in sorted(episodes.items()):
            channels = self.load_episode(zip_path, episode, part)
            if channels:
                results.append({
                    'episode': episode,
                    'part': part,
                    'channels': channels,
                    'archive': zip_path.name
                })
        
        return results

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


class RealFeatureExtractor:
    def __init__(self, config: SignalConfig = None, feature_config: Dict = None):
        self.config = config or SignalConfig()
        self.feature_config = feature_config or {}
        self.parser = RealSignalParser(config)
        self.direction_detector = RotationDirectionDetector()
        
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

    def extract_contamination_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        n = len(signal)
        samples_per_period = int(self.config.fs / self.config.f_sig)  
        
        if n < samples_per_period * 3: 
            features[f'{prefix}max_deviation_depth'] = 0.0
            features[f'{prefix}max_deviation_duration_periods'] = 0.0
            return features

        n_periods = n // samples_per_period
        period_maxs = []
        period_mins = []
        for i in range(n_periods):
            start = i * samples_per_period
            end = start + samples_per_period
            period_maxs.append(np.max(signal[start:end]))
            period_mins.append(np.min(signal[start:end]))
        
        maxs = np.array(period_maxs)
        mins = np.array(period_mins)

        window_size = min(101, n_periods // 2) 
        if window_size % 2 == 0: window_size += 1 # Делаем нечетным для симметрии

        normal_maxs = pd.Series(maxs).rolling(window=window_size, center=True, min_periods=1).median().values
        normal_mins = pd.Series(mins).rolling(window=window_size, center=True, min_periods=1).median().values
        
        normal_maxs = np.maximum(normal_maxs, 1e-6)
        normal_mins = np.minimum(normal_mins, -1e-6)
        
        relative_max_dev = (normal_maxs - maxs) / (np.abs(normal_maxs) + 1e-6)
        is_max_constriction = relative_max_dev > 0.10 # Пик упал более чем на 10%

        relative_min_dev = (mins - normal_mins) / (np.abs(normal_mins) + 1e-6)
        is_min_constriction = relative_min_dev > 0.10 

        is_constriction = is_max_constriction | is_min_constriction

        edge_cut = max(1, int(n_periods * 0.10))
        is_constriction[:edge_cut] = False
        is_constriction[-edge_cut:] = False

        max_anomaly_duration = 0
        current_anomaly_duration = 0
        for constriction in is_constriction:
            if constriction:
                current_anomaly_duration += 1
                max_anomaly_duration = max(max_anomaly_duration, current_anomaly_duration)
            else:
                current_anomaly_duration = 0

        max_deviation_depth = 0.0
        if max_anomaly_duration > 0:
            anomaly_indices = np.where(is_constriction)[0]
            max_dev_max = float(np.max(relative_max_dev[anomaly_indices])) if np.any(is_max_constriction[anomaly_indices]) else 0.0
            max_dev_min = float(np.max(relative_min_dev[anomaly_indices])) if np.any(is_min_constriction[anomaly_indices]) else 0.0
            max_deviation_depth = max(max_dev_max, max_dev_min)

        features[f'{prefix}max_deviation_depth'] = max_deviation_depth
        features[f'{prefix}max_deviation_duration_periods'] = float(max_anomaly_duration)
        return features
    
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
        features['phase_orthogonality_error'] = abs(features['ellipse_phase_shift_deg'] - 90.0)
        return features
    
    def process_archive(self, zip_path: Path) -> List[Dict]:
        logger.info(f"Обработка архива: {zip_path.name}")
        episodes = self.parser.load_all_episodes(zip_path)
        results = []
        
        for ep_data in episodes:
            channels = ep_data['channels']
            if 'sum' not in channels:
                continue
            
            try:
                sum_channel = channels['sum']
                sin_signal, cos_signal = sum_channel.normalized_w1, sum_channel.normalized_w2 
                
                if len(sin_signal) < 10 or len(cos_signal) < 10:
                    continue
                
                direction = self.direction_detector.detect_direction(sin_signal, cos_signal)
                features = self.extract_all_features(sin_signal, cos_signal, direction)

                comp_max_deviation_depth = 0.0
                comp_max_deviation_duration = 0.0

                if 'components' in channels:
                    for comp_channel in channels['components']:
                        if comp_channel.name != "5+9":
                            continue 
                        
                        for sig_name, signal in [('w1', comp_channel.normalized_w1), ('w2', comp_channel.normalized_w2)]:
                            comp_feats = self.extract_contamination_features(signal, prefix=f'comp_{comp_channel.name}_{sig_name}_')
                            depth = comp_feats.get(f'comp_{comp_channel.name}_{sig_name}_max_deviation_depth', 0.0)
                            duration = comp_feats.get(f'comp_{comp_channel.name}_{sig_name}_max_deviation_duration_periods', 0.0)
                            if depth > comp_max_deviation_depth: comp_max_deviation_depth = depth
                            if duration > comp_max_deviation_duration: comp_max_deviation_duration = duration
                            features.update(comp_feats)

                features['comp_max_deviation_depth'] = comp_max_deviation_depth
                features['comp_max_deviation_duration_periods'] = comp_max_deviation_duration
                features.update({'archive': ep_data['archive'], 'episode': ep_data['episode'], 'part': ep_data['part'], 
                                 'rotation_direction': direction, 'sin_channel': f"{sum_channel.name}_w1", 
                                 'cos_channel': f"{sum_channel.name}_w2", 'signal_length': len(sin_signal)})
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

    def auto_label_features(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """
        Автоматическая разметка классов на основе физических моделей дефектов,
        согласованных с src/generate_signals.py.
        """
        rms_median = df_features['sin_RMS'].median()
        thd_50 = df_features['sin_THD_percent'].median()
        snr_50 = df_features['sin_SNR_dB'].median()
        phase_median = df_features['ellipse_phase_shift_deg'].median()

        logger.info(f"Базовые статистики:")
        logger.info(f"  RMS  median = {rms_median:.3f}")
        logger.info(f"  THD  median = {thd_50:.2f}%")
        logger.info(f"  SNR  median = {snr_50:.1f} dB")
        logger.info(f"  Phase median = {phase_median:.1f}°")

        thd_contamination = max(5.0, thd_50 * 1.5)

        rms_amplitude_loss = rms_median * 0.85

        snr_noise = min(25.0, snr_50 * 0.7)

        noise_ratio_threshold = df_features['sin_noise_to_signal_ratio'].quantile(0.75) * 1.2

        phase_deviation = 5.0

        thresholds = {
            'thd_contamination': thd_contamination,
            'rms_amplitude_loss': rms_amplitude_loss,
            'snr_noise': snr_noise,
            'noise_ratio': noise_ratio_threshold,
            'phase_deviation': phase_deviation,
        }

        logger.info(f"Пороги дефектов:")
        logger.info(f"  Contamination : THD > {thd_contamination:.2f}%")
        logger.info(f"  Amplitude loss: RMS < {rms_amplitude_loss:.3f}")
        logger.info(f"  Noise         : SNR < {snr_noise:.1f} dB И noise_ratio > {noise_ratio_threshold:.4f}")
        logger.info(f"  Phase imbalance: |phase - 90°| > {phase_deviation:.1f}°")

        def detect_defects(row):
            defects = []

            depth = row.get('comp_max_deviation_depth', 0.0)
            dur   = row.get('comp_max_deviation_duration_periods', 0.0)
            if depth > 0.10 and 2 <= dur <= 15:
                defects.append('contamination')

            sin_rms, cos_rms = row.get('sin_RMS', 1.0), row.get('cos_RMS', 1.0)
            if sin_rms < thresholds['rms_amplitude_loss'] and cos_rms < thresholds['rms_amplitude_loss']:
                defects.append('amplitude_loss')

            sin_snr = row.get('sin_SNR_dB', 100.0)
            cos_snr = row.get('cos_SNR_dB', 100.0)
            sin_nr = row.get('sin_noise_to_signal_ratio', 0.0)
            cos_nr = row.get('cos_noise_to_signal_ratio', 0.0)
            snr_bad = (sin_snr < thresholds['snr_noise']) and (cos_snr < thresholds['snr_noise'])
            nr_bad = (sin_nr > thresholds['noise_ratio']) or (cos_nr > thresholds['noise_ratio'])
            if snr_bad and nr_bad:
                defects.append('noise')

            phase_shift = row.get('ellipse_phase_shift_deg', 90.0)
            if abs(abs(phase_shift) - 90.0) > thresholds['phase_deviation']:
                defects.append('phase_imbalance')

            return defects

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

        df_features['class_label'] = df_features.apply(
            lambda row: DEFECT_TO_CLASS.get(frozenset(detect_defects(row)), -1),
            axis=1
        )

        class_dist = df_features['class_label'].value_counts().sort_index()
        logger.info(f"Распределение классов после разметки:")
        for cls, cnt in class_dist.items():
            logger.info(f"  Class {int(cls):2d}: {cnt:5d} ({cnt/len(df_features)*100:5.2f}%)")

        n_unlabeled = (df_features['class_label'] == -1).sum()
        if n_unlabeled > 0:
            logger.warning(f"Не размечено (неизвестная комбинация): {n_unlabeled}")

        return df_features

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
                
                save_path = os.path.join(class_dir, f"ep{episode}_part{part}.png")
                plt.savefig(save_path, dpi=150)
                plt.close()

                if 'components' in episode_data:
                    for comp_channel in episode_data['components']:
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
                        save_path_comp = os.path.join(class_dir, f"ep{episode}_part{part}_COMP_{safe_name}.png")
                        plt.savefig(save_path_comp, dpi=150)
                        plt.close()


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
    
    feature_config = config.get('features', {})
    
    extractor = RealFeatureExtractor(signal_config, feature_config)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    raw_dir = config.get('data', {}).get('real', {}).get('raw_dir', 'data/real/raw')
    if not os.path.isabs(raw_dir):
        raw_dir = os.path.join(base_dir, raw_dir)
    
    processed_dir = config.get('data', {}).get('real', {}).get('processed_dir', 'data/real/processed')
    if not os.path.isabs(processed_dir):
        processed_dir = os.path.join(base_dir, processed_dir)
    
    output_csv = os.path.join(processed_dir, 'real_features.csv')
    df_features = extractor.process_directory(raw_dir, output_csv)
    
    if len(df_features) > 0:
        df_labeled = extractor.auto_label_features(df_features)
        df_balanced = extractor.balance_classes(df_labeled, strategy='oversample')

        final_output_csv = os.path.join(processed_dir, 'real_features_auto_labeled.csv')
        df_balanced.to_csv(final_output_csv, sep=';', index=False)
        print(f"\nРазмеченный и сбалансированный датасет сохранен в: {final_output_csv}")

        print("\nДиагностика")
        df_sample = df_balanced[(df_balanced['archive'] == 'truedata_100926.zip') & (df_balanced['episode'] == 0) & (df_balanced['part'] == 9)]
        depth = df_sample['comp_max_deviation_depth'].iloc[0]
        rms = df_sample['sin_RMS'].iloc[0]
        cv = df_sample['sin_rms_cv'].iloc[0]

        threshold = max(0.10, df_balanced['comp_max_deviation_depth'].median() * 1.3)
            
        print(f"comp_max_deviation_depth: {depth:.4f} (порог: {threshold:.4f})")
        print(f"sin_RMS: {rms:.4f}, sin_rms_cv: {cv:.4f}")

        print("\nРаспределение классов в датасете:")
        print(df_balanced['class_label'].value_counts().sort_index())

        plots_output_dir = os.path.join(base_dir, 'outputs', 'real_signals')
        extractor.plot_sample_signals_by_class(df_balanced, raw_dir, plots_output_dir, max_samples=50)

        thresholds_info = {
            'thd_high': 10.0, 'rms_low': 0.25, 'phase_deviation': 15.0, 'ellipticity_low': 0.75,
            'noise_indicator': float(df_features[df_features['sin_THD_percent'] < 5.0]['sin_THD_percent'].quantile(0.9) * 2) if len(df_features[df_features['sin_THD_percent'] < 5.0]) > 0 else 8.0
        }
        with open(os.path.join(processed_dir, 'auto_label_thresholds.json'), 'w') as f:
            json.dump(thresholds_info, f, indent=2)

        metadata = {
            'total_episodes': len(df_features),
            'total_features': df_features.shape[1],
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
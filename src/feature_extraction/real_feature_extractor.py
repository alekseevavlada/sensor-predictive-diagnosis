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
    """Конфигурация считывания бинарных файлов АЦП"""
    fs: int = 200000
    f_sig: int = 2000
    adc_bits: int = 12        # Данные 12-битные, упакованные в 3 байта
    adc_max: int = 4095       # Максимальное значение 12-битного АЦП (2^12 - 1)
    dtype: np.dtype = np.dtype('uint8') # Читаем как байты для ручной распаковки
    normalize: bool = True

@dataclass
class ChannelData:
    """Контейнер для данных канала"""
    name: str
    w1: np.ndarray  
    w2: np.ndarray  
    normalized_w1: np.ndarray  
    normalized_w2: np.ndarray 
    episode: int
    part: int

    @property
    def raw(self) -> np.ndarray:
        """Возвращает w1 для обратной совместимости"""
        return self.w1
    
    @property
    def normalized(self) -> np.ndarray:
        """Возвращает normalized_w1 для обратной совместимости"""
        return self.normalized_w1


class RealSignalParser:
    """Парсер ZIP-архивов с бинарными данными АЦП"""

    FILE_PATTERN = re.compile(
        r'ADC_CH(?P<channels>\d+\+\d+)_PART(?P<part>\d+)_EP(?P<episode>\d+)\.bin',
        re.IGNORECASE
    )
    
    def __init__(self, config: SignalConfig = None):
        self.config = config or SignalConfig()
        
    def discover_archives(self, raw_dir: str) -> List[Path]:
        """Найти все ZIP-архивы в директории"""
        raw_path = Path(raw_dir)
        # archives = sorted(raw_path.glob('truedata_*.zip'))
        archives = sorted(raw_path.glob('truedata_100926.zip'))
        logger.info(f"Найдено {len(archives)} архивов в {raw_dir}")
        return archives

    def parse_filename(self, filename: str) -> Optional[Dict]:
        """Разобрать имя файла на компоненты (игнорирует путь внутри архива)"""
        basename = os.path.basename(filename)
        
        # Используем fullmatch для точного совпадения с именем файла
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
        """Чтение и распаковка 12-битных данных из 3-байтных пакетов"""
        with zipfile.ZipFile(zip_path, 'r') as zf:
            with zf.open(filename) as f:
                ba = f.read()
        
        # Проверка минимальной длины
        if len(ba) < 11:
            logger.warning(f"Файл {filename} слишком короткий: {len(ba)} байт")
            return np.array([]), np.array([])
        
        try:
            containsTs = ba[6] == 0 and ba[7] == 0
            offset = 8 if containsTs else 0
            w1 = np.array([ba[x] + ((ba[x + 1] & 0x0F) * 256) 
                        for x in range(offset, len(ba) - 2, 3)], dtype=np.float64)

            w2 = np.array([((ba[x + 1] >> 4) + (ba[x + 2] * 16)) 
                        for x in range(offset, len(ba) - 2, 3)], dtype=np.float64)

            plt.clf()
            plt.plot(w1)
            plt.plot(w2, 'r')
            # plt.show()

            # samples_per_period = int(self.config.fs / self.config.f_sig)
            n_samples = min(len(w1), 2000)
            if n_samples > 0:
                w1 = w1[:n_samples]
                w2 = w2[:n_samples]

            basename = os.path.basename(filename)
  
            is_component_file = not ('CH1+3' in basename or 'CH14+15' in basename)

            if 'EP0' in basename and 'PART0' in basename:
                plt.figure(figsize=(10, 4))
                plt.plot(w1, linewidth=0.8)
                plt.plot(w2, 'r', linewidth=0.8)

                title_suffix = "Component Channel" if is_component_file else "Sum/Quadrature Channel"
                plt.title(f"{title_suffix}: {basename}")

                plt.xlabel("Samples")
                plt.ylabel("ADC Value")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()

                save_name = basename.replace(".bin", ".png")
                if is_component_file:
                    save_name = f"COMP_{save_name}"
                    
                save_path = f'outputs/debug_{save_name}'
                plt.savefig(save_path, dpi=150)
                plt.close()
                logger.info(f"График сохранен в {save_path}")
            
            return w1, w2
            
        except Exception as e:
            logger.error(f"Ошибка распаковки {filename}: {e}")
            return np.array([]), np.array([])


    def normalize_adc(self, data: np.ndarray) -> np.ndarray:
        """Нормализация 12-битного АЦП в диапазон [-1, 1] с корректным удалением DC"""
        if not self.config.normalize or len(data) == 0:
            return data
        
        # Сначала центрируем данные, удаляя DC-смещение
        data_centered = data - np.mean(data)
        
        # Затем масштабируем по теоретической максимальной амплитуде (половина от 4095)
        return data_centered / 2047.5
    
    def load_episode(self, zip_path: Path, episode: int, part: int = 0) -> Dict[str, ChannelData]:
        """Загрузить все каналы для конкретного эпизода и части"""
        channels = {}
        
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for filename in zf.namelist():
                parsed = self.parse_filename(filename)
                if parsed is None:
                    continue
                
                if parsed['episode'] != episode or parsed['part'] != part:
                    continue
                
                # Читаем оба канала
                w1, w2 = self.read_binary_file(zip_path, filename)
                
                # Нормализация
                norm_w1 = self.normalize_adc(w1)
                norm_w2 = self.normalize_adc(w2)

                norm_w1 = np.real(norm_w1)
                norm_w2 = np.real(norm_w2)
                
                # Очистка от NaN/Inf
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
        """Анализ структуры архива: какие каналы и эпизоды есть"""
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
        """
        Определить направление вращения.
        Returns: +1 если cos опережает sin на 90 градусов, -1 если отстает
        """
        # Гарантируем вещественный тип float64
        sin_signal = np.real(np.asarray(sin_signal, dtype=np.float64))
        cos_signal = np.real(np.asarray(cos_signal, dtype=np.float64))

        analytic_signal = sin_signal + 1j * cos_signal
        
        # Извлекаем фазу и вычисляем её изменение
        phase = np.unwrap(np.angle(analytic_signal))
        phase_diff = np.diff(phase)
        median_diff = np.median(phase_diff)
        
        return 1 if median_diff > 0 else -1
    
    @staticmethod
    def correct_direction(sin_signal: np.ndarray, cos_signal: np.ndarray, 
                         target_direction: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Привести сигналы к единому направлению вращения"""
        current_dir = RotationDirectionDetector.detect_direction(sin_signal, cos_signal)
        
        if current_dir != target_direction:
            cos_corrected = -cos_signal
            logger.info("Направление вращения скорректировано (инверсия cos)")
            return sin_signal, cos_corrected
        
        return sin_signal, cos_signal


class RealFeatureExtractor:
    """Извлечение признаков из реальных сигналов энкодера"""
    
    def __init__(self, config: SignalConfig = None, feature_config: Dict = None):
        self.config = config or SignalConfig()
        self.feature_config = feature_config or {}
        self.parser = RealSignalParser(config)
        self.direction_detector = RotationDirectionDetector()
        
    def extract_spectral_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        features = {}
        n = len(signal)

        dc_level = float(np.mean(signal))
        features[f'{prefix}DC_level'] = dc_level
        
        signal_ac = signal - dc_level

        fft_vals = fft(signal_ac)
        fft_freqs = fftfreq(n, d=1.0/self.config.fs)
        fft_magnitude = np.abs(fft_vals) / n
        
        pos_freqs = fft_freqs[:n//2]
        pos_mag = fft_magnitude[:n//2]
        
        # Динамический поиск в диапазоне 1000-5000 Гц
        freq_resolution = self.config.fs / n
        search_start = max(1, int(1000 / freq_resolution))
        search_end = min(n // 2, int(5000 / freq_resolution))
        
        fundamental_idx = search_start + np.argmax(pos_mag[search_start:search_end])
        
        fundamental_freq = pos_freqs[fundamental_idx]
        fundamental_amp = pos_mag[fundamental_idx]
        
        harmonics = []
        max_harmonic = self.feature_config.get('classical', {}).get('max_harmonic', 5)
        
        for h in range(2, max_harmonic + 1):
            target_freq = fundamental_freq * h
            if target_freq > self.config.fs / 2:
                break
            freq_idx = np.argmin(np.abs(pos_freqs - target_freq))
            # Узкое окно вокруг гармоники
            window_bins = max(1, int(0.01 * n))
            start = max(0, freq_idx - window_bins)
            end = min(n//2, freq_idx + window_bins)
            harmonic_amp = np.max(pos_mag[start:end])
            harmonics.append(harmonic_amp)
            features[f'{prefix}H{h}_amplitude'] = harmonic_amp
        
        if fundamental_amp > 1e-6:
            thd = np.sqrt(sum(h**2 for h in harmonics)) / fundamental_amp
            features[f'{prefix}THD_percent'] = thd * 100
            features[f'{prefix}THD_dB'] = 20 * np.log10(thd + 1e-10)
        else:
            features[f'{prefix}THD_percent'] = 0.0
            features[f'{prefix}THD_dB'] = -100.0
        
        features[f'{prefix}H1_amplitude'] = fundamental_amp
        features[f'{prefix}H1_frequency'] = fundamental_freq
        
        return features
    
    def extract_statistical_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        """Статистические признаки"""
        features = {}
        
        features[f'{prefix}mean'] = np.mean(signal)
        features[f'{prefix}median'] = np.median(signal)
        features[f'{prefix}std'] = np.std(signal)
        features[f'{prefix}variance'] = np.var(signal)
        features[f'{prefix}RMS'] = np.sqrt(np.mean(signal**2))
        
        features[f'{prefix}skewness'] = stats.skew(signal)
        features[f'{prefix}kurtosis'] = stats.kurtosis(signal)
        
        peak = np.max(np.abs(signal))
        rms = features[f'{prefix}RMS']
        features[f'{prefix}crest_factor'] = peak / (rms + 1e-10)
        
        zero_crossings = np.sum(np.diff(np.signbit(signal))) / len(signal)
        features[f'{prefix}zero_crossing_rate'] = zero_crossings
        
        analytic_signal = hilbert(signal)
        envelope = np.abs(analytic_signal)
        
        features[f'{prefix}envelope_mean'] = np.mean(envelope)
        features[f'{prefix}envelope_std'] = np.std(envelope)
        features[f'{prefix}envelope_max'] = np.max(envelope)
        features[f'{prefix}envelope_min'] = np.min(envelope)
        features[f'{prefix}envelope_variance'] = np.var(envelope)
        
        return features

    def extract_stability_features(self, signal: np.ndarray, prefix: str = '') -> Dict[str, float]:
        """
        Оценивает постоянство спектральных и амплитудных характеристик сигнала.
        """
        features = {}
        n = len(signal)
        samples_per_period = int(self.config.fs / self.config.f_sig)

        min_periods_for_stability = 15
        if n < samples_per_period * min_periods_for_stability:
            features[f'{prefix}thd_cv'] = 0.0
            features[f'{prefix}rms_cv'] = 0.0
            return features

        segment_length = samples_per_period * 10 
        n_segments = max(1, (n - segment_length) // (segment_length // 2) + 1)  
        
        thd_values = []
        rms_values = []
        
        for i in range(n_segments):
            start = i * (segment_length // 2)
            end = min(start + segment_length, n)
            seg = signal[start:end]
            
            if len(seg) < samples_per_period * 2:
                continue

            dc = np.mean(seg)
            seg_ac = seg - dc
            fft_vals = fft(seg_ac)
            fft_freqs = fftfreq(len(seg), d=1.0/self.config.fs)
            fft_mag = np.abs(fft_vals) / len(seg)
            
            pos_idx = np.where(fft_freqs > 0)[0]
            pos_freqs = fft_freqs[pos_idx]
            pos_mag = fft_mag[pos_idx]

            freq_res = self.config.fs / len(seg)
            s_start = max(0, int(1000 / freq_res))
            s_end = min(len(pos_freqs), int(5000 / freq_res))
            
            if s_end > s_start:
                fund_idx_local = s_start + np.argmax(pos_mag[s_start:s_end])
                fund_amp = pos_mag[fund_idx_local]
                
                harmonics_sq_sum = 0.0
                for h in range(2, 6):
                    target_f = pos_freqs[fund_idx_local] * h
                    if target_f > self.config.fs / 2: break
                    h_idx = np.argmin(np.abs(pos_freqs - target_f))
                    w_bins = max(1, int(0.01 * len(seg)))
                    h_amp = np.max(pos_mag[max(0,h_idx-w_bins):min(len(pos_mag),h_idx+w_bins)])
                    harmonics_sq_sum += h_amp**2
                    
                seg_thd = np.sqrt(harmonics_sq_sum) / (fund_amp + 1e-10) if fund_amp > 1e-6 else 0.0
                thd_values.append(seg_thd * 100)

            seg_rms = np.sqrt(np.mean(seg**2))
            rms_values.append(seg_rms)
        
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
        """
        Вычисляет признаки для детекции кратковременных провалов амплитуды (Contamination).
        """
        features = {}
        n = len(signal)
        samples_per_period = int(self.config.fs / self.config.f_sig)  
        
        if n < samples_per_period * 3: 
            features[f'{prefix}max_dip_depth'] = 0.0
            features[f'{prefix}max_dip_duration_periods'] = 0.0
            return features

        analytic_signal = hilbert(signal)
        envelope = np.abs(analytic_signal)

        n_periods = n // samples_per_period
        segment_amplitudes = []
        
        for i in range(n_periods):
            start = i * samples_per_period
            end = start + samples_per_period
            segment_amplitudes.append(np.median(envelope[start:end]))
        
        if len(segment_amplitudes) == 0:
            features[f'{prefix}max_dip_depth'] = 0.0
            features[f'{prefix}max_dip_duration_periods'] = 0.0
            return features

        seg_amps = np.array(segment_amplitudes)
        
        window_size = 5
        local_normal_levels = pd.Series(seg_amps).rolling(window=window_size, center=True, min_periods=1).median().values
        local_normal_levels = np.maximum(local_normal_levels, 1e-6)
        is_dip = seg_amps < (0.91 * local_normal_levels)
        
        max_dip_duration = 0
        current_dip_duration = 0
        for dip in is_dip:
            if dip:
                current_dip_duration += 1
                max_dip_duration = max(max_dip_duration, current_dip_duration)
            else:
                current_dip_duration = 0
                
        local_max_dip_depth = 0.0
        if max_dip_duration > 0:
            dip_indices = np.where(is_dip)[0]
            local_max_dip_depth = float(np.max(1.0 - (seg_amps[dip_indices] / local_normal_levels[dip_indices])))

        half_point = len(seg_amps) // 2
        norm_level = np.median(seg_amps[:half_point])
        current_level = np.median(seg_amps[half_point:])
        global_drop = max(0.0, 1.0 - (current_level / norm_level)) if norm_level > 1e-6 else 0.0

        x = np.arange(len(seg_amps))
        x_norm = (x - x.mean()) / (x.std() + 1e-10)

        slope, intercept = np.polyfit(x_norm, seg_amps, 1)
        
        trend_drop = 0.0
        correlation = np.corrcoef(x_norm, seg_amps)[0, 1]
        
        if slope < -0.3 and correlation < -0.5: 
            predicted_start = slope * x_norm[0] + intercept
            predicted_end = slope * x_norm[-1] + intercept
            if predicted_start > 1e-6:
                trend_drop = (predicted_start - predicted_end) / predicted_start

        final_depth = max(local_max_dip_depth, global_drop, trend_drop)
        
        final_duration = float(max_dip_duration)
        if global_drop > 0.005 or trend_drop > 0.005:
            tail_periods = len(seg_amps) - half_point
            final_duration = max(final_duration, float(tail_periods))

        features[f'{prefix}max_dip_depth'] = final_depth
        features[f'{prefix}max_dip_duration_periods'] = final_duration
        
        return features
    
    def extract_elliptical_features(self, sin_signal: np.ndarray, 
                                cos_signal: np.ndarray, 
                                prefix: str = '') -> Dict[str, float]:
        """Эллиптические признаки фигуры Лиссажу с максимальной защитой от сбоев"""
        features = {}
        
        sin_signal = np.real(np.asarray(sin_signal, dtype=np.float64))
        cos_signal = np.real(np.asarray(cos_signal, dtype=np.float64))
        sin_signal = np.nan_to_num(sin_signal, nan=0.0, posinf=0.0, neginf=0.0)
        cos_signal = np.nan_to_num(cos_signal, nan=0.0, posinf=0.0, neginf=0.0)

        dc_sin = float(np.mean(sin_signal))
        dc_cos = float(np.mean(cos_signal))
        
        sin_centered = sin_signal - dc_sin
        cos_centered = cos_signal - dc_cos
        
        if np.var(sin_centered) < 1e-8 or np.var(cos_centered) < 1e-8:
            logger.debug(f"Сигнал практически постоянный (дисперсия 0), эллиптические признаки обнулены.")
            for key in ['center_x', 'center_y', 'semi_major', 'semi_minor', 
                        'rotation_angle_rad', 'rotation_angle_deg', 'ellipticity',
                        'phase_shift_rad', 'phase_shift_deg', 'area', 'perimeter',
                        'fitting_quality', 'amplitude_modulation']:
                features[f'{prefix}{key}'] = 0.0
            features[f'{prefix}center_x'] = dc_sin
            features[f'{prefix}center_y'] = dc_cos
            return features
        
        try:
            features[f'{prefix}center_x'] = dc_sin
            features[f'{prefix}center_y'] = dc_cos
            
            # Нормализуем амплитуды перед расчетом эллипса
            amp_sin = np.std(sin_centered)
            amp_cos = np.std(cos_centered)
            
            if amp_sin > 1e-10 and amp_cos > 1e-10:
                sin_normalized = sin_centered / amp_sin
                cos_normalized = cos_centered / amp_cos
            else:
                sin_normalized = sin_centered
                cos_normalized = cos_centered
            
            # Теперь считаем ковариационную матрицу на нормализованных сигналах
            cov_matrix = np.cov(sin_normalized, cos_normalized)
            cov_matrix = np.real(cov_matrix)
            cov_matrix = (cov_matrix + cov_matrix.T) / 2.0
            
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            
            semi_major = float(np.sqrt(2.0 * np.max(eigenvalues)))
            semi_minor = float(np.sqrt(2.0 * np.min(eigenvalues)))
            
            major_axis_idx = int(np.argmax(eigenvalues))
            angle_rad = float(np.arctan2(eigenvectors[1, major_axis_idx], 
                                        eigenvectors[0, major_axis_idx]))
            features[f'{prefix}rotation_angle_rad'] = angle_rad
            features[f'{prefix}rotation_angle_deg'] = float(np.degrees(angle_rad))
            
            if semi_major > 1e-10:
                eccentricity = float(np.sqrt(max(0.0, 1.0 - (semi_minor / semi_major)**2)))
                features[f'{prefix}ellipticity'] = 1.0 - eccentricity
            else:
                features[f'{prefix}ellipticity'] = 0.0
            
            # Вычисляем FFT обоих сигналов
            fft_sin = fft(sin_centered * np.hanning(len(sin_centered)))
            fft_cos = fft(cos_centered * np.hanning(len(cos_centered)))

            cross_spectrum = np.conj(fft_sin) * fft_cos
            
            # Фаза кросс-спектра на основной частоте
            # Находим индекс основной частоты
            freqs = fftfreq(len(sin_centered), d=1.0/self.config.fs)
            pos_freqs_idx = np.where(freqs > 0)[0]
            
            # Ищем пик в спектре sin
            mag_sin = np.abs(fft_sin[pos_freqs_idx])
            fundamental_idx_local = pos_freqs_idx[np.argmax(mag_sin)]
            
            # Берем фазу кросс-спектра на этой частоте
            phase_at_fundamental = np.angle(cross_spectrum[fundamental_idx_local])
            
            # Преобразуем в градусы и нормализуем к [-180, 180]
            phase_shift_deg = float(np.degrees(phase_at_fundamental))
            phase_shift_deg = (phase_shift_deg + 180) % 360 - 180
            
            features[f'{prefix}phase_shift_rad'] = float(np.radians(phase_shift_deg))
            features[f'{prefix}phase_shift_deg'] = phase_shift_deg
            
            area = float(np.pi * semi_major * semi_minor)
            features[f'{prefix}area'] = area
            
            h = ((semi_major - semi_minor) / (semi_major + semi_minor + 1e-10))**2
            perimeter = float(np.pi * (semi_major + semi_minor) * 
                            (1 + 3*h / (10 + np.sqrt(max(0.0, 4 - 3*h)))))
            features[f'{prefix}perimeter'] = perimeter
            
            if semi_major > 1e-10 and semi_minor > 1e-10:
                normalized_sin = sin_centered / semi_major
                normalized_cos = cos_centered / semi_minor
                radius = np.sqrt(normalized_sin**2 + normalized_cos**2)
                fitting_error = float(np.std(radius - 1.0))
                features[f'{prefix}fitting_quality'] = 1.0 / (1.0 + fitting_error)
            else:
                features[f'{prefix}fitting_quality'] = 0.0
            
            amplitude_modulation = float(np.std(np.sqrt(sin_centered**2 + cos_centered**2)))
            features[f'{prefix}amplitude_modulation'] = amplitude_modulation
            
        except Exception as e:
            logger.error(f"  Критическая ошибка в эллиптических признаках: {e}")
            for key in ['center_x', 'center_y', 'semi_major', 'semi_minor', 
                        'rotation_angle_rad', 'rotation_angle_deg', 'ellipticity',
                        'phase_shift_rad', 'phase_shift_deg', 'area', 'perimeter',
                        'fitting_quality', 'amplitude_modulation']:
                features[f'{prefix}{key}'] = 0.0
        
        return features

    def extract_all_features(self, sin_signal: np.ndarray, 
                            cos_signal: np.ndarray,
                            direction: int = 1) -> Dict[str, float]:
        """Извлечь все признаки из пары сигналов sin/cos"""
        features = {}
        
        if direction == -1:
            cos_signal = -cos_signal
        
        features.update(self.extract_spectral_features(sin_signal, 'sin_'))
        features.update(self.extract_spectral_features(cos_signal, 'cos_'))
        
        features.update(self.extract_statistical_features(sin_signal, 'sin_'))
        features.update(self.extract_statistical_features(cos_signal, 'cos_'))

        features.update(self.extract_stability_features(sin_signal, 'sin_'))
        features.update(self.extract_stability_features(cos_signal, 'cos_'))

        # features.update(self.extract_contamination_features(sin_signal, 'sin_'))
        # features.update(self.extract_contamination_features(cos_signal, 'cos_'))
        
        features.update(self.extract_elliptical_features(sin_signal, cos_signal, 'ellipse_'))
        
        features['cross_correlation'] = np.corrcoef(sin_signal, cos_signal)[0, 1]
        features['amplitude_ratio'] = (np.std(sin_signal) / (np.std(cos_signal) + 1e-10))
        features['phase_orthogonality_error'] = abs(features['ellipse_phase_shift_deg'] - 90.0)
        
        return features
    
    def process_archive(self, zip_path: Path) -> List[Dict]:
        logger.info(f"Обработка архива: {zip_path.name}")
        
        episodes = self.parser.load_all_episodes(zip_path)
        results = []
        
        for ep_data in episodes:
            channels = ep_data['channels']
    
            if 'sum' not in channels:
                logger.warning(f"Пропуск эпизода {ep_data['episode']}, части {ep_data['part']}: нет канала sum")
                continue
            
            try:
                sum_channel = channels['sum']
                sin_signal = sum_channel.normalized_w1
                cos_signal = sum_channel.normalized_w2 
                
                if len(sin_signal) < 10 or len(cos_signal) < 10:
                    logger.warning(f"Эпизод {ep_data['episode']}: сигналы слишком короткие")
                    continue
                
                direction = self.direction_detector.detect_direction(sin_signal, cos_signal)
                
                # Извлекаем основные спектральные, статистические и эллиптические признаки из Sum
                features = self.extract_all_features(sin_signal, cos_signal, direction)

                comp_max_dip_depth = 0.0
                comp_max_dip_duration = 0.0

                if 'components' in channels:
                    for comp_channel in channels['components']:
                        if comp_channel.name != "5+9":
                            continue
                        
                        for sig_name, signal in [('w1', comp_channel.normalized_w1), ('w2', comp_channel.normalized_w2)]:
                            comp_feats = self.extract_contamination_features(signal, prefix=f'comp_{comp_channel.name}_{sig_name}_')
                      
                            depth = comp_feats.get(f'comp_{comp_channel.name}_{sig_name}_max_dip_depth', 0.0)
                            duration = comp_feats.get(f'comp_{comp_channel.name}_{sig_name}_max_dip_duration_periods', 0.0)

                            if depth > comp_max_dip_depth:
                                comp_max_dip_depth = depth
                            if duration > comp_max_dip_duration:
                                comp_max_dip_duration = duration
               
                            features.update(comp_feats)

                features['comp_max_dip_depth'] = comp_max_dip_depth
                features['comp_max_dip_duration_periods'] = comp_max_dip_duration

                features['archive'] = ep_data['archive']
                features['episode'] = ep_data['episode']
                features['part'] = ep_data['part']
                features['rotation_direction'] = direction
                features['sin_channel'] = f"{sum_channel.name}_w1"
                features['cos_channel'] = f"{sum_channel.name}_w2"
                features['signal_length'] = len(sin_signal)
                
                results.append(features)
                
            except Exception as e:
                logger.error(f"Ошибка в эпизоде {ep_data['episode']}, части {ep_data['part']}: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue
        
        logger.info(f"Извлечено {len(results)} наборов признаков из {zip_path.name}")
        return results
    
    def process_directory(self, raw_dir: str, output_path: str = None) -> pd.DataFrame:
        """Обработать все архивы в директории"""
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
        Автоматическая разметка на основе физических критериев (15 классов).
        """
        logger.info("Начинаем автоматическую разметку на основе физических критериев...")

        thresholds = {  
            'rms_low': 0.65,           
            'thd_noise': 75.0,                 
            'phase_deviation': 15.0,
            'contamination_depth': 0.01,      
            'contamination_min_dur': 1,     
            'contamination_max_dur': 100,
            'stability_cv_max': 0.05   
        }

        def assign_class(row):
            defects = []

            sin_rms = row.get('sin_RMS', 1.0)
            cos_rms = row.get('cos_RMS', 1.0)
            sin_thd = row.get('sin_THD_percent', 0.0)
            cos_thd = row.get('cos_THD_percent', 0.0)
            phase_shift = row.get('ellipse_phase_shift_deg', 90)

            sin_thd_cv = row.get('sin_thd_cv', 1.0)
            cos_thd_cv = row.get('cos_thd_cv', 1.0)
            sin_rms_cv = row.get('sin_rms_cv', 1.0)
            cos_rms_cv = row.get('cos_rms_cv', 1.0)

            comp_dip_depth = row.get('comp_max_dip_depth', 0.0)
            comp_dip_duration = row.get('comp_max_dip_duration_periods', 0.0)

            is_contamination = (
                (comp_dip_depth >= thresholds['contamination_depth']) and
                (thresholds['contamination_min_dur'] <= comp_dip_duration <= thresholds['contamination_max_dur'])
            )

            is_amp_loss = (
                ((sin_rms < thresholds['rms_low']) or (cos_rms < thresholds['rms_low'])) and
                (sin_rms_cv < thresholds['stability_cv_max']) and
                (cos_rms_cv < thresholds['stability_cv_max'])
            )
                
            is_noise = (
                ((sin_thd > thresholds['thd_noise']) or (cos_thd > thresholds['thd_noise'])) and
                (sin_thd_cv < thresholds['stability_cv_max']) and 
                (cos_thd_cv < thresholds['stability_cv_max'])
            )
            
            is_phase_imb = abs(abs(phase_shift) - 90) > thresholds['phase_deviation']

            if is_contamination:
                defects.append('contamination')
            else:
                if is_amp_loss: defects.append('amplitude_loss')
                if is_noise: defects.append('noise')
                if is_phase_imb: defects.append('phase_imbalance')

            if not defects:
                return 0

            defect_combinations = {
                frozenset(['contamination']): 1,
                frozenset(['amplitude_loss']): 2,
                frozenset(['noise']): 3,
                frozenset(['phase_imbalance']): 4,
                frozenset(['contamination', 'amplitude_loss']): 5,
                frozenset(['contamination', 'noise']): 6,
                frozenset(['contamination', 'phase_imbalance']): 7,
                frozenset(['amplitude_loss', 'noise']): 8,
                frozenset(['amplitude_loss', 'phase_imbalance']): 9,
                frozenset(['noise', 'phase_imbalance']): 10,
                frozenset(['contamination', 'amplitude_loss', 'noise']): 11,
                frozenset(['contamination', 'amplitude_loss', 'phase_imbalance']): 12,
                frozenset(['contamination', 'noise', 'phase_imbalance']): 13,
                frozenset(['amplitude_loss', 'noise', 'phase_imbalance']): 14
            }
            
            return defect_combinations.get(frozenset(defects), -1)

        df_features['class_label'] = df_features.apply(assign_class, axis=1)

        return df_features
    
    def plot_sample_signals_by_class(self, df_labeled: pd.DataFrame, raw_dir: str, output_dir: str, max_samples: int = 10):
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
        final_output_csv = os.path.join(processed_dir, 'real_features_auto_labeled.csv')
        df_labeled.to_csv(final_output_csv, sep=';', index=False)
        print(f"\nРазмеченный датасет сохранен в: {final_output_csv}")
        print("\nРаспределение классов в датасете:")
        print(df_labeled['class_label'].value_counts().sort_index())

        plots_output_dir = os.path.join(base_dir, 'outputs', 'real_signals')
        extractor.plot_sample_signals_by_class(df_labeled, raw_dir, plots_output_dir, max_samples=10)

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
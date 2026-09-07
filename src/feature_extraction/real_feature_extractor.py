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
        archives = sorted(raw_path.glob('truedata_110826.zip'))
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

            # plt.clf()
            # plt.plot(w1)
            # plt.plot(w2, 'r')
            # plt.show()

            samples_per_period = int(self.config.fs / self.config.f_sig)
            n_samples = 2 * samples_per_period
            
            if len(w1) > n_samples:
                w1 = w1[:n_samples]
            if len(w2) > n_samples:
                w2 = w2[:n_samples]

            if filename.endswith('EP0.bin') and 'PART0' in filename:
                plt.clf()
                plt.plot(w1[:200])  
                plt.plot(w2[:200], 'r')  
                plt.tight_layout()
                plt.savefig(f'outputs/debug_{os.path.basename(filename).replace(".bin", ".png")}')
                plt.close()
                logger.info(f"График сохранен в outputs/debug_{os.path.basename(filename).replace('.bin', '.png')}")
            
            return w1, w2
            
        except Exception as e:
            logger.error(f"Ошибка распаковки {filename}: {e}")
            return np.array([]), np.array([])


    def normalize_adc(self, data: np.ndarray) -> np.ndarray:
        """Нормализация 12-битного АЦП в диапазон [-1, 1]"""
        if not self.config.normalize or len(data) == 0:
            return data
        
        # Нормализация относительно середины шкалы (2047.5) и максимума (4095)
        return (data / 2047.5) - 1.0
    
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
        """Спектральные признаки с корректным учетом DC-составляющей"""
        features = {}
        n = len(signal)

        dc_level = float(np.mean(signal))
        features[f'{prefix}DC_level'] = dc_level
        
        # Удаляем DC-составляющую перед спектральным анализом
        signal_ac = signal - dc_level
        
        fft_vals = fft(signal_ac)  # Используем сигнал без DC
        fft_freqs = fftfreq(n, d=1.0/self.config.fs)
        fft_magnitude = np.abs(fft_vals) / n
        
        pos_freqs = fft_freqs[:n//2]
        pos_mag = fft_magnitude[:n//2]
        
        # Ищем основную гармонику, пропуская DC (индекс 0)
        fundamental_idx = np.argmax(pos_mag[1:]) + 1
        fundamental_freq = pos_freqs[fundamental_idx]
        fundamental_amp = pos_mag[fundamental_idx]
        
        harmonics = []
        max_harmonic = self.feature_config.get('classical', {}).get('max_harmonic', 5)
        
        for h in range(2, max_harmonic + 1):
            target_freq = fundamental_freq * h
            freq_idx = np.argmin(np.abs(pos_freqs - target_freq))
            window = int(0.05 * n)
            start = max(0, freq_idx - window)
            end = min(n//2, freq_idx + window)
            harmonic_amp = np.max(pos_mag[start:end])
            harmonics.append(harmonic_amp)
            features[f'{prefix}H{h}_amplitude'] = harmonic_amp
        
        if fundamental_amp > 0:
            thd = np.sqrt(sum(h**2 for h in harmonics)) / fundamental_amp
            features[f'{prefix}THD_percent'] = thd * 100
            features[f'{prefix}THD_dB'] = 20 * np.log10(thd + 1e-10)
        else:
            features[f'{prefix}THD_percent'] = 0.0
            features[f'{prefix}THD_dB'] = -100.0
        
        signal_power = fundamental_amp ** 2
        noise_power = np.mean(pos_mag[1:] ** 2) - signal_power  # Исключаем DC из шума
        if noise_power > 0:
            features[f'{prefix}SNR_dB'] = 10 * np.log10(signal_power / noise_power)
        else:
            features[f'{prefix}SNR_dB'] = 100.0
        
        features[f'{prefix}H1_amplitude'] = fundamental_amp
        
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
    
    def extract_elliptical_features(self, sin_signal: np.ndarray, 
                                    cos_signal: np.ndarray, 
                                    prefix: str = '') -> Dict[str, float]:
        """Эллиптические признаки фигуры Лиссажу с максимальной защитой от сбоев"""
        features = {}
        
        # 1. Жесткое приведение к вещественному float64 и очистка от артефактов
        sin_signal = np.real(np.asarray(sin_signal, dtype=np.float64))
        cos_signal = np.real(np.asarray(cos_signal, dtype=np.float64))
        sin_signal = np.nan_to_num(sin_signal, nan=0.0, posinf=0.0, neginf=0.0)
        cos_signal = np.nan_to_num(cos_signal, nan=0.0, posinf=0.0, neginf=0.0)
        
        # 2. Если сигнал плоский (вал не вращается, эпизод 0)
        # Дисперсия близка к нулю, эллипс вырождается в точку. np.cov сломается.
        if np.var(sin_signal) < 1e-8 or np.var(cos_signal) < 1e-8:
            logger.debug(f"Сигнал практически постоянный (дисперсия 0), эллиптические признаки обнулены.")
            for key in ['center_x', 'center_y', 'semi_major', 'semi_minor', 
                        'rotation_angle_rad', 'rotation_angle_deg', 'ellipticity',
                        'phase_shift_rad', 'phase_shift_deg', 'area', 'perimeter',
                        'fitting_quality', 'amplitude_modulation']:
                features[f'{prefix}{key}'] = 0.0
            return features
        
        try:
            center_x = float(np.mean(sin_signal))
            center_y = float(np.mean(cos_signal))
            features[f'{prefix}center_x'] = center_x
            features[f'{prefix}center_y'] = center_y
            
            sin_centered = sin_signal - center_x
            cos_centered = cos_signal - center_y
            
            # 3. Вычисление ковариационной матрицы с гарантией вещественности и симметрии
            cov_matrix = np.cov(sin_centered, cos_centered)
            cov_matrix = np.real(cov_matrix) # Отбрасываем мнимую часть, если она появилась из-за NaN
            cov_matrix = (cov_matrix + cov_matrix.T) / 2.0  # Принудительная симметрия для численной стабильности
            
            eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
            
            # Защита от отрицательных собственных значений (численные артефакты)
            eigenvalues = np.maximum(eigenvalues, 0.0)
            
            semi_major = float(np.sqrt(2.0 * np.max(eigenvalues)))
            semi_minor = float(np.sqrt(2.0 * np.min(eigenvalues)))
            
            features[f'{prefix}semi_major'] = semi_major
            features[f'{prefix}semi_minor'] = semi_minor
            
            major_axis_idx = int(np.argmax(eigenvalues))
            angle_rad = float(np.arctan2(eigenvectors[1, major_axis_idx], 
                                        eigenvectors[0, major_axis_idx]))
            features[f'{prefix}rotation_angle_rad'] = angle_rad
            features[f'{prefix}rotation_angle_deg'] = float(np.degrees(angle_rad))
            
            if semi_major > 1e-10:
                # max(0.0, ...) защищает от отрицательного значения под корнем из-за погрешностей float
                eccentricity = float(np.sqrt(max(0.0, 1.0 - (semi_minor / semi_major)**2)))
                features[f'{prefix}ellipticity'] = 1.0 - eccentricity
            else:
                features[f'{prefix}ellipticity'] = 0.0
            
            correlation = np.correlate(sin_centered, cos_centered, mode='full')
            lag = int(np.argmax(correlation) - len(sin_centered) + 1)
            phase_shift_rad = float(2 * np.pi * lag / len(sin_centered))
            features[f'{prefix}phase_shift_rad'] = phase_shift_rad
            features[f'{prefix}phase_shift_deg'] = float(np.degrees(phase_shift_rad))
            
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
            # Возврат безопасных нулей при любой непредвиденной ошибке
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
                
                # Отладочный график Лиссажу для первого успешного эпизода
                if ep_data['episode'] == 1 and ep_data['part'] == 1:
                    plt.figure()
                    plt.plot(sin_signal, cos_signal, 'b-', linewidth=0.5)
                    plt.title(f'Lissajous Figure')
                    plt.tight_layout()
                    plt.savefig('outputs/debug_lissajous.png', dpi=150)
                    plt.close()
                    logger.info("График фигуры Лиссажу сохранен в outputs/debug_lissajous.png")
                
                direction = self.direction_detector.detect_direction(sin_signal, cos_signal)
                
                features = self.extract_all_features(sin_signal, cos_signal, direction)
                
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
        
        logger.info(f"Извлечено {len(results)} наборов признаков из {zip_path.name} (всего эпизодов: {len(episodes)})")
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
        dtype=np.dtype('uint16'),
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
        print(f"\nИзвлечено {len(df_features)} наборов признаков")
        print(f"Размерность: {df_features.shape[1]} признаков")
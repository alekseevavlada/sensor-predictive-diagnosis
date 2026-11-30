# src/feature_extraction/classical.py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from scipy.signal import windows, hilbert
from scipy.stats import kurtosis, skew
from tabulate import tabulate
import os
import yaml
import pandas as pd
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')


class ClassicalFeatureExtractor:

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def __init__(self, config_path: str = None, fs: float = 200000, f_sig: float = 2000, max_harmonic: int = 5, lut_size: int = 4096):
        self.config = self._load_config(config_path)
        sig_cfg = self.config.get('signal', {})
        self.fs = sig_cfg.get('fs', fs)
        self.f_sig = sig_cfg.get('f_sig', f_sig)
        self.duration = sig_cfg.get('duration', 0.02)
        self.lut_size = sig_cfg.get('lut_size', lut_size)

        feat_cfg = self.config.get('features', {}).get('classical', {})
        self.max_harmonic = feat_cfg.get('max_harmonic', max_harmonic)
        self.normalize = feat_cfg.get('normalize', True)
        self.norm_method = feat_cfg.get('normalization_method', 'standard')

        data_cfg = self.config.get('data', {})
        self.source = data_cfg.get('source', 'synthetic')
        self.show_lut = feat_cfg.get('show_lut', False)
        self.show_analysis = feat_cfg.get('show_analysis', False)
        self.show_plots = feat_cfg.get('show_plots', False)

        if self.source == 'synthetic':
            self.data_dir = 'data/synthetic'
        else:
            self.data_dir = data_cfg.get('real', {}).get('raw_dir', 'data/real/raw')
        
        self.feature_names: List[str] = []
        self._feature_stats: Dict = {}
        self.t = np.arange(int(self.fs * self.duration)) / self.fs
        self.phase = 2 * np.pi * self.f_sig * self.t
        self.sin_lut, self.cos_lut, self.lut_theta = self._generate_lut()

        self.real_to_synthetic_feature_map = {
            # Spectral
            'sin_DC_level': 'dc_level_sin',
            'cos_DC_level': 'dc_level_cos',
            'sin_THD_percent': 'thd_sin_percent',
            'cos_THD_percent': 'thd_cos_percent',
            'sin_THD_dB': 'thd_sin_db',
            'cos_THD_dB': 'thd_cos_db',
            'sin_SNR_dB': 'snr_sin_db',               
            'cos_SNR_dB': 'snr_cos_db',
            'sin_H1_amplitude': 'amplitude_h1_sin',
            'cos_H1_amplitude': 'amplitude_h1_cos',
            'sin_H2_amplitude': 'amplitude_h2_sin',
            'cos_H2_amplitude': 'amplitude_h2_cos',
            'sin_H3_amplitude': 'amplitude_h3_sin',
            'cos_H3_amplitude': 'amplitude_h3_cos',
            'sin_H4_amplitude': 'amplitude_h4_sin',
            'cos_H4_amplitude': 'amplitude_h4_cos',
            'sin_H5_amplitude': 'amplitude_h5_sin',
            'cos_H5_amplitude': 'amplitude_h5_cos',
            
            # Time Domain
            'sin_mean': 'sin_mean',
            'cos_mean': 'cos_mean',
            'sin_std': 'sin_std',
            'cos_std': 'cos_std',
            'sin_variance': 'sin_variance',
            'cos_variance': 'cos_variance',
            'sin_skewness': 'sin_skewness',
            'cos_skewness': 'cos_skewness',
            'sin_kurtosis': 'sin_kurtosis',
            'cos_kurtosis': 'cos_kurtosis',
            'sin_RMS': 'sin_rms',
            'cos_RMS': 'cos_rms',
            'sin_crest_factor': 'sin_crest_factor',
            'cos_crest_factor': 'cos_crest_factor',
            'sin_zero_crossing_rate': 'sin_zero_crossing_rate',
            'cos_zero_crossing_rate': 'cos_zero_crossing_rate',
            'sin_envelope_mean': 'sin_envelope_mean',
            'cos_envelope_mean': 'cos_envelope_mean',
            'sin_envelope_std': 'sin_envelope_std',
            'cos_envelope_std': 'cos_envelope_std',
            'sin_envelope_max': 'sin_envelope_max',
            'cos_envelope_max': 'cos_envelope_max',
            'sin_envelope_min': 'sin_envelope_min',
            'cos_envelope_min': 'cos_envelope_min',
            'sin_envelope_variance': 'sin_envelope_variance',
            'cos_envelope_variance': 'cos_envelope_variance',
            
            # Stability (Real data specific)
            'sin_thd_cv': 'sin_thd_cv',
            'cos_thd_cv': 'cos_thd_cv',
            'sin_rms_cv': 'sin_rms_cv',
            'cos_rms_cv': 'cos_rms_cv',
            
            # Ellipse
            'ellipse_center_x': 'ellipse_center_x',
            'ellipse_center_y': 'ellipse_center_y',
            'ellipse_rotation_angle_rad': 'ellipse_rotation_angle_rad',
            'ellipse_rotation_angle_deg': 'ellipse_rotation_deg',
            'ellipse_ellipticity': 'ellipse_ellipticity',
            'ellipse_phase_shift_rad': 'ellipse_phase_shift_rad',
            'ellipse_phase_shift_deg': 'ellipse_phase_shift_deg',
            'ellipse_area': 'ellipse_area',
            'ellipse_perimeter': 'ellipse_perimeter',
            'ellipse_fitting_quality': 'ellipse_fitting_quality',
            'ellipse_amplitude_modulation': 'ellipse_amplitude_modulation',
            'ellipse_semi_major': 'ellipse_semi_major', 
            'ellipse_semi_minor': 'ellipse_semi_minor',
            
            # Cross / Other
            'cross_correlation': 'cross_correlation',
            'amplitude_ratio': 'amplitude_ratio',
            'phase_orthogonality_error': 'phase_orthogonality_error',
            
            # Contamination / Deviation
            'comp_max_deviation_depth': 'comp_max_deviation_depth',
            'comp_max_deviation_duration_periods': 'comp_max_deviation_duration_periods',
        }

    def _find_config(self) -> str:
        candidates = [
            os.path.join(self.BASE_DIR, 'configs', 'config.yaml'),
            os.path.join(self.BASE_DIR, 'config.yaml'),
            'config.yaml',
            '../config.yaml',
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return None

    def _load_config(self, config_path: str = None) -> Dict:
        if config_path is None:
            config_path = self._find_config()
        
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                cfg = yaml.safe_load(f)
            if cfg is not None:
                print(f"[ClassicalExtractor] Loaded config: {config_path}")
                return cfg
        return {}
            
    def _generate_lut(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lut_theta = np.linspace(0, 2*np.pi, self.lut_size, endpoint=False)
        sinLut, cosLut = [], []
        for i in range(self.lut_size):
            angle = i / self.lut_size * 2 * np.pi
            sin_val = int(32767.5 * (np.sin(angle) + 1))
            cos_val = int(32767.5 * (np.cos(angle) + 1))
            sinLut.append(np.clip(sin_val, 0, 65535))
            cosLut.append(np.clip(cos_val, 0, 65535))
        return np.array(sinLut, dtype=np.uint16), np.array(cosLut, dtype=np.uint16), lut_theta
    
    def quantize_adc(self, sig_float: np.ndarray) -> np.ndarray:
        if np.any(np.abs(sig_float) > 1.0):
            sig_clipped = np.clip(sig_float, -1.0, 1.0)
            sig_adc = np.round(32767.5 * (sig_clipped + 1.0)).astype(np.int32)
        else:
            sig_adc = np.round(32767.5 * (sig_float + 1.0)).astype(np.int32)
        return np.clip(sig_adc, 0, 65535).astype(np.uint16)
    
    def adc_to_float(self, adc: np.ndarray) -> np.ndarray:
        return (adc.astype(np.float64) / 32767.5) - 1.0
    
    def generate_ideal(self):
        idx = np.mod(np.floor(self.f_sig * self.t * self.lut_size), self.lut_size).astype(int)
        return self.sin_lut[idx], self.cos_lut[idx]
            
    def print_lut_table(self, num_entries: int = 16):
        print("\n" + "="*80)
        print("LUT TABLE (Look-Up Table) for sin/cos signals")
        print("="*80)
        print(f"LUT Size: {self.lut_size} entries")
        print(f"Resolution: {2*np.pi/self.lut_size:.6f} rad ({360/self.lut_size:.3f}°)")
        print(f"Data format: 16-bit unsigned (0-65535)")
        print(f"Sampling rate: {self.fs} Hz")
        print(f"Signal frequency: {self.f_sig} Hz")
        print()

        sample_indices = np.linspace(0, self.lut_size - 1, num_entries, dtype=int)
        
        table_data = []
        for idx in sample_indices:
            angle_rad = self.lut_theta[idx]
            angle_deg = np.degrees(angle_rad)
            sin_adc = self.sin_lut[idx]
            cos_adc = self.cos_lut[idx]
            sin_float = (sin_adc / 32767.5) - 1.0
            cos_float = (cos_adc / 32767.5) - 1.0
            
            table_data.append([
                idx,
                f"{angle_deg:.1f}°",
                f"{angle_rad:.4f}",
                sin_adc,
                cos_adc,
                f"{sin_float:.4f}",
                f"{cos_float:.4f}"
            ])
        
        headers = ['Index', 'Angle (deg)', 'Angle (rad)', 'SIN ADC', 'COS ADC', 
                   'SIN float', 'COS float']
        
        print(tabulate(table_data, headers=headers, tablefmt='grid', stralign='center'))

    def print_analysis(self, signal_name: str, sin_sig: np.ndarray, cos_sig: np.ndarray) -> Tuple[Dict, Dict]:
        sin_float = self.adc_to_float(sin_sig) if sin_sig.dtype == np.uint16 else sin_sig
        cos_float = self.adc_to_float(cos_sig) if cos_sig.dtype == np.uint16 else cos_float
        
        features, spectrum_data = self.extract_all_features(sin_float, cos_float)
        
        print(f"\n{'='*60}")
        print(f"ANALYSIS: {signal_name}")
        print(f"{'='*60}")

        print("\n" + "-"*60)
        print("1. SPECTRAL ANALYSIS (Application 1)")
        print("-"*60)
        
        spectral_table = [
            ["THD", 
             f"{features['thd_sin_percent']:.3f}%", 
             f"{features['thd_cos_percent']:.3f}%",
             f"{features['thd_sin_db']:.1f} dB", 
             f"{features['thd_cos_db']:.1f} dB"],
            ["SNR", "-", "-", 
             f"{features['snr_sin_db']:.1f} dB", 
             f"{features['snr_cos_db']:.1f} dB"],
            ["SINAD", "-", "-",
             f"{features['sinad_sin_db']:.1f} dB", 
             f"{features['sinad_cos_db']:.1f} dB"],
            ["DC Level", 
             f"{features['dc_level_sin']:.4f}", 
             f"{features['dc_level_cos']:.4f}", "-", "-"],
            ["H1 Amplitude", 
             f"{features['amplitude_h1_sin']:.4f}", 
             f"{features['amplitude_h1_cos']:.4f}", 
             f"{features['amplitude_h1_sin_db']:.1f} dB", 
             f"{features['amplitude_h1_cos_db']:.1f} dB"],
        ]
        
        headers_spec = ['Parameter', 'SIN Value', 'COS Value', 'SIN (dB)', 'COS (dB)']
        print(tabulate(spectral_table, headers=headers_spec, tablefmt='grid',
                      colalign=['left', 'right', 'right', 'right', 'right']))

        print("\n" + "-"*60)
        print("2. TIME DOMAIN STATISTICS")
        print("-"*60)
        
        time_table = [
            ["Mean", f"{features['sin_mean']:.4f}", f"{features['cos_mean']:.4f}"],
            ["Std Dev", f"{features['sin_std']:.4f}", f"{features['cos_std']:.4f}"],
            ["Kurtosis", f"{features['sin_kurtosis']:.4f}", f"{features['cos_kurtosis']:.4f}"],
            ["Skewness", f"{features['sin_skewness']:.4f}", f"{features['cos_skewness']:.4f}"],
            ["RMS", f"{features['sin_rms']:.4f}", f"{features['cos_rms']:.4f}"],
            ["Crest Factor", f"{features['sin_crest_factor']:.4f}", f"{features['cos_crest_factor']:.4f}"],
        ]
        
        headers_time = ['Parameter', 'SIN Channel', 'COS Channel']
        print(tabulate(time_table, headers=headers_time, tablefmt='grid',
                      colalign=['left', 'right', 'right']))

        print("\n" + "-"*60)
        print("3. LISSAJOUS ELLIPSE PARAMETERS")
        print("-"*60)
        
        ellipse_table = [
            ["Center X (SIN offset)", f"{features['ellipse_center_x']:.4f}"],
            ["Center Y (COS offset)", f"{features['ellipse_center_y']:.4f}"],
            ["Phase Shift", f"{features['ellipse_phase_shift_deg']:.2f}°"],
            ["Rotation Angle", f"{features['ellipse_rotation_deg']:.2f}°"],
            ["Ellipticity", f"{features['ellipse_ellipticity']:.4f}"],
            ["Fitting Quality", f"{features['ellipse_fitting_quality']:.4f}"],
        ]
        
        print(tabulate(ellipse_table, headers=['Parameter', 'Value'], tablefmt='grid',
                      colalign=['left', 'right']))
        
        return features, spectrum_data

    def plot_signals(self, title: str, sin_sig: np.ndarray, cos_sig: np.ndarray,
                     features: Dict = None, spectrum_data: Dict = None, xlim: Tuple = None,
                     show: bool = True, save: bool = True, save_dir: str = None, filename: str = None) -> str:
        sin_float = self.adc_to_float(sin_sig) if sin_sig.dtype == np.uint16 else sin_sig
        cos_float = self.adc_to_float(cos_sig) if cos_sig.dtype == np.uint16 else cos_float
        
        if features is None or spectrum_data is None:
            features, spectrum_data = self.extract_all_features(sin_float, cos_float)
        
        fig, axs = plt.subplots(2, 2, figsize=(14, 10))

        if xlim is None:
            xlim = (0, 2 * (1000 / self.f_sig))

        t_ms = 1000 * self.t 
        mask = (1000*self.t >= xlim[0]) & (1000*self.t <= xlim[1])
        t_win = 1000*self.t[mask]
        sin_win = sin_float[mask]
        cos_win = cos_float[mask]

        # Time domain
        axs[0, 0].plot(t_win, sin_win, 'b-', label='SIN')
        axs[0, 0].plot(t_win, cos_win, 'r-', label='COS')
        axs[0, 0].set_title('Time Domain (float [-1, 1])')
        axs[0, 0].set_xlabel('Time, ms')
        axs[0, 0].set_ylabel('Magnitude')
        axs[0, 0].legend()
        axs[0, 0].grid(True, alpha=0.3)
        axs[0, 0].set_xlim(xlim)

        # ADC codes
        sin_adc = self.quantize_adc(sin_win)
        cos_adc = self.quantize_adc(cos_win)
        axs[0, 1].plot(t_win, sin_adc, 'b-', label='SIN')
        axs[0, 1].plot(t_win, cos_adc, 'r-', label='COS')
        axs[0, 1].set_title('Time Domain (ADC Codes)')
        axs[0, 1].set_xlabel('Time, ms')
        axs[0, 1].set_ylabel('ADC Code')
        axs[0, 1].legend()
        axs[0, 1].grid(True, alpha=0.3)
        axs[0, 1].set_xlim(xlim)

        # Lissajous
        axs[1, 0].scatter(sin_win, cos_win, s=1, c=t_win)
        
        theta_ellipse = np.linspace(0, 2*np.pi, 100)
        a = features.get('ellipse_semi_major', 1.0)
        b = features.get('ellipse_semi_minor', 1.0)
        x0 = features['ellipse_center_x']
        y0 = features['ellipse_center_y']
        phi = np.deg2rad(features.get('ellipse_rotation_deg', 0))
        
        x_ellipse = x0 + a*np.cos(theta_ellipse)*np.cos(phi) - b*np.sin(theta_ellipse)*np.sin(phi)
        y_ellipse = y0 + a*np.cos(theta_ellipse)*np.sin(phi) + b*np.sin(theta_ellipse)*np.cos(phi)
        
        axs[1, 0].plot(x_ellipse, y_ellipse, 'r-')
        axs[1, 0].plot(x0, y0, 'r+')
        axs[1, 0].set_title('Lissajous Figure with Ellipse Fit')
        axs[1, 0].set_xlabel('SIN')
        axs[1, 0].set_ylabel('COS')
        axs[1, 0].axis('equal')
        axs[1, 0].grid(True, alpha=0.3)

        # Spectrum
        axs[1, 1].set_title('Frequency Spectrum')
        axs[1, 1].set_xlabel('Frequency, Hz')
        axs[1, 1].set_ylabel('Magnitude, dB')
        axs[1, 1].grid(True, alpha=0.3)

        if spectrum_data['sin']['freq'] is not None:
            amp_sin_db = 20 * np.log10(spectrum_data['sin']['amplitude'] + 1e-10)
            axs[1, 1].plot(spectrum_data['sin']['freq'], amp_sin_db, 'b-', label='SIN')

        if spectrum_data['cos']['freq'] is not None:
            amp_cos_db = 20 * np.log10(spectrum_data['cos']['amplitude'] + 1e-10)
            axs[1, 1].plot(spectrum_data['cos']['freq'], amp_cos_db, 'r-', label='COS')
        
        axs[1, 1].set_xlim(0, min(15000, self.f_sig * 6))
        axs[1, 1].legend()
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()

        saved_path = ""
        if save:
            if save_dir is None:
                output_cfg = self.config.get('output', {})
                plots_base = output_cfg.get('plots_dir', 'outputs/plots')
                source_dir = 'synthetic' if self.source == 'synthetic' else 'real'
                save_dir = os.path.join(plots_base, source_dir)

            if not os.path.isabs(save_dir):
                full_save_dir = os.path.join(self.BASE_DIR, save_dir)
            else:
                full_save_dir = save_dir
            os.makedirs(full_save_dir, exist_ok=True)

            if filename is None:
                safe_title = title.replace('/', '_').replace('\\', '_').replace(':', '_')
                safe_title = safe_title.replace(' ', '_').replace('(', '').replace(')', '')
                filename = f"{safe_title}.png"

            saved_path = os.path.join(full_save_dir, filename)
            plt.savefig(saved_path)
        
        if show:
            plt.show()

        plt.close(fig)
        return saved_path

    def calculate_THD(self, buffer: np.ndarray, freq: float, fs: float = None, max_harmonic: int = None) -> Tuple:
        if fs is None:
            fs = self.fs
        if max_harmonic is None:
            max_harmonic = self.max_harmonic

        period_samples = fs / freq
        n_periods = max(1, round(len(buffer) / period_samples))
        n_sync = int(n_periods * period_samples)
        sig = buffer[:n_sync]  
        
        win = windows.hann(n_sync)
        sig_win = sig * win
        win_sum = np.sum(win)
        
        Y = np.fft.rfft(sig_win)
        freq_axis = np.fft.rfftfreq(n_sync, 1/fs)

        full_spectrum = 2.0 * np.abs(Y) / win_sum

        k1 = int(round(freq * n_sync / fs))
        if k1 < 1 or k1 >= len(Y): return 0.0, {}, freq_axis, full_spectrum

        A1 = 2.0 * np.abs(Y[k1]) / win_sum

        harmonic_info = {}
        harmonic_info['fundamental'] = {
            'amplitude': A1,
            'frequency': freq_axis[k1],
            'bin': k1,
            'amplitude_db': 20 * np.log10(A1) if A1 > 0 else -np.inf
        }
            
        harm_amps = []
        for k in range(2, max_harmonic + 1):
            idx = k1 * k
            if idx < len(Y):
                amp = 2.0 * np.abs(Y[idx]) / win_sum
                harm_amps.append(amp)
                harmonic_info[f'h{k}'] = {
                    'amplitude': amp,
                    'frequency': freq_axis[idx],
                    'bin': idx,
                    'relative_db': 20 * np.log10(amp/A1) if A1 > 0 else -np.inf,
                    'amplitude_db': 20 * np.log10(amp) if amp > 0 else -np.inf
                }
            else:
                harm_amps.append(0.0)
                harmonic_info[f'h{k}'] = {'amplitude': 0.0, 'frequency': 0.0, 'bin': 0, 'relative_db': -np.inf, 'amplitude_db': -np.inf}

        thd_percent = (np.sqrt(np.sum(np.square(harm_amps))) / A1) * 100.0 if A1 > 0 else 0.0

        total_power = np.sum(np.abs(Y)**2)
        signal_power = np.abs(Y[k1])**2
        noise_power = total_power - signal_power

        harmonic_info['THD_percent'] = thd_percent
        harmonic_info['THD_db'] = 20 * np.log10(thd_percent/100) if thd_percent > 0 else -np.inf
        harmonic_info['SNR_db'] = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else np.inf
        harmonic_info['SINAD_db'] = -20 * np.log10(thd_percent/100) if thd_percent > 0 else np.inf
        harmonic_info['DC_level'] = np.mean(sig) 

        return thd_percent, harmonic_info, freq_axis, full_spectrum

    def extract_spectral_features(self, sin_float: np.ndarray, cos_float: np.ndarray) -> Dict:
        thd_sin, harm_sin, _, _ = self.calculate_THD(sin_float, self.f_sig, self.fs)
        thd_cos, harm_cos, _, _ = self.calculate_THD(cos_float, self.f_sig, self.fs)
        
        features = {
            'thd_sin_percent': thd_sin,
            'thd_cos_percent': thd_cos,
            'thd_sin_db': harm_sin['THD_db'],
            'thd_cos_db': harm_cos['THD_db'],
            'snr_sin_db': harm_sin['SNR_db'],
            'snr_cos_db': harm_cos['SNR_db'],
            'sinad_sin_db': harm_sin['SINAD_db'],
            'sinad_cos_db': harm_cos['SINAD_db'],
            'dc_level_sin': harm_sin['DC_level'],
            'dc_level_cos': harm_cos['DC_level'],
            'amplitude_h1_sin': harm_sin['fundamental']['amplitude'],
            'amplitude_h1_cos': harm_cos['fundamental']['amplitude'],
            'amplitude_h1_sin_db': harm_sin['fundamental']['amplitude_db'],
            'amplitude_h1_cos_db': harm_cos['fundamental']['amplitude_db'],
        }
        
        for k in range(2, self.max_harmonic + 1):
            features[f'amplitude_h{k}_sin'] = harm_sin[f'h{k}']['amplitude']
            features[f'amplitude_h{k}_cos'] = harm_cos[f'h{k}']['amplitude']
            features[f'amplitude_h{k}_sin_db'] = harm_sin[f'h{k}']['amplitude_db']
            features[f'amplitude_h{k}_cos_db'] = harm_cos[f'h{k}']['amplitude_db']
        
        return features

    def extract_time_domain_features(self, sin_float: np.ndarray, cos_float: np.ndarray) -> Dict:
        features = {}

        features['sin_mean'] = np.mean(sin_float)
        features['sin_std'] = np.std(sin_float)
        features['sin_variance'] = np.var(sin_float)
        features['sin_kurtosis'] = kurtosis(sin_float)
        features['sin_skewness'] = skew(sin_float)
        features['sin_rms'] = np.sqrt(np.mean(sin_float**2))
        features['sin_peak_to_peak'] = np.max(sin_float) - np.min(sin_float)
        features['sin_median'] = np.median(sin_float)
        features['sin_mad'] = np.median(np.abs(sin_float - np.median(sin_float)))

        features['cos_mean'] = np.mean(cos_float)
        features['cos_std'] = np.std(cos_float)
        features['cos_variance'] = np.var(cos_float)
        features['cos_kurtosis'] = kurtosis(cos_float)
        features['cos_skewness'] = skew(cos_float)
        features['cos_rms'] = np.sqrt(np.mean(cos_float**2))
        features['cos_peak_to_peak'] = np.max(cos_float) - np.min(cos_float)
        features['cos_median'] = np.median(cos_float)
        features['cos_mad'] = np.median(np.abs(cos_float - np.median(cos_float)))

        sin_envelope = np.abs(hilbert(sin_float))
        cos_envelope = np.abs(hilbert(cos_float))
 
        features['sin_crest_factor'] = (np.max(sin_envelope) / features['sin_rms'] if features['sin_rms'] > 0 else 0)
        features['cos_crest_factor'] = (np.max(cos_envelope) / features['cos_rms'] if features['cos_rms'] > 0 else 0)

        features['sin_envelope_mean'] = np.mean(sin_envelope)
        features['cos_envelope_mean'] = np.mean(cos_envelope)
        features['sin_envelope_std'] = np.std(sin_envelope)
        features['cos_envelope_std'] = np.std(cos_envelope)
        features['sin_envelope_max'] = np.max(sin_envelope)
        features['cos_envelope_max'] = np.max(cos_envelope)
        features['sin_envelope_min'] = np.min(sin_envelope)
        features['cos_envelope_min'] = np.min(cos_envelope)
        features['sin_envelope_variance'] = np.var(sin_envelope)
        features['cos_envelope_variance'] = np.var(cos_envelope)

        features['sin_modulation_index'] = (features['sin_envelope_std'] / features['sin_envelope_mean'] if features['sin_envelope_mean'] > 0 else 0)
        features['cos_modulation_index'] = (features['cos_envelope_std'] / features['cos_envelope_mean'] if features['cos_envelope_mean'] > 0 else 0)

        features['cross_correlation'] = np.corrcoef(sin_float, cos_float)[0, 1]
        features['amplitude_ratio'] = (features['sin_rms'] / features['cos_rms'] if features['cos_rms'] > 0 else 0)
        features['dot_product'] = np.mean(sin_float * cos_float)
        features['sin_zero_crossing_rate'] = np.sum(np.diff(np.signbit(sin_float))) / len(sin_float)
        features['cos_zero_crossing_rate'] = np.sum(np.diff(np.signbit(cos_float))) / len(cos_float)
        
        return features
    
    def fit_ellipse_lissajous(self, sin_float: np.ndarray, cos_float: np.ndarray) -> Dict:
        x = sin_float
        y = cos_float

        x0 = np.mean(x)
        y0 = np.mean(y)
        x_c = x - x0
        y_c = y - y0

        cov_xx = np.mean(x_c**2)
        cov_yy = np.mean(y_c**2)
        cov_xy = np.mean(x_c * y_c)
        
        M = np.array([[cov_xx, cov_xy], [cov_xy, cov_yy]])
        eigenvalues, eigenvectors = np.linalg.eigh(M)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
    
        a = np.sqrt(2 * max(eigenvalues[0], 1e-10))
        b = np.sqrt(2 * max(eigenvalues[1], 1e-10))

        theta = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
        ellipticity = b / a if a > b else a / b
        phase_shift = np.arcsin(np.clip(ellipticity, -1.0, 1.0))

        distances = np.sqrt(x_c**2 + y_c**2)
        ideal_radius = (a + b) / 2
        residuals = distances - ideal_radius
        rms_residual = np.sqrt(np.mean(residuals**2))
        
        return {
            'ellipse_center_x': x0,
            'ellipse_center_y': y0,
            'ellipse_semi_major': a,
            'ellipse_semi_minor': b,
            'ellipse_rotation_angle_rad': theta,
            'ellipse_rotation_deg': np.degrees(theta),
            'ellipse_phase_shift_rad': phase_shift,
            'ellipse_phase_shift_deg': np.degrees(phase_shift),
            'ellipse_ellipticity': ellipticity,
            'ellipse_area': np.pi * a * b,
            'ellipse_perimeter': np.pi * (3*(a+b) - np.sqrt((3*a+b)*(a+3*b))), 
            'ellipse_rms_residual': rms_residual,
            'ellipse_fitting_quality': 1.0 / (1.0 + rms_residual),
            'ellipse_amplitude_modulation': float(np.std(np.sqrt(x_c**2 + y_c**2)))
        }

    def extract_all_features(self, sin_float: np.ndarray, cos_float: np.ndarray) -> Tuple[Dict, Dict]:
        if len(sin_float) != len(cos_float):
            raise ValueError("SIN and COS signals must have same length")
        if len(sin_float) < self.fs / self.f_sig:
            raise ValueError(f"Signal too short. Need at least {self.fs/self.f_sig} samples")

        spectral_features = self.extract_spectral_features(sin_float, cos_float)
        time_features = self.extract_time_domain_features(sin_float, cos_float)
        ellipse_features = self.fit_ellipse_lissajous(sin_float, cos_float)

        all_features = {**spectral_features, **time_features, **ellipse_features}

        if not self.feature_names:
            self.feature_names = list(all_features.keys())

        _, harm_sin, freq_sin, spec_sin = self.calculate_THD(sin_float, self.f_sig, self.fs)
        _, harm_cos, freq_cos, spec_cos = self.calculate_THD(cos_float, self.f_sig, self.fs)
        
        spectrum_data = {
            'sin': {'freq': freq_sin, 'amplitude': spec_sin, 'harmonics': harm_sin},
            'cos': {'freq': freq_cos, 'amplitude': spec_cos, 'harmonics': harm_cos}
        }
        
        return all_features, spectrum_data

    def extract_feature_vector(self, sin_float: np.ndarray, cos_float: np.ndarray) -> np.ndarray:
        features_dict, _ = self.extract_all_features(sin_float, cos_float)
        if not self.feature_names:
            self.feature_names = list(features_dict.keys())
        return np.array([features_dict[name] for name in self.feature_names])
    
    def get_feature_names(self) -> List[str]:
        if not self.feature_names:
            raise ValueError("No features extracted yet. Call extract_all_features() first.")
        return self.feature_names
    
    def get_num_features(self) -> int:
        return len(self.feature_names)

    def load_data_by_source(self) -> Tuple[List, np.ndarray, List]:
        if self.source == 'real':
            return [], np.array([]), []
        
        source = self.source
        signals, labels, filenames = [], [], []
        
        if source == 'synthetic':
            data_dir = 'data/synthetic/raw'
            labels_file = os.path.join(self.BASE_DIR, 'data', 'synthetic', 'labels', 'labels.csv')
            if not os.path.exists(data_dir):
                raise FileNotFoundError(f"Synthetic data not found: {data_dir}.")
            
            label_map = {}
            if os.path.exists(labels_file):
                try:
                    labels_df = pd.read_csv(labels_file, sep=';')
                    label_map = dict(zip(labels_df['signal_id'], labels_df['class_label']))
                except Exception:
                    pass

            for fname in sorted(os.listdir(data_dir)):
                if fname.endswith('.npz'):
                    data = np.load(os.path.join(data_dir, fname), allow_pickle=True)
                    signals.append((data['sin_float'], data['cos_float']))
                    sid = fname.replace('.npz', '')
                    labels.append(label_map.get(sid, fname.split('_')[0]))
                    filenames.append(fname)
        else:
            raise ValueError(f"Unknown data source: {source}")

        return signals, np.array(labels), filenames

    def build_feature_matrix(self) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        if self.source == 'real':
            real_cfg = self.config.get('data', {}).get('real', {})
            processed_dir = real_cfg.get('processed_dir', 'data/real/processed')
            features_file = real_cfg.get('features_file', 'real_features_auto_labeled.csv')
            csv_path = os.path.join(processed_dir, features_file)
            
            if not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"Real features file not found: {csv_path}. "
                    "Please run the real data extraction pipeline first."
                )
            
            print(f"[ClassicalExtractor] Loading pre-extracted real features from: {csv_path}")
            df = pd.read_csv(csv_path, sep=';')

            df.rename(columns=self.real_to_synthetic_feature_map, inplace=True)

            expected_features = [
                'thd_sin_percent', 'thd_cos_percent', 'thd_sin_db', 'thd_cos_db',
                'snr_sin_db', 'snr_cos_db', 'sinad_sin_db', 'sinad_cos_db',
                'dc_level_sin', 'dc_level_cos',
                'amplitude_h1_sin', 'amplitude_h1_cos', 'amplitude_h1_sin_db', 'amplitude_h1_cos_db',
                'amplitude_h2_sin', 'amplitude_h2_cos', 'amplitude_h2_sin_db', 'amplitude_h2_cos_db',
                'amplitude_h3_sin', 'amplitude_h3_cos', 'amplitude_h3_sin_db', 'amplitude_h3_cos_db',
                'amplitude_h4_sin', 'amplitude_h4_cos', 'amplitude_h4_sin_db', 'amplitude_h4_cos_db',
                'amplitude_h5_sin', 'amplitude_h5_cos', 'amplitude_h5_sin_db', 'amplitude_h5_cos_db',
                'sin_mean', 'cos_mean', 'sin_std', 'cos_std', 'sin_variance', 'cos_variance',
                'sin_kurtosis', 'cos_kurtosis', 'sin_skewness', 'cos_skewness',
                'sin_rms', 'cos_rms', 'sin_peak_to_peak', 'cos_peak_to_peak',
                'sin_median', 'cos_median', 'sin_mad', 'cos_mad',
                'sin_crest_factor', 'cos_crest_factor',
                'sin_envelope_mean', 'cos_envelope_mean', 'sin_envelope_std', 'cos_envelope_std',
                'sin_envelope_max', 'cos_envelope_max', 'sin_envelope_min', 'cos_envelope_min',
                'sin_envelope_variance', 'cos_envelope_variance',
                'sin_modulation_index', 'cos_modulation_index',
                'cross_correlation', 'amplitude_ratio', 'dot_product',
                'sin_zero_crossing_rate', 'cos_zero_crossing_rate',
                'ellipse_center_x', 'ellipse_center_y', 'ellipse_semi_major', 'ellipse_semi_minor',
                'ellipse_rotation_angle_rad', 'ellipse_rotation_deg',
                'ellipse_phase_shift_rad', 'ellipse_phase_shift_deg',
                'ellipse_ellipticity', 'ellipse_area', 'ellipse_perimeter',
                'ellipse_rms_residual', 'ellipse_fitting_quality', 'ellipse_amplitude_modulation',
                'sin_thd_cv', 'cos_thd_cv', 'sin_rms_cv', 'cos_rms_cv',
                'phase_orthogonality_error',
                'comp_max_deviation_depth', 'comp_max_deviation_duration_periods'
            ]
            
            for col in expected_features:
                if col not in df.columns:
                    df[col] = 0.0
                    
            df = df.replace([np.inf, -np.inf], np.nan)
            df = df.fillna(0.0)

            feature_cols = [col for col in expected_features if col in df.columns]
            self.feature_names = feature_cols
            X = df[feature_cols].values

            y = df['class_label'].values

            meta_cols = ['archive', 'class_label', 'episode', 'part']
            existing_meta = [c for c in meta_cols if c in df.columns]
            other_cols = [c for c in df.columns if c not in meta_cols]
            df = df[existing_meta + other_cols]
  
            if self.normalize:
                scaler = StandardScaler() if self.norm_method == 'standard' else MinMaxScaler()
                df[feature_cols] = scaler.fit_transform(X)
                X = df[feature_cols].values
            
            return X, y, df

        else:
            signals, y, fnames = self.load_data_by_source()
            
            print(f"[ClassicalExtractor] Extracting features from {len(signals)} signals...")
            X_list = [self.extract_feature_vector(s, c) for s, c in signals]

            X = np.array(X_list)
            df = pd.DataFrame(X, columns=self.get_feature_names())
            df.insert(0, 'filename', fnames)
            df.insert(1, 'class_label', y)

            if self.normalize:
                scaler = StandardScaler() if self.norm_method == 'standard' else MinMaxScaler()
                X = scaler.fit_transform(X)
            
            return X, y, df
    
    def process_and_save(self, output_dir: str = None) -> pd.DataFrame:
        X, y, df = self.build_feature_matrix()

        if output_dir is None:
            if self.source == 'synthetic':
                output_dir = 'data/synthetic/processed'
            else:
                output_dir = self.config.get('data', {}).get('real', {}).get('processed_dir', 'data/real/processed')
        
        os.makedirs(output_dir, exist_ok=True)

        df_raw = df.copy()
    
        if self.normalize:
            # Получаем список признаков (все числовые колонки кроме class_label и filename)
            feature_cols = [c for c in df.columns if c not in ['class_label', 'filename', 'archive', 'episode', 'part']]
 
            scaler = StandardScaler() if self.norm_method == 'standard' else MinMaxScaler()
            X_scaled = scaler.fit_transform(df[feature_cols])
  
            X_raw = scaler.inverse_transform(X_scaled)
 
            df_raw[feature_cols] = X_raw

        raw_output_path = os.path.join(output_dir, 'classical_features_raw.csv')
        df_raw.to_csv(raw_output_path, index=False, float_format='%.6f', sep=';')
        
        scaled_output_path = os.path.join(output_dir, 'classical_features.csv')
        df.to_csv(scaled_output_path, index=False, float_format='%.6f', sep=';')
        
        return df

    def run_pipeline(self, show_lut: bool = None, show_analysis: bool = None, 
                     show_plots: bool = None, save_plots: bool = True, 
                     n_plots: int = None, plot_n: int = 100) -> pd.DataFrame:
        if show_lut is None: show_lut = self.show_lut
        if show_analysis is None: show_analysis = self.show_analysis
        if show_plots is None: show_plots = self.show_plots

        if show_lut:
            self.print_lut_table()

        signals, y, fnames = self.load_data_by_source()

        if show_analysis and len(signals) > 0:
            n_show = min(3, len(signals))
            for i in range(n_show):
                self.print_analysis(fnames[i], signals[i][0], signals[i][1])
                
        if (save_plots or show_plots) and len(signals) > 0:
            n_plots = len(signals) if n_plots is None else min(n_plots, len(signals))
            plot_indices = list(range(0, n_plots, plot_n))
            print(f"[ClassicalExtractor] Generating plots ({len(plot_indices)} signals)...")

            output_cfg = self.config.get('output', {})
            plots_base = output_cfg.get('plots_dir', 'outputs/plots')
            source_dir = 'synthetic' if self.source == 'synthetic' else 'real'

            for i in plot_indices:
                if i >= len(signals): break
                class_dir = f"class_{y[i]}"
                save_dir = os.path.join(plots_base, source_dir, class_dir)
                features, spectrum_data = self.extract_all_features(signals[i][0], signals[i][1])
                base_name = os.path.splitext(fnames[i])[0]
                
                self.plot_signals(
                    title=f"{fnames[i]} (Class: {y[i]})",
                    sin_sig=signals[i][0],
                    cos_sig=signals[i][1],
                    features=features,
                    spectrum_data=spectrum_data,
                    show=show_plots,
                    save=save_plots,
                    save_dir=save_dir,
                    filename=f"{base_name}.png"
                )

        X, y, df = self.build_feature_matrix()

        output_dir = os.path.join(self.BASE_DIR, 'data', 'synthetic', 'processed') if self.source == 'synthetic' else os.path.join(self.BASE_DIR, 'data', 'real', 'processed')
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, 'classical_features.csv')
        df.to_csv(output_path, index=False, float_format='%.6f', sep=';')
        print(f"\nFeatures saved to: {os.path.relpath(output_path, self.BASE_DIR)}")
        
        return df


def normalize_features(df: pd.DataFrame, feature_cols: List[str] = None, method: str = 'standard') -> pd.DataFrame:
    df_norm = df.copy()
    if feature_cols is None:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = ['n_samples', 'class_label', 'defect_type', 'label']
        feature_cols = [c for c in feature_cols if c not in exclude]
    
    scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
    df_norm[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df_norm

def filter_features_by_variance(df: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
    feature_cols = df.select_dtypes(include=[np.number]).columns
    variances = df[feature_cols].var()
    low_var_features = variances[variances < threshold].index.tolist()
    
    if low_var_features:
        print(f"Removing {len(low_var_features)} low-variance features")
        df_filtered = df.drop(columns=low_var_features)
        return df_filtered
    return df_filtered

if __name__ == "__main__":
    extractor = ClassicalFeatureExtractor()
    df = extractor.run_pipeline(
        show_lut=False,       
        show_analysis=False,  
        show_plots=False,  
        save_plots=True,   
        n_plots=None,
        plot_n=100          
    )

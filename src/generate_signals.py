# src/generate_signals.py

import numpy as np
import os
import yaml
import json
from datetime import datetime
from typing import Dict, Tuple
import pandas as pd


class SignalGenerator:

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def __init__(self, config_path: str = None):
        if config_path is None:
            config_path = self._find_config()
        self.config = self._load_config(config_path)
        self._apply_config()

    def _find_config(self) -> str:
        candidates = [
            os.path.join(self.BASE_DIR, 'configs', 'config.yaml'),
            os.path.join(self.BASE_DIR, 'config.yaml'),
            'config.yaml',
            '../config.yaml',
        ]
        
        for path in candidates:
            if os.path.exists(path):
                print(f"Found config: {path}")
                return path
    
        print("No config.yaml found in any location.")
        return 'config.yaml'  

    def _load_config(self, path: str) -> Dict:
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            if config is not None:
                print(f"Loaded configuration from: {path}")
                return config

    def _apply_config(self):
        sig = self.config.get('signal', {})
        self.fs = sig.get('fs', 200000)
        self.f_sig = sig.get('f_sig', 2000)
        self.duration = sig.get('duration', 0.02)
        self.lut_size = sig.get('lut_size', 4096)

        data_cfg = self.config.get('data', {})
        synth = data_cfg.get('synthetic', {})
        self.n_signals_per_class = synth.get('n_signals_per_class', 200)
        self.random_seed = synth.get('random_seed', 42)

        self.data_dir = 'data/synthetic'
        self.raw_dir = os.path.join(self.data_dir, 'raw')
        self.labels_dir = os.path.join(self.data_dir, 'labels')
        
        for d in [self.data_dir, self.raw_dir, self.labels_dir]:
            os.makedirs(d, exist_ok=True)
        
        np.random.seed(self.random_seed)
        
        self.n_samples = int(self.fs * self.duration)
        self.t = np.arange(self.n_samples) / self.fs
        self.phase = 2 * np.pi * self.f_sig * self.t
        
        self.sin_lut, self.cos_lut = self._generate_lut()
        
    def _generate_lut(self) -> Tuple[np.ndarray, np.ndarray]:
        sinLut, cosLut = [], []
        for i in range(self.lut_size):
            angle = i / self.lut_size * 2 * np.pi
            sin_val = int(32767.5 * (np.sin(angle) + 1))
            cos_val = int(32767.5 * (np.cos(angle) + 1))
            sinLut.append(np.clip(sin_val, 0, 65535))
            cosLut.append(np.clip(cos_val, 0, 65535))
        return np.array(sinLut, dtype=np.uint16), np.array(cosLut, dtype=np.uint16)
    
    def quantize_adc(self, sig_float: np.ndarray) -> np.ndarray:
        max_val = np.max(np.abs(sig_float))
        if max_val > 0.99:
            sig_float = sig_float * (0.99 / max_val)
        sig_adc = np.round(32767.5 * (sig_float + 1.0)).astype(np.int32)
        return np.clip(sig_adc, 0, 65535).astype(np.uint16)
    
    def adc_to_float(self, adc: np.ndarray) -> np.ndarray:
        return (adc.astype(np.float64) / 32767.5) - 1.0
    
    def generate_ideal(self):
        idx = np.mod(np.floor(self.f_sig * self.t * self.lut_size), self.lut_size).astype(int)
        return self.sin_lut[idx], self.cos_lut[idx]
    
    def apply_environmental_noise(self, sin_sig, cos_sig, noise_std=0.02):
        norm_s = self.adc_to_float(sin_sig)
        norm_c = self.adc_to_float(cos_sig)
        noise_s = np.random.normal(0, noise_std, len(self.t))
        noise_c = np.random.normal(0, noise_std, len(self.t))
        return self.quantize_adc(norm_s + noise_s), self.quantize_adc(norm_c + noise_c)

    def apply_defect_contamination(self, sin_sig, cos_sig, h2_amp=0.03, h3_amp=0.015, random_phase=True):
        sin_norm = self.adc_to_float(sin_sig)
        cos_norm  = self.adc_to_float(cos_sig)

        amp_coupling = np.random.uniform(0.0, 1.0)
        amp_sin = 1.0 - 0.4 * amp_coupling  
        amp_cos = 0.6 + 0.4 * amp_coupling  

        s_base = sin_norm * amp_sin
        c_base = cos_norm * amp_cos

        sin_2phi = 2 * sin_norm * cos_norm
        cos_2phi = cos_norm**2 - sin_norm**2

        sin_3phi = 3 * sin_norm - 4 * sin_norm**3
        cos_3phi = 4 * cos_norm**3 - 3 * cos_norm

        if random_phase:
            phi2 = np.random.uniform(0, 2*np.pi)
            phi3 = np.random.uniform(0, 2*np.pi)
            h2_sin = h2_amp * (sin_2phi * np.cos(phi2) + cos_2phi * np.sin(phi2))
            h2_cos = h2_amp * (cos_2phi * np.cos(phi2) - sin_2phi * np.sin(phi2))
            
            h3_sin = h3_amp * (sin_3phi * np.cos(phi3) + cos_3phi * np.sin(phi3))
            h3_cos = h3_amp * (cos_3phi * np.cos(phi3) - sin_3phi * np.sin(phi3))
        else:
            h2_sin = h2_amp * sin_2phi
            h2_cos = h2_amp * cos_2phi
            h3_sin = h3_amp * sin_3phi
            h3_cos = h3_amp * cos_3phi
 
        s_contaminated = s_base + h2_sin + h3_sin
        c_contaminated = c_base + h2_cos + h3_cos

        max_val = max(np.max(np.abs(s_contaminated)), np.max(np.abs(c_contaminated)))
        if max_val > 1.0:
            scale = 1.0 / max_val
            s_contaminated *= scale
            c_contaminated *= scale

        return self.quantize_adc(s_contaminated), self.quantize_adc(c_contaminated)

    def apply_defect_amplitude_loss(self, sin_sig, cos_sig, drop_ratio=0.65, asymmetry=0.0):
        norm_s, norm_c = self.adc_to_float(sin_sig), self.adc_to_float(cos_sig)
        sin_drop = np.clip(drop_ratio + asymmetry, 0.1, 1.0)
        cos_drop = np.clip(drop_ratio - asymmetry, 0.1, 1.0)
        return self.quantize_adc(norm_s * sin_drop), self.quantize_adc(norm_c * cos_drop)

    def apply_defect_noise(self, sin_sig, cos_sig, noise_std=0.04):
        norm_s, norm_c = self.adc_to_float(sin_sig), self.adc_to_float(cos_sig)
        noise_s = np.random.normal(0, noise_std, len(self.t))
        noise_c = np.random.normal(0, noise_std, len(self.t))
        return self.quantize_adc(norm_s + noise_s), self.quantize_adc(norm_c + noise_c)

    def apply_defect_phase_imbalance(self, sin_sig, cos_sig, phase_shift_deg=18, ds=0.12, dc=0.10):
        norm_s = self.adc_to_float(sin_sig)
        norm_c = self.adc_to_float(cos_sig)
        phi_rad = np.deg2rad(phase_shift_deg)
        c_shifted = norm_c * np.cos(phi_rad) - norm_s * np.sin(phi_rad)
        s_with_dc = norm_s + ds
        c_with_dc = c_shifted + dc
        return self.quantize_adc(s_with_dc), self.quantize_adc(c_with_dc)
    
    def apply_defect_duty_cycle_skewness(self, sin_sig, cos_sig, skewness_deg=2.5):
        delta = np.deg2rad(skewness_deg)
        skewed_phase_sin = self.phase + delta * np.cos(self.phase)
        skewed_phase_cos = self.phase + delta * np.sin(self.phase)
        s_skewed = np.sin(skewed_phase_sin)
        c_skewed = np.cos(skewed_phase_cos)
        return self.quantize_adc(s_skewed), self.quantize_adc(c_skewed)

    def generate_dataset(self):
        print("\n" + "="*100)
        print("SYNTHETIC DATA COLLECTION AND LABELING")
        print("="*100)

        sin_ideal, cos_ideal = self.generate_ideal()
        labels = []
        counter = 0

        print("\n[Class 0] Ideal signal...")
        for i in range(self.n_signals_per_class * 6):
            skew = np.random.uniform(0, 5.0)
            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            env_noise_std = np.random.uniform(0.005, 0.012)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)
            self._save_signal(counter, "ideal", 0, {"variation": i}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 0, 'has_defect': False, 'skewness_deg': skew})
            counter += 1

        print("[Class 1] Generating contamination signals...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a = np.random.uniform(0.03, 0.07)
            h3a = np.random.uniform(0.02, 0.06)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, random_phase=True)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            self._save_signal(counter, "defect1_contamination", 1,
                            {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'skewness_deg': skew}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 1, 'has_defect': True,
                        'h2_amplitude': h2a, 'h3_amplitude': h3a, 'skewness_deg': skew})
            counter += 1

        print("[Class 2] Generating amplitude loss signals...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            drop = np.random.uniform(0.65, 0.85)
            asym = np.random.uniform(-0.10, 0.10)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            self._save_signal(counter, "defect2_amplitude_loss", 2,
                            {'drop_ratio': drop, 'asymmetry': asym, 'skewness_deg': skew}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 2,
                        'drop_ratio': drop, 'asymmetry': asym, 'skewness_deg': skew})
            counter += 1

        print("[Class 3] Generating noise signals...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            std = np.random.uniform(0.02, 0.04)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_noise( sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            self._save_signal(counter, "defect3_noise", 3, {'noise_std': std, 'skewness_deg': skew}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 3, 'has_defect': True, 
                        'noise_std': std, 'skewness_deg': skew})
            counter += 1

        print("[Class 4] Generating phase imbalance signals...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            phase_shift = np.random.uniform(25.0, 50.0)
            ds = np.random.uniform(0.10, 0.15)
            dc = np.random.uniform(0.10, 0.15)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            self._save_signal(counter, "defect4_phase_imbalance", 4,
                            {'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 4, 'has_defect': True, 
                           'skewness_deg': skew, 'dc_offset_sin': ds, 'dc_offset_cos': dc})
            counter += 1

        print("[Class 5] Contamination (1) + Amplitude loss (2)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.05), np.random.uniform(0.03, 0.06)
            drop, asym = np.random.uniform(0.70, 0.85), np.random.uniform(-0.08, 0.08)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 'asymmetry': asym, 'skewness_deg': skew}
            self._save_signal(counter, "defect5_contamination_amplitude", 5, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 5, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+amplitude_loss', 'defect_combination': '1+2'})
            counter += 1

        print("[Class 6] Contamination (1) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.05), np.random.uniform(0.03, 0.06)
            std = np.random.uniform(0.03, 0.05)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'noise_std': std, 'skewness_deg': skew}
            self._save_signal(counter, "defect6_contamination_noise", 6, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 6, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+noise', 'defect_combination': '1+3'})
            counter += 1

        print("[Class 7] Contamination (1) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.05), np.random.uniform(0.03, 0.06)
            phase_shift = np.random.uniform(15.0, 40.0)
            ds, dc = np.random.uniform(0.15, 0.30), np.random.uniform(0.15, 0.30)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect7_contamination_phase", 7, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 7, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+phase_imbalance', 'defect_combination': '1+4'})
            counter += 1

        print("[Class 8] Amplitude loss (2) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            drop, asym = np.random.uniform(0.70, 0.85), np.random.uniform(-0.08, 0.08)
            std = np.random.uniform(0.03, 0.05)
            
            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'drop_ratio': drop, 'asymmetry': asym, 'noise_std': std, 'skewness_deg': skew}
            self._save_signal(counter, "defect8_amplitude_noise", 8, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 8, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'amplitude_loss+noise', 'defect_combination': '2+3'})
            counter += 1

        print("[Class 9] Amplitude loss (2) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            drop, asym = np.random.uniform(0.70, 0.85), np.random.uniform(-0.08, 0.08)
            phase_shift = np.random.uniform(15.0, 40.0)
            ds, dc = np.random.uniform(0.08, 0.18), np.random.uniform(0.08, 0.18)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'drop_ratio': drop, 'asymmetry': asym, 'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect9_amplitude_phase", 9, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 9, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'amplitude_loss+phase_imbalance', 'defect_combination': '2+4'})
            counter += 1

        print("[Class 10] Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            std = np.random.uniform(0.03, 0.05)
            phase_shift = np.random.uniform(35.0, 60.0)
            ds, dc = np.random.uniform(0.08, 0.18), np.random.uniform(0.08, 0.18)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'noise_std': std, 'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect10_noise_phase", 10, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 10, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'noise+phase_imbalance', 'defect_combination': '3+4'})
            counter += 1

        print("[Class 11] Contamination (1) + Amplitude loss (2) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.06), np.random.uniform(0.03, 0.05)
            drop, asym = np.random.uniform(0.75, 0.88), np.random.uniform(-0.05, 0.05)
            std = np.random.uniform(0.025, 0.04)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 
                    'asymmetry': asym, 'noise_std': std, 'skewness_deg': skew}
            self._save_signal(counter, "defect11_contamination_amplitude_noise", 11, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 11, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+amplitude_loss+noise', 'defect_combination': '1+2+3'})
            counter += 1

        print("[Class 12] Contamination (1) + Amplitude loss (2) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.04), np.random.uniform(0.01, 0.025)
            drop, asym = np.random.uniform(0.75, 0.88), np.random.uniform(-0.05, 0.05)
            phase_shift = np.random.uniform(6.0, 24.0)
            ds, dc = np.random.uniform(0.06, 0.14), np.random.uniform(0.06, 0.14)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            env_noise_std = np.random.uniform(0.010, 0.025)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 
                    'asymmetry': asym, 'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect12_contamination_amplitude_phase", 12, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 12, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+amplitude_loss+phase', 'defect_combination': '1+2+4'})
            counter += 1

        print("[Class 13] Contamination (1) + Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            h2a, h3a = np.random.uniform(0.02, 0.04), np.random.uniform(0.01, 0.025)
            std = np.random.uniform(0.025, 0.04)
            phase_shift = np.random.uniform(6.0, 24.0)
            ds, dc = np.random.uniform(0.06, 0.14), np.random.uniform(0.06, 0.14)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_sig, cos_sig, h2a, h3a, True)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'noise_std': std, 
                      'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect13_contamination_noise_phase", 13, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 13, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'contamination+noise+phase', 'defect_combination': '1+3+4'})
            counter += 1

        print("[Class 14] Amplitude loss (2) + Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            skew = np.random.uniform(0, 5.0)
            drop, asym = np.random.uniform(0.75, 0.88), np.random.uniform(-0.05, 0.05)
            std = np.random.uniform(0.025, 0.04)
            phase_shift = np.random.uniform(6.0, 24.0)
            ds, dc = np.random.uniform(0.06, 0.14), np.random.uniform(0.06, 0.14)

            sin_sig, cos_sig = self.apply_defect_duty_cycle_skewness(sin_ideal, cos_ideal, skewness_deg=skew)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_sig, cos_sig, phase_shift_deg=phase_shift, ds=ds, dc=dc)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_sig, cos_sig, drop, asym)
            sin_sig, cos_sig = self.apply_defect_noise(sin_sig, cos_sig, std)
            env_noise_std = np.random.uniform(0.005, 0.01)
            sin_sig, cos_sig = self.apply_environmental_noise(sin_sig, cos_sig, env_noise_std)

            params = {'drop_ratio': drop, 'asymmetry': asym, 'noise_std': std, 
                      'dc_offset_sin': ds, 'dc_offset_cos': dc, 'skewness_deg': skew}
            self._save_signal(counter, "defect14_amplitude_noise_phase", 14, params, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 14, 'has_defect': True, 'skewness_deg': skew,
                        'defect_type': 'amplitude_loss+noise+phase', 'defect_combination': '2+3+4'})
            counter += 1
        
        df_labels = pd.DataFrame(labels)
        df_labels.to_csv(os.path.join(self.labels_dir, 'labels.csv'), index=False, sep=';')
        self._save_metadata()
        print(f"Done. {counter} signals saved to {self.raw_dir}")
        self._generate_lut()
        return df_labels
    
    def _save_signal(self, idx, name, cls, params, s, c):
        sid = f"SIG_{idx:05d}"
        np.savez_compressed(os.path.join(self.raw_dir, f"{sid}.npz"),
                            time=self.t, sin_adc=s, cos_adc=c,
                            sin_float=self.adc_to_float(s), cos_float=self.adc_to_float(c),
                            signal_name=name, class_label=cls, defect_params=params)
    
    def _save_metadata(self):
        meta = {
            'fs': self.fs, 'f_sig': self.f_sig, 'duration': self.duration,
            'n_per_class': self.n_signals_per_class, 'total': self.n_signals_per_class * 5,
            'timestamp': datetime.now().isoformat()
        }
        with open(os.path.join(self.data_dir, 'metadata.json'), 'w') as f:
            json.dump(meta, f, indent=2, default=str)

if __name__ == "__main__":
    gen = SignalGenerator(None)
    gen.generate_dataset()

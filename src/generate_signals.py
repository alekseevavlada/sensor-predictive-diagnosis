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
        self.n_signals_per_class = synth.get('n_signals_per_class', 50)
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

    def apply_defect_contamination(self, sin_sig, cos_sig, h2_amp=0.03, h3_amp=0.015, random_phase=True):
        norm_s = self.adc_to_float(sin_sig)
        norm_c = self.adc_to_float(cos_sig)
        if random_phase:
            phase_h2 = np.random.uniform(0, 2*np.pi)
            phase_h3 = np.random.uniform(0, 2*np.pi)
        else:
            phase_h2 = 0
            phase_h3 = 0
        h2 = h2_amp * np.sin(2*self.phase + phase_h2) + 0.02 * np.cos(2*self.phase)
        h3 = h3_amp * np.sin(3*self.phase + phase_h3) + 0.025 * np.cos(3*self.phase)
        s_contaminated = norm_s + h2 + h3
        c_contaminated = norm_c + h2 + h3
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
        s_noisy = np.clip(norm_s + noise_s, -1.0, 1.0)
        c_noisy = np.clip(norm_c + noise_c, -1.0, 1.0)
        return self.quantize_adc(s_noisy), self.quantize_adc(c_noisy)

    def apply_defect_phase_imbalance(self, sin_sig, cos_sig, phase_shift_deg=18, dc_offset_sin=0.12, dc_offset_cos=0.10):
        phi = np.deg2rad(phase_shift_deg)
        s_raw = np.sin(self.phase) + dc_offset_sin
        c_raw = np.cos(self.phase + phi) + dc_offset_cos
        max_s = np.max(np.abs(s_raw))
        max_c = np.max(np.abs(c_raw))
        max_val = max(max_s, max_c)
        if max_val > 1.0:
            scale = 1.0 / max_val
            s_balanced = (np.sin(self.phase) * scale) + (dc_offset_sin * scale)
            c_balanced = (np.cos(self.phase + phi) * scale) + (dc_offset_cos * scale)
        else:
            s_balanced = s_raw
            c_balanced = c_raw
        return self.quantize_adc(s_balanced), self.quantize_adc(c_balanced)

    def generate_dataset(self):
        """
        Generate synthetic dataset with multiple defect types and severity levels.

        Classes:
        0  - Ideal
        1  - Contamination
        2  - Amplitude loss
        3  - Noise
        4  - Phase imbalance
        5  - Contamination + Amplitude loss (1+2)
        6  - Contamination + Noise (1+3)
        7  - Contamination + Phase imbalance (1+4)
        8  - Amplitude loss + Noise (2+3)
        9  - Amplitude loss + Phase imbalance (2+4)
        10 - Noise + Phase imbalance (3+4)
        11 - Contamination + Amplitude loss + Noise (1+2+3)
        12 - Contamination + Amplitude loss + Phase imbalance (1+2+4)
        13 - Contamination + Noise + Phase imbalance (1+3+4)
        14 - Amplitude loss + Noise + Phase imbalance (2+3+4)
        """
        print("\n" + "="*100)
        print("SYNTHETIC DATA COLLECTION AND LABELING")
        print("="*100)

        sin_ideal, cos_ideal = self.generate_ideal()
        labels = []
        counter = 0

        print("\n[Class 0] Ideal signal...")
        for i in range(self.n_signals_per_class):
            sin_sig, cos_sig = (sin_ideal, cos_ideal) if i == 0 else (
            self.quantize_adc(self.adc_to_float(sin_ideal) + np.random.normal(0, 1e-6, len(self.t))),
            self.quantize_adc(self.adc_to_float(cos_ideal) + np.random.normal(0, 1e-6, len(self.t))))
        self._save_signal(counter, "ideal", 0, {"variation": i}, sin_sig, cos_sig)
        labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 0, 'has_defect': False})
        counter += 1

        print("[Class 1] Generating contamination signals...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            sin_sig, cos_sig = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, random_phase=True)
            self._save_signal(counter, "defect1_contamination", 1,
                            {'h2_amplitude': h2a, 'h3_amplitude': h3a}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 1, 'has_defect': True,
                        'h2_amplitude': h2a, 'h3_amplitude': h3a})
            counter += 1

        print("[Class 2] Generating amplitude loss signals...")
        for i in range(self.n_signals_per_class):
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            sin_sig, cos_sig = self.apply_defect_amplitude_loss(sin_ideal, cos_ideal, drop, asym)
            self._save_signal(counter, "defect2_amplitude_loss", 2,
                            {'drop_ratio': drop, 'asymmetry': asym}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 2, 'has_defect': True,
                        'drop_ratio': drop, 'asymmetry': asym})
            counter += 1

        print("[Class 3] Generating noise signals...")
        for i in range(self.n_signals_per_class):
            std = np.random.uniform(0.01, 0.02)
            sin_sig, cos_sig = self.apply_defect_noise(sin_ideal, cos_ideal, std)
            self._save_signal(counter, "defect3_noise", 3, {'noise_std': std}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 3, 'has_defect': True,
                        'noise_std': std})
            counter += 1

        print("[Class 4] Generating phase imbalance signals...")
        for i in range(self.n_signals_per_class):
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            sin_sig, cos_sig = self.apply_defect_phase_imbalance(sin_ideal, cos_ideal, ps, ds, dc)
            self._save_signal(counter, "defect4_phase_imbalance", 4,
                            {'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc}, sin_sig, cos_sig)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 4, 'has_defect': True,
                        'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc})
            counter += 1

        print("[Class 5] Contamination (1) + Amplitude loss (2)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s, c = self.apply_defect_amplitude_loss(s_temp, c_temp, drop, asym)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 'asymmetry': asym}
            self._save_signal(counter, "defect5_contamination_amplitude", 5, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 5, 'has_defect': True,
                        'defect_type': 'contamination+amplitude_loss', 'defect_combination': '1+2'})
            counter += 1

        print("[Class 6] Contamination (1) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            std = np.random.uniform(0.01, 0.02)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s, c = self.apply_defect_noise(s_temp, c_temp, std)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'noise_std': std}
            self._save_signal(counter, "defect6_contamination_noise", 6, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 6, 'has_defect': True,
                        'defect_type': 'contamination+noise', 'defect_combination': '1+3'})
            counter += 1

        print("[Class 7] Contamination (1) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'phase_shift_deg': ps, 
                    'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect7_contamination_phase", 7, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 7, 'has_defect': True,
                        'defect_type': 'contamination+phase_imbalance', 'defect_combination': '1+4'})
            counter += 1

        print("[Class 8] Amplitude loss (2) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            std = np.random.uniform(0.01, 0.02)
            s_temp, c_temp = self.apply_defect_amplitude_loss(sin_ideal, cos_ideal, drop, asym)
            s, c = self.apply_defect_noise(s_temp, c_temp, std)
            params = {'drop_ratio': drop, 'asymmetry': asym, 'noise_std': std}
            self._save_signal(counter, "defect8_amplitude_noise", 8, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 8, 'has_defect': True,
                        'defect_type': 'amplitude_loss+noise', 'defect_combination': '2+3'})
            counter += 1

        print("[Class 9] Amplitude loss (2) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_amplitude_loss(sin_ideal, cos_ideal, drop, asym)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'drop_ratio': drop, 'asymmetry': asym, 'phase_shift_deg': ps,
                    'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect9_amplitude_phase", 9, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 9, 'has_defect': True,
                        'defect_type': 'amplitude_loss+phase_imbalance', 'defect_combination': '2+4'})
            counter += 1

        print("[Class 10] Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            std = np.random.uniform(0.01, 0.02)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_noise(sin_ideal, cos_ideal, std)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'noise_std': std, 'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect10_noise_phase", 10, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 10, 'has_defect': True,
                        'defect_type': 'noise+phase_imbalance', 'defect_combination': '3+4'})
            counter += 1

        print("[Class 11] Contamination (1) + Amplitude loss (2) + Noise (3)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            std = np.random.uniform(0.01, 0.02)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s_temp, c_temp = self.apply_defect_amplitude_loss(s_temp, c_temp, drop, asym)
            s, c = self.apply_defect_noise(s_temp, c_temp, std)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 
                    'asymmetry': asym, 'noise_std': std}
            self._save_signal(counter, "defect11_contamination_amplitude_noise", 11, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 11, 'has_defect': True,
                        'defect_type': 'contamination+amplitude_loss+noise', 'defect_combination': '1+2+3'})
            counter += 1

        print("[Class 12] Contamination (1) + Amplitude loss (2) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s_temp, c_temp = self.apply_defect_amplitude_loss(s_temp, c_temp, drop, asym)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'drop_ratio': drop, 
                    'asymmetry': asym, 'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect12_contamination_amplitude_phase", 12, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 12, 'has_defect': True,
                        'defect_type': 'contamination+amplitude_loss+phase', 'defect_combination': '1+2+4'})
            counter += 1

        print("[Class 13] Contamination (1) + Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            h2a = np.random.uniform(0.01, 0.05)
            h3a = np.random.uniform(0.005, 0.03)
            std = np.random.uniform(0.01, 0.02)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_contamination(sin_ideal, cos_ideal, h2a, h3a, True)
            s_temp, c_temp = self.apply_defect_noise(s_temp, c_temp, std)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'h2_amplitude': h2a, 'h3_amplitude': h3a, 'noise_std': std,
                    'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect13_contamination_noise_phase", 13, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 13, 'has_defect': True,
                        'defect_type': 'contamination+noise+phase', 'defect_combination': '1+3+4'})
            counter += 1

        print("[Class 14] Amplitude loss (2) + Noise (3) + Phase imbalance (4)...")
        for i in range(self.n_signals_per_class):
            drop = np.random.uniform(0.85, 0.95)
            asym = np.random.uniform(-0.15, 0.15)
            std = np.random.uniform(0.01, 0.02)
            ps = np.random.uniform(5, 35)
            ds = np.random.uniform(0.05, 0.2)
            dc = np.random.uniform(0.05, 0.2)
            s_temp, c_temp = self.apply_defect_amplitude_loss(sin_ideal, cos_ideal, drop, asym)
            s_temp, c_temp = self.apply_defect_noise(s_temp, c_temp, std)
            s, c = self.apply_defect_phase_imbalance(s_temp, c_temp, ps, ds, dc)
            params = {'drop_ratio': drop, 'asymmetry': asym, 'noise_std': std,
                    'phase_shift_deg': ps, 'dc_offset_sin': ds, 'dc_offset_cos': dc}
            self._save_signal(counter, "defect14_amplitude_noise_phase", 14, params, s, c)
            labels.append({'signal_id': f"SIG_{counter:05d}", 'class_label': 14, 'has_defect': True,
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

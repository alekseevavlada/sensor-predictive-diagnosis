# src/feature_extraction/real_data_pipeline.py
import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import yaml

# Добавление пути к проекту
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(BASE_DIR)

from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, 
    SignalConfig,
    load_config
)


def main():
    """Главный пайплайн обработки реальных данных"""
    
    print("="*70)
    print("ПАЙПЛАЙН ОБРАБОТКИ РЕАЛЬНЫХ ДАННЫХ ЭНКОДЕРА")
    print("="*70)
    
    # 1. Загрузка конфигурации
    config = load_config()
    
    # 2. Конфигурация сигнала
    signal_cfg = config.get('signal', {})
    signal_config = SignalConfig(
        fs=signal_cfg.get('fs', 200000),
        f_sig=signal_cfg.get('f_sig', 2000),
        adc_bits=12,
        adc_max=4095,
        dtype=np.dtype('uint16'),
        normalize=True
    )
    
    # 3. Пути из конфигурации
    data_cfg = config.get('data', {}).get('real', {})
    raw_dir = data_cfg.get('raw_dir', 'data/real/raw')
    processed_dir = data_cfg.get('processed_dir', 'data/real/processed')
    
    if not os.path.isabs(raw_dir):
        raw_dir = os.path.join(BASE_DIR, raw_dir)
    if not os.path.isabs(processed_dir):
        processed_dir = os.path.join(BASE_DIR, processed_dir)
    
    output_csv = os.path.join(processed_dir, 'real_features.csv')
    
    os.makedirs(processed_dir, exist_ok=True)
    
    print(f"\nДиректория с данными: {raw_dir}")
    print(f"Директория для результатов: {processed_dir}")
    
    # 4. Создание экстрактора
    feature_config = config.get('features', {})
    extractor = RealFeatureExtractor(signal_config, feature_config)
    
    # 5. Обработка всех архивов
    df_features = extractor.process_directory(raw_dir, output_csv)
    
    if len(df_features) == 0:
        print("Не удалось извлечь признаки. Проверьте структуру данных.")
        return
    
    # 6. Анализ результатов
    print(f"\nУспешно обработано: {len(df_features)} эпизодов")
    print(f"Извлечено признаков: {df_features.shape[1]}")
    
    # 8. Базовая статистика по ключевым признакам
    print(f"\nСтатистика по ключевым признакам:")
    key_features = [
        'sin_THD_percent', 'cos_THD_percent',
        'ellipse_ellipticity', 'ellipse_phase_shift_deg',
        'sin_RMS', 'cos_RMS',
        'ellipse_center_x', 'ellipse_center_y'
    ]
    
    existing_features = [f for f in key_features if f in df_features.columns]
    if existing_features:
        print(df_features[existing_features].describe().round(4))
    
    # 9. Проверка на выбросы
    print(f"\nПроверка на аномальные значения:")
    
    if 'sin_THD_percent' in df_features.columns:
        high_thd = df_features[df_features['sin_THD_percent'] > 10]
        print(f"Высокий THD > 10%: {len(high_thd)} эпизодов")
    
    if 'ellipse_ellipticity' in df_features.columns:
        low_ellipticity = df_features[df_features['ellipse_ellipticity'] < 0.7]
        print(f"Низкая эллиптичность < 0.7: {len(low_ellipticity)} эпизодов")
    
    if 'ellipse_phase_shift_deg' in df_features.columns:
        phase_error = df_features[abs(df_features['ellipse_phase_shift_deg'] - 90) > 15]
        print(f"Большой фазовый сдвиг (15° от 90°): {len(phase_error)} эпизодов")
    
    # 10. Сохранение метаданных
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
    
    metadata_path = os.path.join(processed_dir, 'metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"\nМетаданные сохранены в {metadata_path}")


if __name__ == "__main__":
    main()
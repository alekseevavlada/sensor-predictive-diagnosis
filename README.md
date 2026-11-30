# Sensor Predictive Diagnosis

Проект для автоматической диагностики состояния оптических датчиков по сигналам АЦП с использованием цифровой обработки сигналов и машинного обучения.

## Возможности

- Обработка реальных сигналов из ZIP-архивов и генерация синтетических данных.
- Извлечение спектральных, статистических и морфологических признаков.
- Обнаружение загрязнения оптики, потери амплитуды, шумов и фазового дисбаланса.
- Классификация сигналов и визуализация распределения классов методом PCA.
- Подбор параметров и порогов классификации по групповой кросс-валидации (по архивам).

## Основная задача

Бинарная и многоклассовая классификация реальных сигналов. В текущей версии представлены: **Ideal (0)** и **Contamination (1)**. Расширенный набор классов и параметры обработки определены в `configs/config.yaml`.

В ветке `main` предложен классический Random Forest с 72 морфологическими признаками. Оценка выполняется на отложенных архивах по F1, Precision и Recall относительно автоматической разметки.

## Установка и запуск

Требуются Python 3.10+ и Git LFS.

```bash
git clone https://github.com/alekseevavlada/sensor-predictive-diagnosis.git
cd sensor-predictive-diagnosis
git lfs install
git lfs pull
python -m pip install numpy pandas scipy matplotlib "scikit-learn>=1.2" pyyaml xgboost jupyter
python -m src.feature_extraction.real_feature_extractor
jupyter notebook notebooks/01_real_multiclass_classification.ipynb
```

В ноутбуке выполните **Run All**. Для оценки Random Forest используйте команду `python scripts/evaluate_random_forest.py`.

## Структура проекта

| Каталог | Назначение |
|---|---|
| `configs/` | Настройки сигналов, признаков и классов |
| `data/` | Реальные и синтетические данные |
| `src/` | Генерация сигналов, извлечение признаков и классификация |
| `notebooks/` | Обучение, оценка моделей и визуализация |
| `scripts/` | Воспроизведение экспериментов и проверка разметки |
| `outputs/` | Графики и результаты обработки |

**Стек технологий:** Python, NumPy, SciPy, pandas, scikit-learn, Matplotlib, Jupiter Notebook.
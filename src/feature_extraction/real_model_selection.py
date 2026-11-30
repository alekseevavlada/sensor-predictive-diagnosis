"""Подбор модели и порога F1 по независимым обучающим архивам."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    total = precision[:-1] + recall[:-1]
    scores = np.divide(
        2 * precision[:-1] * recall[:-1], total,
        out=np.zeros_like(total), where=total > 0,
    )
    index = np.flatnonzero(scores == scores.max())[-1]
    return float(thresholds[index]), float(scores[index])


def _feature_views(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    columns = [column for column in features if '_env_' in column]
    if not columns:
        raise ValueError('Пересчитайте признаки real_feature_extractor для получения огибающих.')
    envelope = features[columns]
    summaries = {}
    for name in sorted({column.split('_env_', 1)[1] for column in columns}):
        for group, channels in (('sum', (1, 3)), ('component', (4, 5, 7, 9))):
            names = [f'ch{channel}_env_{name}' for channel in channels]
            available = [column for column in names if column in envelope]
            if available:
                summaries[f'{group}_env_{name}'] = envelope[available].max(axis=1)
    return {
        'envelopes': envelope,
        'envelopes_and_classical': features,
        'envelopes_and_pair_maxima': envelope.assign(**summaries),
    }


def _candidates(random_state: int) -> dict:
    candidates = {
        'Logistic Regression (C=0.1)': LogisticRegression(C=0.1, class_weight='balanced', max_iter=500),
        'Logistic Regression (C=1)': LogisticRegression(C=1, class_weight='balanced', max_iter=500),
        'Histogram Boosting (15 leaves)': HistGradientBoostingClassifier(
            max_iter=180, max_leaf_nodes=15, l2_regularization=1, random_state=random_state,
        ),
        'Histogram Boosting (31 leaves)': HistGradientBoostingClassifier(
            max_iter=180, max_leaf_nodes=31, l2_regularization=1, random_state=random_state,
        ),
        'Extra Trees': ExtraTreesClassifier(
            n_estimators=170, min_samples_leaf=2, class_weight='balanced', random_state=random_state, n_jobs=2,
        ),
    }
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return candidates
    candidates['XGBoost'] = XGBClassifier(
        n_estimators=220, max_depth=3, reg_alpha=0.25, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.85, max_bin=128, random_state=random_state, n_jobs=2,
    )
    return candidates


@dataclass
class BinaryModelSelection:
    name: str
    feature_set: str
    threshold: float
    oof_f1: float
    archive_folds: int
    trials: list[dict]
    model: Pipeline

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(_feature_views(features)[self.feature_set])


def select_binary_classifier(
    features: pd.DataFrame, labels: np.ndarray, archives: np.ndarray, *,
    cv_folds: int = 5, random_state: int = 42,
) -> BinaryModelSelection:
    """Подбирает конфигурацию по F1 класса 1 на объединённых OOF-прогнозах."""
    y = np.asarray(labels)
    groups = np.asarray(archives)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Ожидаются классы Ideal (0) и Contamination (1).')
    fold_count = min(cv_folds, min(np.unique(groups[y == cls]).size for cls in (0, 1)))
    if fold_count < 2:
        raise ValueError('Для подбора порога каждый класс должен встречаться хотя бы в двух архивах.')
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=random_state)
    folds = list(splitter.split(features, y, groups))
    if any(np.unique(y[left]).size != 2 for left, _ in folds):
        raise ValueError('Не удалось сформировать обучающие фолды с обоими классами.')

    views = _feature_views(features)
    models = _candidates(random_state)
    trials = []
    for name, model in models.items():
        pipeline = make_pipeline(
            SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), model,
        )
        for feature_set, matrix in views.items():
            probabilities = np.empty(len(y))
            for left, right in folds:
                fold_model = clone(pipeline).fit(matrix.iloc[left], y[left])
                probabilities[right] = fold_model.predict_proba(matrix.iloc[right])[:, 1]
            threshold, score = best_f1_threshold(y, probabilities)
            trials.append({'model': name, 'feature_set': feature_set, 'threshold': threshold, 'oof_f1': score})

    best = max(trials, key=lambda trial: trial['oof_f1'])
    model = make_pipeline(
        SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), models[best['model']],
    ).fit(views[best['feature_set']], y)
    return BinaryModelSelection(
        name=best['model'], feature_set=best['feature_set'], threshold=best['threshold'],
        oof_f1=best['oof_f1'], archive_folds=fold_count, trials=trials, model=model,
    )

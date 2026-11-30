"""Group-aware model selection for the binary Ideal / Contamination task."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

CHANNELS = (1, 3, 4, 5, 7, 9)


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
    """Build the exact feature sets validated on grouped training folds."""
    event = [c for c in features if '_env_event_' in c]
    event_data = features[event]
    features = features.drop(columns=event)
    new = [c for c in features if '_env_new_' in c or '_env_norm_' in c or c.startswith('cross_new_')]
    base = features.drop(columns=new)
    env = [c for c in base if '_env_' in c]
    norm = [c for c in new if '_env_norm_' in c]
    shape = [c for c in new if '_env_new_' in c]
    cross = features[[c for c in new if c.startswith('cross_new_')]].copy()
    if not (env and norm and shape and len(cross.columns)):
        raise ValueError(
            'Не найдены расширенные признаки огибающих. '
            'Пересчитайте признаки: python -m src.feature_extraction.real_feature_extractor'
        )

    for feat in ('peak', 'candidate_score', 'norm_peak', 'norm_candidate_score'):
        columns = [f'ch{ch}_env_{feat}' for ch in CHANNELS]
        # Missing channels are represented by NaN, not by zero amplitude.
        block = features.reindex(columns=columns)
        values = block.to_numpy(float)
        s = np.sort(np.where(np.isfinite(values), values, -np.inf), axis=1)
        cross[f'{feat}_max_to_second'] = np.divide(
            s[:, -1], 1 + s[:, -2],
            out=np.full(len(features), np.nan), where=np.isfinite(s[:, -2]),
        )
        cross[f'{feat}_above_half_count'] = ((values >= .5 * s[:, -1, None]) & (values > 0)).sum(axis=1)
        cross[f'{feat}_sum_max'] = block[columns[:2]].max(axis=1)
        cross[f'{feat}_component_max'] = block[columns[2:]].max(axis=1)

    views = {
        'envelopes': base[env],
        'envelope_shape': features[env + shape],
        'envelope_all_new': pd.concat([features[env + norm + shape], cross], axis=1),
    }
    if not event:
        return views

    # Pool the strongest two candidate events from each diagnostic channel,
    # keeping measurements from the same candidate together after ranking.
    fields = [c.split('_env_event_best_', 1)[1] for c in event
              if c.startswith('ch1_env_event_best_')]
    if 'score' not in fields:
        raise ValueError('Неполные событийные признаки. Пересчитайте таблицу признаков.')
    candidates = []
    for channel in CHANNELS:
        for rank in ('best', 'second'):
            columns = [f'ch{channel}_env_event_{rank}_{field}' for field in fields]
            candidates.append(event_data.reindex(columns=columns).to_numpy(float))
    values = np.stack(candidates, axis=1)
    order = np.argsort(-np.nan_to_num(values[:, :, fields.index('score')], nan=-np.inf), axis=1)
    pooled = {}
    for k in range(3):
        indices = order[:, k]
        rows = values[np.arange(len(features)), indices]
        for j, field in enumerate(fields):
            pooled[f'event_global_{k + 1}_{field}'] = rows[:, j]
        pooled[f'event_global_{k + 1}_channel'] = [CHANNELS[i // 2] for i in indices]
    for field in fields:
        columns = [f'ch{channel}_env_event_best_{field}' for channel in CHANNELS]
        pooled[f'event_max_{field}'] = event_data.reindex(columns=columns).max(axis=1)
    pooled = pd.DataFrame(pooled, index=features.index)
    views['event_global'] = pooled
    views['event_global_shape'] = pd.concat([pooled, views['envelope_shape']], axis=1)
    return views


def _pipeline(model) -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(), clone(model),
    )


@dataclass
class FittedMember:
    name: str
    feature_set: str
    columns: tuple[str, ...]
    model: Pipeline


@dataclass
class BinaryModelSelection:
    name: str
    feature_set: str
    threshold: float
    oof_f1: float
    archive_folds: int
    trials: list[dict]
    members: tuple[FittedMember, ...]

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        # Reindex to training schema: the model must not depend on CSV column order.
        views = _feature_views(features)
        return np.mean([
            member.model.predict_proba(views[member.feature_set].reindex(columns=member.columns))
            for member in self.members
        ], axis=0)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= self.threshold).astype(int)


def select_binary_classifier(
    features: pd.DataFrame, labels: np.ndarray, archives: np.ndarray, *,
    cv_folds: int = 5, random_state: int = 42,
) -> BinaryModelSelection:
    """Select the baseline or event-aware boosted ensemble using training OOF F1.

    No held-out archives are passed to this function. Every imputer, scaler and
    classifier is fitted on the training portion of its group fold only.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError('Установите XGBoost: python -m pip install xgboost') from exc

    y = np.asarray(labels)
    groups = np.asarray(archives)
    if not (len(features) == len(y) == len(groups)):
        raise ValueError('features, labels and archives must have the same length')
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError('Ожидаются классы Ideal (0) и Contamination (1).')
    if pd.isna(groups).any():
        raise ValueError('Каждое наблюдение должно иметь идентификатор архива.')
    fold_count = min(cv_folds, min(np.unique(groups[y == cls]).size for cls in (0, 1)))
    if fold_count < 2:
        raise ValueError('Для подбора порога каждый класс должен встречаться хотя бы в двух архивах.')
    splitter = StratifiedGroupKFold(n_splits=fold_count, shuffle=True, random_state=random_state)
    folds = list(splitter.split(features, y, groups))
    if any(np.unique(y[left]).size != 2 for left, _ in folds):
        raise ValueError('Не удалось сформировать обучающие фолды с обоими классами.')

    hist = HistGradientBoostingClassifier(
        max_iter=180, max_leaf_nodes=15, l2_regularization=1, random_state=random_state,
    )
    event_hist = HistGradientBoostingClassifier(
        max_iter=240, max_leaf_nodes=15, l2_regularization=1, random_state=random_state,
    )
    xgb = XGBClassifier(
        n_estimators=350, max_depth=3, reg_alpha=0.25, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85, max_bin=128,
        random_state=random_state, n_jobs=1,
    )
    # Fixed candidate configurations validated in the event-feature experiments.
    # The threshold is re-estimated only on the current training archives.
    specs = [
        ('Histogram Boosting (baseline)', 'envelopes', hist),
        ('Histogram Boosting (shape)', 'envelope_shape', hist),
        ('Histogram Boosting (events)', 'event_global_shape', event_hist),
        ('XGBoost (events)', 'event_global_shape', xgb),
    ]
    views = _feature_views(features)
    if 'event_global_shape' not in views:
        raise ValueError(
            'Не найдены событийные признаки. Пересчитайте признаки: '
            'python -m src.feature_extraction.real_feature_extractor'
        )
    trials = []
    oof = []
    for name, feature_set, model in specs:
        matrix = views[feature_set]
        probabilities = np.full(len(y), np.nan)
        for left, right in folds:
            fitted = _pipeline(model).fit(matrix.iloc[left], y[left])
            probabilities[right] = fitted.predict_proba(matrix.iloc[right])[:, 1]
        threshold, score = best_f1_threshold(y, probabilities)
        trials.append({
            'model': name, 'feature_set': feature_set, 'threshold': threshold,
            'oof_f1': score, 'oof_ap': float(average_precision_score(y, probabilities)),
        })
        oof.append(probabilities)

    ensemble_members = (2, 3)
    probabilities = np.mean([oof[i] for i in ensemble_members], axis=0)
    threshold, score = best_f1_threshold(y, probabilities)
    trials.append({
        'model': 'Histogram Boosting + XGBoost',
        'feature_set': 'event_global_shape',
        'threshold': threshold, 'oof_f1': score,
        'oof_ap': float(average_precision_score(y, probabilities)),
        'members': [{'model': specs[i][0], 'feature_set': specs[i][1], 'weight': 0.5}
                    for i in ensemble_members],
    })
    winner = max(range(len(trials)), key=lambda i: trials[i]['oof_f1'])
    best = trials[winner]
    indices = ensemble_members if winner == len(specs) else (winner,)
    members = tuple(
        FittedMember(specs[i][0], specs[i][1], tuple(views[specs[i][1]].columns),
                     _pipeline(specs[i][2]).fit(views[specs[i][1]], y))
        for i in indices
    )
    return BinaryModelSelection(
        name=best['model'], feature_set=best['feature_set'], threshold=best['threshold'],
        oof_f1=best['oof_f1'], archive_folds=fold_count, trials=trials, members=members,
    )

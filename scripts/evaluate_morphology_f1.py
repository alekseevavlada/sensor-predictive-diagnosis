"""Reproduce training-only threshold sweeps and nested grouped validation.

Run after re-extracting feature schema v4. The reference labels are the
configured physical auto-labels, not independent expert annotations.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, load_config, select_real_model_features, validate_real_feature_cache,
)
from src.feature_extraction.real_model_selection import (
    _feature_views, _pipeline, best_f1_threshold, select_morphology_classifier,
)
from src.feature_extraction.soft_contamination import SoftConjunctionClassifier


def metrics(y, probability, threshold):
    prediction = probability >= threshold
    return {
        'f1': float(f1_score(y, prediction)), 'precision': float(precision_score(y, prediction, zero_division=0)),
        'recall': float(recall_score(y, prediction, zero_division=0)),
        'ap': float(average_precision_score(y, probability)),
        'confusion': confusion_matrix(y, prediction, labels=[0, 1]).tolist(),
    }


def folds(X, y, groups, n_splits, seed=42):
    return StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups)


def oof(model, X, y, groups, n_splits):
    prediction = np.full(len(y), np.nan)
    for left, right in folds(X, y, groups, n_splits):
        prediction[right] = _pipeline(model).fit(X.iloc[left], y[left]).predict_proba(X.iloc[right])[:, 1]
    return prediction


def threshold_sweep(X, reference, depth, groups, n_splits=5):
    """Keep the same training windows; compare own and fixed-reference labels."""
    hist = HistGradientBoostingClassifier(max_iter=240, max_leaf_nodes=15, l2_regularization=1, random_state=42)
    xgb = XGBClassifier(n_estimators=350, max_depth=3, reg_alpha=.25, learning_rate=.05,
                        subsample=.85, colsample_bytree=.85, max_bin=128, random_state=42, n_jobs=1)
    xgb5 = clone(xgb).set_params(max_depth=5)
    specs = [('hist15', hist), ('xgb', xgb), ('xgb5', xgb5)]
    matrix = _feature_views(X)['event_dual_rank']
    results = []
    for limit in (20, 25, 30, 35, 40, 45, 50, 60):
        labels = (depth >= limit).astype(int)
        probabilities = [oof(model, matrix, labels, groups, n_splits) for _, model in specs]
        trials = []
        for k in (1, 2, 3):
            for ids in combinations(range(len(specs)), k):
                p = np.mean([probabilities[i] for i in ids], axis=0)
                t, f = best_f1_threshold(labels, p)
                trials.append((f, t, ids, p))
        f, t, ids, p = max(trials, key=lambda a: a[0])
        tref, fref = best_f1_threshold(reference, p)
        record = {'physical_depth_adc': limit, 'training_positives': int(labels.sum()),
                  'oof_f1_own': f, 'oof_threshold_own': t,
                  'oof_f1_fixed_reference': fref, 'oof_threshold_fixed_reference': tref,
                  'members': [specs[i][0] for i in ids]}
        results.append(record)
        print(record, flush=True)
    return results


def nested_soft(X, y, groups):
    results = []
    matrix = _feature_views(X)['morphology_candidates']
    model = SoftConjunctionClassifier()
    for left, right in folds(matrix, y, groups, 4, seed=43):
        train = matrix.iloc[left].reset_index(drop=True)
        p = oof(model, train, y[left], groups[left], 4)
        t, f = best_f1_threshold(y[left], p)
        probability = _pipeline(model).fit(train, y[left]).predict_proba(matrix.iloc[right])[:, 1]
        results.append({'archives': sorted(set(groups[right])), 'inner_oof_f1': f,
                        'threshold': t, 'outer': metrics(y[right], probability, t)})
    return {'folds': results, 'mean_f1': float(np.mean([r['outer']['f1'] for r in results])),
            'std_f1': float(np.std([r['outer']['f1'] for r in results]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=ROOT / 'data/real/processed/real_features.csv')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/real/processed/threshold_experiments.json')
    parser.add_argument('--skip-physical-sweep', action='store_true')
    args = parser.parse_args()
    cfg = load_config(str(ROOT / 'configs/config.yaml'))
    real = cfg['data']['real']
    ex = RealFeatureExtractor(feature_config=cfg['features'], label_config=real['auto_label'])
    raw = pd.read_csv(args.features, sep=';', low_memory=False)
    validate_real_feature_cache(raw, args.features.parent / 'auto_label_thresholds.json', ex)
    data = ex.auto_label_features(raw)
    data = data[data.class_label.isin([0, 1])].reset_index(drop=True)
    X = select_real_model_features(data)
    y, groups = data.class_label.to_numpy(int), data.archive.to_numpy()
    test = np.isin(groups, real['validation_archives'])
    if not test.any() or not (~test).any() or np.unique(y[test]).size != 2:
        raise ValueError('The fixed validation archives must contain both classes.')
    train = ~test
    Xtrain = X.loc[train].reset_index(drop=True)
    report = {'reference': 'Configured automatic physical labels (not independent expert annotations)',
              'fixed_validation_archives': real['validation_archives']}
    if not args.skip_physical_sweep:
        depth = ex._defect_scores(data)['contamination_min_depth_adc'].to_numpy()
        report['physical_threshold_sweep'] = threshold_sweep(Xtrain, y[train], depth[train], groups[train])
    report['nested_validation'] = nested_soft(Xtrain, y[train], groups[train])
    selection = select_morphology_classifier(Xtrain, y[train], groups[train])
    probabilities = selection.predict_proba(X.loc[test])[:, 1]
    report['selected'] = {'name': selection.name, 'oof_f1': selection.oof_f1,
                          'threshold': selection.threshold, 'holdout': metrics(y[test], probabilities, selection.threshold)}
    report['training_trials'] = selection.trials
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(report['selected'], flush=True)


if __name__ == '__main__':
    main()

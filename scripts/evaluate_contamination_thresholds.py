"""Test alternative training-label depths without changing the reference 40 ADC target."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, load_config, select_real_model_features,
)
from src.feature_extraction.real_model_selection import (
    _feature_views, _pipeline, best_f1_threshold,
)

HOLDOUT = ('truedata_180826.zip', 'truedata_200826.zip',
           'truedata_260826.zip', 'truedata_270826.zip')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path,
                        default=ROOT / 'data/real/processed/real_features_auto_labeled.csv')
    parser.add_argument('--out', type=Path, default=Path('physical_threshold_trials.json'))
    args = parser.parse_args()
    cfg = load_config()
    label_config = {**cfg['data']['real']['auto_label'], 'contamination_min_depth_adc': 40}
    extractor = RealFeatureExtractor(label_config=label_config)
    frame = pd.read_csv(args.features, sep=';', low_memory=False)
    scores = extractor._defect_scores(frame)
    frame = extractor.auto_label_features(frame)
    frame = frame[frame.class_label.isin([0, 1]) & ~frame.archive.isin(HOLDOUT)]
    X = _feature_views(select_real_model_features(frame))['envelope_shape']
    y = frame.class_label.to_numpy(int)
    depth = scores.loc[frame.index, 'contamination_min_depth_adc'].to_numpy()
    groups = frame.archive.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, groups))
    model = HistGradientBoostingClassifier(
        max_iter=180, max_leaf_nodes=15, l2_regularization=1, random_state=42,
    )
    results = []
    for threshold in (25, 30, 35, 40, 45, 50, 60):
        alternative = (depth >= threshold).astype(int)
        probability = np.full(len(y), np.nan)
        for train, valid in folds:
            fitted = _pipeline(model).fit(X.iloc[train], alternative[train])
            probability[valid] = fitted.predict_proba(X.iloc[valid])[:, 1]
        t, f = best_f1_threshold(y, probability)
        _, alternate_f1 = best_f1_threshold(alternative, probability)
        results.append({
            'physical_training_threshold': threshold,
            'positive_training': int(alternative.sum()),
            'OOF_f1_against_original_40': f,
            'OOF_f1_against_changed_labels': alternate_f1,
            'OOF_AP_against_original_40': float(average_precision_score(y, probability)),
            'probability_threshold': t,
        })
    args.out.write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

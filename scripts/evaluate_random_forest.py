"""Evaluate the window-level RF with training-only archive-grouped tuning."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score, recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, load_config, select_real_model_features, validate_real_feature_cache,
)
from src.feature_extraction.real_model_selection import select_binary_classifier


def metrics(labels, scores, threshold):
    prediction = scores >= threshold
    return {
        "f1": float(f1_score(labels, prediction)),
        "precision": float(precision_score(labels, prediction, zero_division=0)),
        "recall": float(recall_score(labels, prediction, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion_matrix": confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()
    config = load_config(str(ROOT / "configs/config.yaml"))
    real = config["data"]["real"]
    processed = ROOT / real.get("processed_dir", "data/real/processed")
    path = args.features or processed / real.get("features_file", "real_features_auto_labeled.csv")
    out = args.out or processed / "rf_validation.json"
    extractor = RealFeatureExtractor(feature_config=config["features"], label_config=real["auto_label"])
    data = pd.read_csv(path, sep=";", low_memory=False)
    validate_real_feature_cache(data, path.parent / "auto_label_thresholds.json", extractor)
    data = data[data.class_label.isin([0, 1])].reset_index(drop=True)
    keys = ["archive", "episode", "part"]
    if data[keys].isna().any(axis=None) or data.duplicated(keys).any():
        raise ValueError("Expected uniquely identified windows with archive names.")
    X = select_real_model_features(data)
    y, groups = data.class_label.to_numpy(int), data.archive.to_numpy()
    holdout_archives = real["validation_archives"]
    if not holdout_archives or set(holdout_archives) - set(groups):
        raise ValueError("Missing fixed validation archives.")
    test = np.isin(groups, holdout_archives)
    if not test.any() or not (~test).any() or np.unique(y[test]).size != 2:
        raise ValueError("The fixed holdout must contain both classes.")
    selection = select_binary_classifier(
        X.loc[~test], y[~test], groups[~test],
        sensitivity_recall=real.get("sensitivity_recall", .95), n_jobs=args.n_jobs,
    )
    scores = selection.predict_proba(X.loc[test])[:, 1]
    best = max(selection.trials, key=lambda trial: trial["oof_f1"])
    report = {
        "target": "Automatic physical labels, not independent expert annotations",
        "model": selection.name,
        "feature_set": selection.feature_set,
        "n_features": len(selection.members[0].columns),
        "params": best["params"],
        "archive_cv_folds": selection.archive_folds,
        "train_count": int((~test).sum()),
        "test_count": int(test.sum()),
        "test_archives": sorted(set(groups[test])),
        "oof_f1": selection.oof_f1,
        "probability_threshold": selection.threshold,
        "holdout": metrics(y[test], scores, selection.threshold),
        "holdout_at_05": metrics(y[test], scores, .5),
        "sensitive_mode": {
            "threshold": selection.sensitivity_threshold,
            "oof_f1": selection.sensitivity_oof_f1,
            "oof_recall": selection.sensitivity_oof_recall,
            "holdout": metrics(y[test], scores, selection.sensitivity_threshold),
        },
        "training_trials": selection.trials,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "training_trials"}, indent=2))


if __name__ == "__main__":
    main()

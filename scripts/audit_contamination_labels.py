"""Audit label changes on real windows; no labels are fitted or removed by this script."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_extraction.real_feature_extractor import (
    RealFeatureExtractor, load_config, validate_real_feature_cache,
)

KEYS = ['archive', 'episode', 'part']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features', type=Path, default=ROOT / 'data/real/processed/real_features.csv')
    p.add_argument('--thresholds', type=Path, default=ROOT / 'data/real/processed/auto_label_thresholds.json')
    p.add_argument('--old-labeled', type=Path, help='Optional CSV of labels from before this change')
    p.add_argument('--out-dir', type=Path, default=ROOT / 'data/real/processed')
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(ROOT / 'configs/config.yaml'))
    label_cfg = cfg['data']['real']['auto_label']
    extractor = RealFeatureExtractor(feature_config=cfg['features'], label_config=label_cfg)
    raw = pd.read_csv(args.features, sep=';', low_memory=False)
    validate_real_feature_cache(raw, args.thresholds, extractor)
    if raw[KEYS].isna().any(axis=None) or raw.duplicated(KEYS).any():
        raise ValueError('Expected unique archive/episode/part keys.')
    current = extractor.auto_label_features(raw)
    report = {'thresholds': extractor.label_thresholds, 'windows': len(raw), 'sweeps': []}
    for depth in (30, 35, 40):
        alternate = RealFeatureExtractor(feature_config=cfg['features'], label_config={
            **label_cfg, 'contamination_min_depth_adc': depth,
        }).auto_label_features(raw)
        report['sweeps'].append({
            'depth_adc': depth,
            'counts': {int(k): int(v) for k, v in alternate.class_label.value_counts().items()},
        })
    review = extractor.review_ideal_candidates(current)
    review.to_csv(args.out_dir / 'ideal_review_candidates.csv', sep=';', index=False)
    report['review_events'] = len(review)
    report['review_windows'] = len(review[KEYS].drop_duplicates())
    if args.old_labeled:
        old = pd.read_csv(args.old_labeled, sep=';', low_memory=False)
        cols = [*KEYS, 'class_label']
        merged = old[cols].merge(current[cols], on=KEYS, how='outer', validate='one_to_one',
                                 suffixes=('_old', '_new'), indicator=True)
        common = merged.loc[merged['_merge'].eq('both')]
        changes = common.loc[common.class_label_old.ne(common.class_label_new)].copy()
        depth = [f'ch{ch}_dip_depth_adc' for ch in extractor.DIAGNOSTIC_CHANNELS]
        changes = changes.merge(current[KEYS + depth], on=KEYS, validate='one_to_one')
        changes.to_csv(args.out_dir / 'label_changes_for_review.csv', sep=';', index=False)
        report['matched_windows'] = len(common)
        report['unmatched_old'] = int(merged['_merge'].eq('left_only').sum())
        report['unmatched_new'] = int(merged['_merge'].eq('right_only').sum())
        report['transitions'] = pd.crosstab(common.class_label_old, common.class_label_new).to_dict()
    (args.out_dir / 'label_audit.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

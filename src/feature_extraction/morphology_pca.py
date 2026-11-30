"""Training-fitted PCA comparison, with a separate physical-label diagnostic."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from src.feature_extraction.real_model_selection import _feature_views


def _project(X_train, y_train, X_test, n_features):
    imputer = SimpleImputer(strategy='median', keep_empty_features=True)
    train, test = imputer.fit_transform(X_train), imputer.transform(X_test)
    varying = np.ptp(train, axis=0) > 0
    if varying.sum() < 2:
        raise ValueError('PCA requires at least two nonconstant training features.')
    relevance = np.full(train.shape[1], -np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        relevance[varying] = np.nan_to_num(f_classif(train[:, varying], y_train)[0], nan=-1.)
    indices = np.argsort(-relevance)[:min(n_features, int(varying.sum()))]
    scaler = StandardScaler()
    train = scaler.fit_transform(train[:, indices])
    test = scaler.transform(test[:, indices])
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(train), pca.transform(test), indices, pca.explained_variance_ratio_


def compare_morphology_pca(X_train, y_train, train_groups, X_test, y_test,
                           physical_train, physical_test):
    """Choose inputs using training-group CV; project untouched external archives.

    Physical scores are a *diagnostic of the auto-label rule only*. They never
    enter the classifier or the morphology PCA feature selection.
    """
    y_train, y_test = np.asarray(y_train), np.asarray(y_test)
    old_train = X_train.loc[:, ~X_train.columns.str.startswith('morph_')]
    old_test = X_test.reindex(columns=old_train.columns)
    old_views_train, old_views_test = _feature_views(old_train), _feature_views(old_test)
    morph_columns = [c for c in X_train if c.startswith('morph_') and not c.endswith('_channel')]
    morph_train, morph_test = X_train[morph_columns], X_test[morph_columns]
    quality = [c for c in morph_columns if c.startswith('morph_quality_')]
    train_views = {
        'morph': morph_train,
        'quality': morph_train[quality],
        'combined': pd.concat([old_views_train['event_dual_rank'], morph_train], axis=1),
    }
    test_views = {
        'morph': morph_test,
        'quality': morph_test[quality],
        'combined': pd.concat([old_views_test['event_dual_rank'], morph_test], axis=1),
    }
    count = min(5, min(len(np.unique(np.asarray(train_groups)[y_train == cls])) for cls in (0, 1)))
    if count < 2:
        raise ValueError('Need at least two training archives per class for PCA input selection.')
    folds = list(StratifiedGroupKFold(count, shuffle=True, random_state=42).split(
        X_train, y_train, train_groups
    ))
    trials = []
    for name, matrix in train_views.items():
        for size in (3, 5, 8, 12, 20, 30, 50):
            scores = []
            for left, right in folds:
                if np.unique(y_train[left]).size < 2 or np.unique(y_train[right]).size < 2:
                    continue
                a, b, _, _ = _project(matrix.iloc[left], y_train[left], matrix.iloc[right], size)
                model = LogisticRegression(class_weight='balanced', max_iter=1000).fit(a, y_train[left])
                scores.append(roc_auc_score(y_train[right], model.predict_proba(b)[:, 1]))
            if scores:
                trials.append((float(np.mean(scores)), name, size))
    if not trials:
        raise ValueError('No valid grouped PCA folds.')
    auc, name, size = max(trials)
    _, selected, indices, variance = _project(train_views[name], y_train, test_views[name], size)

    def ordinary_pca(left, right, standardize):
        imputer = SimpleImputer(strategy='median', keep_empty_features=True)
        a, b = imputer.fit_transform(left), imputer.transform(right)
        if standardize:
            scaler = StandardScaler()
            a, b = scaler.fit_transform(a), scaler.transform(b)
        pca = PCA(n_components=2, random_state=42).fit(a)
        return pca.transform(b), pca.explained_variance_ratio_

    baseline, old_variance = ordinary_pca(old_train, old_test, True)
    physical, physical_variance = ordinary_pca(physical_train, physical_test, False)

    def stats(coords, var):
        return {
            'explained_variance_ratio': var.tolist(),
            'silhouette': float(silhouette_score(coords, y_test)),
            'pc1_ranges': {
                str(c): [float(coords[y_test == c, 0].min()), float(coords[y_test == c, 0].max())]
                for c in (0, 1)
            },
        }

    report = {
        'selected': {'cv_auc': auc, 'view': name, 'n_features': size,
                     'features': train_views[name].columns[indices].tolist()},
        'class_counts': {str(c): int((y_test == c).sum()) for c in (0, 1)},
        'baseline': stats(baseline, old_variance),
        'selected_pca': stats(selected, variance),
        'physical_diagnostic_pca': {
            **stats(physical, physical_variance),
            'note': 'Uses the physical scores generating the automatic labels; not independent ML validation.',
        },
        'training_trials': [{'cv_auc': a, 'view': b, 'n_features': c} for a, b, c in trials],
    }

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), gridspec_kw={'height_ratios': [2.3, 1]})
    palette, names = ['#2563a6', '#dd582e'], ['Ideal (0)', 'Contamination (1)']
    panels = [
        (baseline, old_variance, 'A. PCA исходных признаков (v3)'),
        (selected, variance, 'B. PCA отобранных морфологических признаков'),
        (physical, physical_variance, 'C. PCA физических критериев разметки'),
    ]
    for i, (coords, var, title) in enumerate(panels):
        ax = axes[0, i]
        for cls in (0, 1):
            mask = y_test == cls
            ax.scatter(coords[mask, 0], coords[mask, 1], s=16 if cls else 10,
                       alpha=.75 if cls else .38, label=f'{names[cls]}, n={mask.sum()}',
                       color=palette[cls], edgecolors='none')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel(f'PC1 ({var[0]*100:.1f}%)')
        ax.set_ylabel(f'PC2 ({var[1]*100:.1f}%)')
        ax.legend(loc='best', fontsize=9)
        ax.grid(alpha=.2)
        ax = axes[1, i]
        lo, hi = np.quantile(coords[:, 0], [.005, .995])
        if lo == hi:
            lo, hi = lo-1., hi+1.
        bins = np.linspace(lo, hi, 42)
        for cls in (0, 1):
            ax.hist(coords[y_test == cls, 0], bins=bins, density=True,
                    histtype='stepfilled', color=palette[cls], alpha=.35, label=names[cls])
        ax.set_xlabel('PC1')
        ax.set_ylabel('Плотность')
        ax.grid(alpha=.2)
    fig.suptitle(f'PCA: распределение классов на отложенных архивах ({len(y_test)} записей)',
                 fontweight='bold', fontsize=16)
    fig.text(.5, .012,
             'A, B: признаки без принятой глубины загрязнения; C: контроль авторазметки, не независимое доказательство качества.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=[0, .04, 1, .95])
    return fig, report

"""Learn a shared smooth conjunction of candidate morphology evidence.

The training target is the window label (not accepted event scores). The
candidate with maximum fitted evidence predicts contamination. No hard
physical-label decision is an input, and threshold calibration is handled
by grouped OOF in real_model_selection.py.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from src.feature_extraction.contamination_candidates import (
    EVIDENCE_FIELDS, candidate_array, oriented_candidate_inputs as soft_inputs,
)

class SoftConjunctionClassifier(ClassifierMixin, BaseEstimator):
    """Multiple-instance model with learnable soft monotone thresholds.

    Each condition is a sigmoid of a continuous measured feature; their
    product scores a candidate. Maximum pooling gives the window score.
    All centers and slopes are trained from the provided windows only.
    """

    def __init__(self, initialization='physical'):
        self.initialization = initialization

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if not np.array_equal(np.unique(y), [0., 1.]):
            raise ValueError('Expected both binary classes 0 and 1.')
        z, mask = soft_inputs(candidate_array(X))
        if len(z) != len(y) or not mask.any():
            raise ValueError('Invalid or empty candidate measurements.')
        d = z.shape[-1]
        # Broad initial centers (not copied from hard label thresholds).
        initial = np.array([.65, .6, -1.25, -1.2, -1.15, -1.2, .55, .1, .65])
        if self.initialization == 'data':
            initial = np.median(z[mask], axis=0)
        elif self.initialization != 'physical':
            raise ValueError('Unknown initialization')
        rows = np.arange(len(z))

        def objective(theta):
            center, slope = theta[:d], np.exp(theta[d:])
            logits = (z - center) * slope
            logp = np.where(mask, log_expit(logits).sum(axis=-1), -100.)
            best = logp.argmax(axis=1)
            logp = logp[rows, best]
            p = np.exp(logp).clip(1e-12, 1. - 1e-10)
            loss = -(y * logp + (1. - y) * np.log1p(-p)).mean()
            # Analytic derivative through max pooling; ties are deterministic.
            selected = logits[rows, best]
            q = expit(-selected)
            weight = (1. - y) * p / (1. - p) - y
            weight[~mask.any(axis=1)] = 0.
            d_center = (weight[:, None] * (-slope * q)).mean(axis=0)
            d_slope = (weight[:, None] * selected * q).mean(axis=0)
            reg = 1e-4
            loss += reg * (np.sum((center - initial) ** 2) + np.sum((theta[d:] - 2.) ** 2))
            gradient = np.r_[d_center + 2*reg*(center-initial),
                             d_slope + 2*reg*(theta[d:]-2.)]
            return float(loss), gradient

        bounds = [(-8., 8.)] * d + [(np.log(.5), np.log(100.))] * d
        fits = [
            minimize(objective, np.r_[initial, np.full(d, scale)], method='L-BFGS-B',
                     jac=True, bounds=bounds, options={'maxiter': 200, 'ftol': 1e-9})
            for scale in (2., 2.8)
        ]
        valid = [f for f in fits if np.isfinite(f.fun) and np.isfinite(f.x).all()]
        if not valid:
            raise RuntimeError('Soft morphology optimization did not yield a finite model.')
        best = min(valid, key=lambda f: f.fun)
        self.theta_ = best.x
        self.classes_ = np.array([0, 1])
        self.optimization_success_ = bool(best.success)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, 'theta_')
        z, mask = soft_inputs(candidate_array(X))
        d = z.shape[-1]
        if not len(z):
            return np.empty((0, 2))
        logp = log_expit((z-self.theta_[:d]) * np.exp(self.theta_[d:])).sum(axis=-1)
        p = np.exp(np.where(mask, logp, -100.)).max(axis=1)
        return np.column_stack([1.-p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)

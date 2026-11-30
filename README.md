# Sensor predictive diagnosis

## Real data: contamination model

The real-data workflow uses the raw ADC archives in Git LFS and the existing
physical-rule auto-labels. The binary classifier compares the baseline
histogram gradient boosting model, histogram boosting with extended envelope
shape features, CatBoost with extended and cross-channel features, and their
equal-weight ensemble. Model and decision threshold are selected exclusively
on grouped training out-of-fold predictions. Other defect classes retain their
existing labeling and multiclass workflow.

### Reproduce

```bash
git lfs install
git lfs pull
python -m pip install -r requirements-real.txt
python -m src.feature_extraction.real_feature_extractor
python -m unittest discover -s tests -v
```

Then run all cells of `notebooks/01_real_multiclass_classification.ipynb`.
Regenerate the feature CSV after changing the extractor; old CSV files do not
contain the new measurements. The notebook writes a classification report with
the holdout F1, precision, recall, AP, confusion matrix, and training CV trials.

On the original four holdout archives (18, 20, 26 and 27 August 2026), the
validated ensemble improved F1 from 0.6621 to 0.7266. The labels and physical
thresholds are unchanged. This is agreement with rule-generated labels, not
independent confirmation of real contamination; the reused holdout is not
prospective validation. Only Ideal and Contamination have enough independent
archive support for the binary comparison.

The integration check used Python 3.12, NumPy 2.5.5, pandas 3.1.1,
SciPy 1.18.1, scikit-learn 1.9.1 and CatBoost 1.2.10. Exact metrics
may vary slightly across library versions.

Cross-channel timing features assume a common acquisition time origin. The
reference ADC amplitudes are frozen calibration values from the existing
configuration; if recalibrated, use training archives only.

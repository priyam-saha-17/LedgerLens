# AML v2 training and compatibility

Reference: [AML Prediction by Gaurav Bhattacharya, Kaggle version 5](https://www.kaggle.com/code/gbiamgaurav/aml-prediction), Apache-2.0.

This implementation adopts log amounts, calendar features, ordinal encoding,
robust scaling, depth/learning-rate tuning, and minority oversampling from the
reference. It excludes `Laundering_type`, which remained in the reference's
predictors despite encoding the target meaning. It also excludes raw account
IDs, which cannot be supplied consistently from the statement interface.

The notebook's later model comparison splits an already SMOTE-resampled matrix.
This implementation retains natural-prevalence chronological evaluation rows.
SMOTENC, rather than ordinary SMOTE, preserves nominal categorical values and
runs only on training data. Tuning fits preprocessing and sampling inside each
temporal CV fold. The notebook's absolute year is omitted; month/day/week and
cyclical hour/weekday features are shared by training and inference.

The full 9,504,852-row source file is used with the same temporal boundaries as
v1. A 300,000-row training-only sample runs the nine-setting grid with two
temporal CV folds. Final candidates fit all 5,705,821 original training rows:
one with categorical-safe oversampling and one with class weighting. The first
validation window chooses the candidate and stops boosting early. A separate
second validation window chooses the operating threshold. No synthetic rows
enter either validation window or the test set. Four subsequent one-hot
depth/weight ablations also use all original training rows and the same
validation windows. Current measurements are in [AML v2 results](aml-v2-results.md).

The notebook reproduction reports its 87% recall goal. A subsequent validation-
selected encoder/depth/weight ablation compares deeper one-hot XGBoost variants
with the ordinal/SMOTENC candidates. The final artifact uses the calibration-F1
threshold, preserving the previous application's threshold-selection objective;
the 87% recall point remains a diagnostic because it can generate excessive
false alerts. The same historical test has already been inspected and is a
reused benchmark, not a new independent evaluation. Scores remain uncalibrated.

## Reproduce

```sh
.venv/bin/python -m scripts.train_aml_v2 --csv data/SAML-D.csv --output-dir .runtime/aml-v2-run
.venv/bin/python -m scripts.refine_aml_v2
.venv/bin/python -m scripts.compare_aml_models --candidate .runtime/aml-v2-refined/aml.joblib
.venv/bin/python -m scripts.promote_aml --candidate-dir .runtime/aml-v2-refined
.venv/bin/python -m scripts.backfill_aml
.venv/bin/python -m pytest -q tests
```

The stable artifact remains `models/aml.joblib`. Its required dictionary keys
remain `model`, `preprocessor`, `threshold`, and `features`; schema/version
metadata is additive. It contains native sklearn preprocessing and an XGBoost
estimator, not the training sampler. Inference uses the bundle's feature list;
old eight-feature bundles continue to work. Changes to the on-disk artifact
invalidate the loader cache automatically in the updated adapter.

Deploy `ledgerlens/aml.py` and `ledgerlens/aml_features.py` with the new bundle.
The adapter preserves the transaction-level API response and records the same
input evidence. Missing printed times remain absent in that evidence; the
preprocessor applies its training-fitted numeric imputer for prediction.

Promotion checks real inference and serialization, then replaces the artifact
atomically. The previous bundle is retained at `models/archive/aml-v1.joblib`.
Financial extraction, transaction classification, and incident transitions are
unchanged. Re-scoring records a new model version and preserves earlier
assessments and incident histories. It does not automatically close old alerts.

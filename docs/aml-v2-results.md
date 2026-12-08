# AML v2 measured results

The stable `models/aml.joblib` has been replaced using the notebook-inspired
pipeline described in [AML v2 training](aml-v2-training.md). It processed the
full 9,504,852-row file, retained 5,705,821 original training rows, and evaluated
on the same 1,898,141-row chronological test benchmark as v1.

The notebook adaptation tested ordinal encoding, robust scaling, calendar and
cyclical features, XGBoost grid tuning, and training-only SMOTENC. That candidate
did not improve ranking. Four additional encoder/depth/weight ablations were
compared on the first validation window. The selected model uses one-hot
encoding, numeric imputation/robust scaling, depth 8, learning rate 0.08, class
weight 991.8347, and early stopping at best iteration 50 (51 prediction rounds).
It has 18 input features expanding to 82 encoded columns. SMOTENC was evaluated
but is not used by the final model.

The threshold is 0.9711941481, selected by maximum F1 on the second validation
window. No test labels choose the candidate or threshold. The historical test
has, however, already been inspected during development; this is a reused
benchmark rather than a new independent evaluation.

| Measure | v1 | v2 |
| --- | ---: | ---: |
| Average precision | 0.09239 | 0.09823 |
| ROC-AUC | 0.81003 | 0.80986 |
| Precision | 57.77% | 100.00% |
| Recall | 8.01% | 7.72% |
| F1 | 0.14063 | 0.14342 |
| True positives | 171 | 165 |
| False positives | 125 | 0 |
| False negatives | 1,965 | 1,971 |

This is a modest ranking/F1 improvement and a precision-oriented operating
point. It does not solve low recall, and 100% benchmark precision is not a claim
of real-world precision. At a calibration target of 87% recall, v2 reaches
89.37% test recall but alerts on 55.37% of transactions with only 0.182%
precision. That high-recall setting is reported as a diagnostic and is not
the deployed threshold.

The reference notebook retained label-derived `Laundering_type` in its features
and later split data after SMOTE; those steps can inflate scores. Neither is
replicated. Further substantial gains will likely require account/network
history and a separately validated inference feature strategy, rather than
reproducing that leakage or adjusting a threshold alone.

![Precision–recall and alert-volume comparison](../reports/aml-model-comparison.png)

## Compatibility and deployment

- Required joblib dictionary keys are unchanged: `model`, `preprocessor`,
  `threshold`, `features`. Schema metadata is additive.
- The adapter supports both v1 and v2, shares feature engineering with training,
  and invalidates its model cache when the artifact changes.
- Cold inference succeeds without importing the training-only imbalanced-learn
  package. Missing printed time and unknown payment types are supported.
- All 35 tests pass. The metrics API serializes successfully, existing uploads
  have been re-scored, and repeated scoring does not duplicate incidents.
- Extraction, financial calculations, classification, database logic, API code,
  and `classifier.joblib` match the previously pushed versions byte for byte.
- Original assessments and incident histories are preserved. The rollback
  model is at `models/archive/aml-v1.joblib`.

Machine-readable reports: `reports/aml-metrics.json`,
`reports/aml-model-comparison.json`, `reports/aml-notebook-review.json`,
`reports/aml-v2-api-smoke.json`, and `reports/aml-v2-regression-scope.json`.

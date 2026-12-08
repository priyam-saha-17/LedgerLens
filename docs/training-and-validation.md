# Training and validation

Synthetic generator: https://github.com/mbazouz/synthetic-bank-dataset
Pinned commit: `7418fa18ebc261c81a0133ead633d63e84a03cf9`.
The user confirmed this is an educational/noncommercial prototype and approved
Indian localisation. The upstream PolyForm Noncommercial licence still applies;
commercial use requires a separate licence. The upstream checkout is ignored
by this repository; retain its LICENSE and NOTICE when redistributing it.

Reproduce the classification data:

```sh
git clone https://github.com/mbazouz/synthetic-bank-dataset.git vendor/synthetic-bank-dataset
git -C vendor/synthetic-bank-dataset checkout 7418fa18ebc261c81a0133ead633d63e84a03cf9
PYTHONPATH=vendor/synthetic-bank-dataset .venv/bin/python -m bank_gen.main --country uk --customers 120 --start 2024-01-01 --end 2024-12-31 --seed 4242 --output data/generated/upstream --format csv
.venv/bin/python -m scripts.build_training_data
.venv/bin/python -m scripts.train_classifier
```

The adapter uses upstream semantic gold labels, adds Indian narrations and
missing Level 1 scenarios, and uses a documented synthetic amount scale. It is
not a validated Indian banking simulator. Customer splits prevent the same
customer appearing in training and evaluation; one narration family is also
withheld. Synthetic evaluation informed model refinement, so metrics are
development metrics. The initial failed template-dependent baseline is kept
in `reports/classification-baseline-metrics.json`. The final small model uses
seven explicit narration concepts, direction and log amount, so perfect
synthetic scores are expected to overstate generalisation. Independent
human-labelled statement evaluation is still required.

AML data: https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml

```sh
.venv/bin/python -m scripts.download_saml
.venv/bin/python -m scripts.train_aml --csv data/SAML-D.csv
```

The downloader resumes byte ranges, validates the complete ZIP's member CRCs,
and only then extracts the CSV. No AML model is trained on the partial archive.
The trainer uses the full input, a chronological train/validation/test split,
class weighting, and a threshold selected on validation only. Target,
laundering typology, and account IDs are excluded from input features. Reports
include PR-AUC, precision, recall, F1, ROC-AUC, false-positive/alert rates,
confusion counts, class prevalence, time boundaries, and source hash.

The command above retains the original v1 baseline for reproducibility. For
the notebook-inspired retraining pipeline, use `scripts.train_aml_v2`, then
`scripts.refine_aml_v2`; see [AML v2 training and compatibility](aml-v2-training.md)
for the full evaluation and atomic-promotion commands. The original notebook's
label-derived field and oversampled test split are excluded. The inference
bundle retains its original required dictionary keys and stable joblib path.


## Executed notebooks

See [international inputs and notebook reproduction](international-statements.md) for the executed notebooks, shared features, and current measured limitations. Training is optional for running the app; model bundles are included.

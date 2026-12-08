# LedgerLens

Local Level 1 bank-statement analysis prototype for the supplied challenge.
Python/FastAPI + React/Vite + XGBoost, with SQLite locally and PostgreSQL for
deployment. Financial arithmetic uses integer source-currency minor units.
This is a working prototype, not an automated
credit-decision system.

## Deploy

See [Render + Neon deployment](docs/deploy-render-neon.md). The repository includes
a Dockerfile, a separate LedgerLens Render Blueprint, PostgreSQL storage and
bundled demonstration statements. Use resources dedicated to LedgerLens.

## Run

From this directory:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# macOS: XGBoost also requires `brew install libomp`
npm install --prefix web
npm run build --prefix web
.venv/bin/python -m uvicorn ledgerlens.api:app --host 127.0.0.1 --port 8765
```

Open <http://127.0.0.1:8765>. API documentation: <http://127.0.0.1:8765/docs>.
The current workspace already has its environment, trained classifier, and built
frontend. The bundled Codex Python 3.12 runtime was used during development.
`requirements-lock.txt` records the project-installed packages; base PDF/pandas
dependencies came from the bundled runtime and are listed in requirements.txt.

For frontend development, `npm run dev --prefix web` starts port 5174 and
proxies API requests to port 8765. Rebuild and restart the backend after changing
frontend output or replacing model feature code/artifacts.

## Implemented flows

- Upload AgamiAI Digital Type 1 / Type 2 PDFs, CSV, XLSX, or JSON.
- Preserve statement ID, page, row, table bounding box, and original cells.
- Reject ambiguous financial values and show failed rows/pages explicitly.
- Check every running-balance step and opening + credits - debits = closing.
- Predict eight classes with a small XGBoost model; show score and evidence.
- Correct categories with a reason; retain original predictions and all edits.
- Recalculate monthly credits/debits, estimated income, obligations, cash flow,
  and observed balance trends, with transaction-level breakdowns.
- Pair refunds/reversals only with an exact opposing amount, shared reference,
  and compatible date; ambiguous pairs remain unpaired.
- Detect repeated file hashes and flag overlapping account statement periods.
  Indicators are per statement, so overlaps are not silently aggregated twice.
- Create persistent review incidents; investigate, resolve, close, and reopen
  with a mandatory note and audit history.
- Display measured classification and AML reports when their artifacts exist.

## Data and training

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
`scripts.refine_aml_v2`; see [AML v2 training and compatibility](docs/aml-v2-training.md)
for the full evaluation and atomic-promotion commands. The original notebook's
label-derived field and oversampled test split are excluded. The inference
bundle retains its original required dictionary keys and stable joblib path.

## Verification

```sh
.venv/bin/python -m scripts.validate_samples
.venv/bin/python -m pytest -q tests
npm run build --prefix web
```

See reports/ for source extraction, measured model results and test logs.

## Current boundaries

- Digital tables support shared multilingual headings and configurable column maps.
  Local Tesseract reconstructs ruled scanned tables. Synthetic Arabic digital and
  scanned AED statements are validated; other layouts and poor scans require review.
- Missing amounts, including a failed withdrawal in sample Type 2, remain
  explicit unresolved source content. A discrepancy does not prove fraud.
- Period endpoints and no-transaction months cannot establish complete coverage.
- Account ownership cannot be proven from a SELF narration; transfers are
  review candidates. Narration classes do not prove genuine sustainable income.
- Estimated income is qualifying salary/business credits after exclusions,
  not a guaranteed sustainable-income estimate. Observed balances are not
  daily-average balances. Thresholds for review rules are prototype settings.
- Source PDFs and the SQLite database persist locally under data/. No login,
  multi-user isolation, encryption-at-rest, or hosted deployment is implemented.
  Bind to localhost for this prototype.
- Currency comes from the document or explicit confirmation. Amounts use exact
  source-currency minor units, with no FX conversion. Missing countries remain
  unknown on new statements. Legacy INR records retain their declared India scope.
  Indian domestic transfer
  rails (UPI/NEFT/RTGS/IMPS/NACH/ECS) map to the model's ACH category. These
  mappings and any missing time or unknown payment type remain visible per row.
  The model score and saved validation threshold are persisted; threshold
  breaches create model-versioned incidents, with repeated scoring preserving
  existing closed incident states. Existing uploads can be scored with
  `python -m scripts.backfill_aml` or POST `/api/statements/{id}/aml-score`.
- Cross-statement consolidation and missing-period coverage across many
  uploads need additional work; current dashboards analyse one statement.

## Executed model notebooks and international statements

Customer IDs and batch statement uploads are supported in the upload screen.
See [customer statements](docs/customer-statements.md) for limits, grouping,
duplicate handling and API usage.

Both [classification](notebooks/01_transaction_classification.ipynb) and
[AML risk](notebooks/02_aml_risk.ipynb) notebooks retain executed cells, metrics,
plots, model export checks and application inference examples. They export the
existing `models/classifier.joblib` and `models/aml.joblib` dictionary contracts.
See [international input and notebook notes](docs/international-statements.md)
for OCR setup, supported inputs, limitations and reproduction commands.

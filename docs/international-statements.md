# Shared notebooks and international statement inputs

## Training records

`notebooks/01_transaction_classification.ipynb` and `02_aml_risk.ipynb` contain
executed code cells, saved tables/plots, feature previews, metrics, atomic exports
and reload checks. `reports/notebook-validation.json` records execution coverage.
Run from the repository root after installing `requirements.txt`:

```sh
.venv/bin/python -m scripts.execute_model_notebooks
```

This retrains and replaces the primary joblib artifacts, archiving their prior
versions once under `models/archive/*-before-notebooks.joblib`. The full SAML-D CSV
and generated classification CSV are needed locally; they are not bundled in Git.
The notebooks share feature functions with application inference. There is one
statement-upload flow. Laundering typology and raw account IDs are excluded from
both training and inference. The Kaggle reference's leaked field and oversampled
test split are not reproduced. Historical tuning results are labelled as such.

The classification notebook trains all synthetic training rows and evaluates
customer-separated holdouts. Its perfect synthetic scores are not real-bank
validation. The AML notebook reads all 9,504,852 SAML-D rows, trains on the earlier
60% of distinct timestamps, uses subsequent selection/calibration windows, and
reports the final temporal holdout. At its maximum-calibration-F1 threshold, the
current test recall is 7.72%, precision 100%, PR-AUC 0.0982. A high-recall operating
point is also shown with its false-positive cost. These reused synthetic holdouts
are development benchmarks, not independent production validation.

## Currency and amount handling

Upload PDF, CSV, XLSX or JSON through the existing screen. Currency may be an ISO
code or a recognized unambiguous symbol/name, including AED, USD, INR, US$, ₹,
د.إ., €, £. Ambiguous `$`, `¥`, `Rs` and `Dhs` need an explicit ISO confirmation;
the application does not infer nationality from a symbol. Conflicting currency
metadata is rejected. Monetary values use exact Decimal parsing and ISO currency
precision (including zero-decimal JPY and three-decimal KWD). Arabic-Indic digits,
Arabic decimal/group separators, Indian grouping, and decimal-comma formats are
handled. `number_locale: "decimal_comma"` can explicitly select that convention.
Use decimal strings for structured amounts to preserve precision.

The legacy `*_paise` JSON keys remain unchanged for compatibility; they contain
integer **minor units of the account currency**, not necessarily Indian paise.
Transactions additionally expose `*_minor` aliases. The account includes
`currency`, `minor_unit`, `currency_source`, and `schema_version`. Dashboard tiles
format the selected account currency and precision. No currency conversion or
aggregation across currencies is performed. Mixed row/account currencies require
review rather than implicit conversion.

For structured account metadata use `opening_balance` and `closing_balance` as
decimal strings, or existing integer `opening_balance_paise`/`closing_balance_paise`.
New uploads retain missing countries and transaction times as unknown. If the
document does not state a country, the optional bank-country input can supply it.
Only the account side of a new transaction inherits the documented bank country;
counterparty location remains unknown unless supplied. The adapter represents
unspecified payment/received currency using account billing currency, with that
assumption exposed in the evidence; this does not prove actual counterparty FX.
AML evidence records currency, geography, time and payment-type mappings. Currency
categories absent from SAML-D are encoded as unknown. INR review-rule defaults do
not silently become AED/USD thresholds: other currencies require explicit
`risk_thresholds.large_cash_credit`/`low_balance` major-unit amounts for comparable rules.

## Language and local OCR

Unicode source text is retained. Shared aliases recognize English, Arabic and
selected Hindi labels; `column_map` can map other source headings to canonical
fields. Shared financial phrase normalization covers common Arabic/Hindi and a
few French/Spanish concepts. Unmapped non-English narrations require analyst
review. This is not universal translation or validated support for every language.

Digital Arabic extraction handles visual-order glyph storage. Image-only PDFs
use local Tesseract, ruled-table reconstruction and per-cell OCR fallback. Numeric
cells with confidence below 85 are retained as extraction errors, not silently
accepted. Reconciliation still checks every accepted running balance and the
opening/closing totals. Confidence and reconciliation do not guarantee perfect
OCR, especially where errors cancel. Unruled/complex tables and low quality scans
can remain unsupported or partial and require source review.

Install the Tesseract executable (`brew install tesseract` on macOS). English,
Arabic and Hindi `tessdata_fast` packs are included under `models/ocr/tessdata/`;
they come from https://github.com/tesseract-ocr/tessdata_fast (Apache-2.0).
Auto OCR uses `ara+eng`; the upload language selector also supports English and
Hindi. To add another language, install its compatible `.traineddata` file there
and specify `ocr_languages` in the metadata. Additional language packs do not
automatically add semantic heading/narration support: provide a `column_map` and
validate representative documents.

`scripts/make_international_fixtures.py` generates synthetic Arabic digital and
scanned AED PDFs. The end-to-end regression test checks upload, exact amounts,
reconciliation, original Arabic narration, classifier output, KPI totals and AML
scoring using an isolated database. No real customer statement is in notebook
outputs. The scan fixture uses Latin monetary digits; Arabic-Indic digit parsing
is separately validated in the digital fixture and unit tests. Broad real-world
Arabic OCR accuracy has not been measured.

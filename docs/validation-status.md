# Validation and remaining work

The application is a local prototype with measured limitations, not a completed
validated India AML solution.

## Digital extraction

Compared to public AgamiAI annotations:

| Sample | Source rows | Accepted rows | Exact date/debit/credit/balance fields |
| --- | ---: | ---: | ---: |
| Digital Type 1, 00001 | 162 | 162 | 648 / 648 |
| Digital Type 2, 00001 | 161 | 160 | 640 / 640 on accepted rows |

Type 2 includes one failed withdrawal with no printed amount. JSON annotations
encode it as zero, but the extractor does not invent a zero from a blank PDF
cell. Its raw row and processing error are retained. This gives 99.38% accepted
row coverage for that sample, with explicit unresolved content.

These two synthetic samples do not establish general OCR accuracy. Local OCR
was exercised and retained 142 text boxes on the first Type 1 page. Scanned
table reconstruction still requires implementation and validation before
automatic financial ingestion.

Type 1 contains 20 running-balance discrepancies and a closing reconciliation
difference of INR 27,987.73. The extracted amounts match the annotation; the
source itself does not reconcile. Figures therefore remain provisional.

## Classification

The approved upstream generator produced 100,997 transactions. The Indian
narration adapter and extra Level 1 scenarios produced 107,957 labelled rows.
The initial TF-IDF template baseline scored macro-F1 0.701 on the held-out
customer split and 0.160 on unseen narrations. After constraining the model to
stable, explicitly engineered narration concepts, scores are 1.0 on these
synthetic development checks. The test informed refinement and is not an
independent final evaluation. Semantic concepts closely mirror generation
rules, so the score cannot be advertised as real banking accuracy.

The next classification validation should use an independent human-labelled
statement set, with ambiguous income and ownership labels reviewed by analysts.
The dashboard retains predictions, confidence scores, analyst corrections,
and original evidence to support that work.

## AML v1 baseline (historical results)

The complete 202,528,964-byte Kaggle ZIP was downloaded and CRC-checked before
training. It contains 9,504,852 rows. The temporal split used 5,705,821 training,
1,900,890 validation and 1,898,141 test transactions. Labels, typologies and raw
account IDs were excluded from model inputs.

At the validation-F1-selected threshold, held-out performance was:

| Measure | Result |
| --- | ---: |
| PR-AUC / average precision | 0.0924 |
| ROC-AUC | 0.8100 |
| Precision | 57.77% |
| Recall | 8.01% |
| F1 | 0.1406 |
| False positives | 125 |
| False negatives | 1,965 |
| True positives | 171 |

This model misses most labelled suspicious transactions. A higher ROC-AUC does
not offset that limitation. Its score is not a calibrated fraud probability.

The full data includes just 73 transactions with both countries India and both
currencies Indian rupee, including two positives. That cannot support a useful
India-only performance estimate. India is accepted as the user-declared scope;
INR is extracted from the statement's account metadata. Those facts do not fix
the model's training-domain mismatch. The user explicitly approved full-dataset training with India-specific
inference despite that limitation. ML inference is now enabled: both locations
use the declared domestic India scope, both currencies use parsed INR, and
domestic transfer rails map to ACH as an explicit compatibility adapter. The
model score, threshold, source features and mappings are retained per row.
Threshold breaches create persisted potential-AML incidents. Missing printed
times remain missing; unknown payment types use encoder unknown handling.
Neither condition is concealed as extracted source evidence.

Statement review rules run independently and create persisted incidents. They
identify review candidates, not confirmed fraud. Incident state transitions
and immutable audit entries are covered by integration checks.

## Product limitations

Remaining work includes scanned-table reconstruction, independent extraction
and classification evaluation, stronger causal/graph AML features and
India-relevant data, and reviewed cross-statement consolidation. The prototype
currently computes each statement separately and flags overlaps rather than
summing them. It supports basic recurring income/obligation identification,
not a validated sustainable-income estimator or lender eligibility decision.

The AML artifact has subsequently been replaced by v2. See
[AML v2 measured results](aml-v2-results.md) for the current model and comparison.

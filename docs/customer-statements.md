# Customer statements

The upload form requires a customer ID and account holder’s name and accepts 1–20 files in one submission,
up to 30 MB per file. A customer ID can be new or selected from existing IDs.
Use the same ID on later uploads to add statements to that customer. Customer IDs
are entered explicitly; they are not guessed from PDF filenames or holder names.

The primary dashboard selector lists customer IDs. A second selector lists the
selected customer's statements by printed period, currency and account suffix.
Financial totals, reconciliation, categories and source links refer to the selected
statement. Statements with overlapping periods or different currencies are not
automatically summed. Incidents can be filtered by customer ID.

Each selected file gets its own result. Valid files are saved even if another file
fails. Correct the failed file and retry; repeated successful files are recognized
as duplicates for that customer. The same file assigned to another customer has
separate statement, transaction and review records. This is data grouping, not
authentication or proof that the customer owns an account.

## API

- `POST /api/statements/batch`: multipart `customer_id`, `account_holder_name` and repeated `files`.
  Optional currency, country, language and account_json apply to every selected
  file; leave overrides blank when documents carry different currencies or metadata.
- Response includes uploaded/duplicates/failed counts and a per-file `results`
  array, with statement_id on success or error on failure. HTTP 200 may include
  file failures: clients must inspect the results. Invalid customer IDs or batch
  sizes reject the request with 422.
- `GET /api/customers`: customer IDs, statement/transaction counts and currencies.
- `GET /api/statements`: each statement includes customer_id.
- `GET /api/incidents`: each incident includes customer_id.
- The existing single-file endpoint accepts optional customer_id. Older clients
  that omit it remain compatible and use the explicit `UNASSIGNED` group.

SQLite startup migration adds customers and customer links without removing old
records. Existing statements without a customer are assigned to `UNASSIGNED`.
Models are scored before persistence; each statement and its incidents/assessments
are then written in a single database transaction.

`tests/test_customers.py` covers batch grouping, duplicate isolation, partial
failure/retry, invalid batches, failed scoring and migration. Browser verification
used a separate database on port 8766; the cleared main workspace was left empty.

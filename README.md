# LedgerLens

Upload bank statements, review cash flow and transaction categories, and track potential AML risks in one dashboard.

**[Open the live demo](https://ledgerlens-bq6s.onrender.com/)** · [Sample statements](data/samples) · [Model notebooks](notebooks)

The demo is public and uses a shared incident register. Use the supplied public or fictional samples rather than private financial documents. The free Render service may take a minute to wake up.

## Try it

1. Open the demo and click **Upload statement**.
2. Enter a **customer ID** and **account holder name**, then select one or more statements.
3. Review the **Overview**, inspect **Transactions**, and follow up on **Incidents**.
4. Open **How it works** to see the exact rules, models and technology used.

Supported uploads: PDF, CSV, Excel and JSON. Statements are grouped by customer ID; the dashboard shows the selected statement. Digital and scanned Arabic/AED fixtures are included alongside English/INR samples. Other languages and layouts may require review.

## Screenshots

Captured from the deployed app using the supplied demonstration statements.

### Overview

Money in, money out, net movement, monthly cash flow and items needing review.

![Overview dashboard](docs/screenshots/overview.png)

### Transactions

Search transactions, filter categories, open the source document and review predictions.

![Transaction review](docs/screenshots/transactions.png)

### Incidents

Review rule-based alerts and potential AML risks, update statuses and retain review history.

![Incident register](docs/screenshots/incidents.png)

### How it works

The extraction flow, exact technology stack, review rules and ML models.

![Rules and machine learning explanation](docs/screenshots/how-it-works.png)

## Run locally

Requires **Python 3.12**, **Node.js 22**, **Git** and **Tesseract OCR**. These commands are for macOS or Linux.

Install system dependencies:

```sh
# macOS
brew install tesseract libomp

# Ubuntu / Debian (use this instead of the macOS command)
sudo apt-get update
sudo apt-get install -y tesseract-ocr libgomp1
```

Clone and install:

```sh
git clone https://github.com/priyam-saha-17/LedgerLens.git
cd LedgerLens
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm ci --prefix web
npm run build --prefix web
```

Start the app:

```sh
source .venv/bin/activate
python -m uvicorn ledgerlens.api:app --host 127.0.0.1 --port 8765
```

Open **http://127.0.0.1:8765**. API docs: **http://127.0.0.1:8765/docs**. If that port is busy, choose another with `--port`.

The trained models and English/Arabic/Hindi OCR packs are included; no training or API key is needed. Local data is saved in `data/ledgerlens.db` using SQLite. To stop the server, press **Ctrl+C**.

## Stack and deployment

| Layer | Technology |
|---|---|
| Dashboard | React 19, Vite 6, plain CSS, Lucide icons |
| API | Python 3.12, FastAPI, Uvicorn |
| PDF and OCR | pdfplumber, pypdfium2, OpenCV, Tesseract, pytesseract |
| Models | XGBoost, scikit-learn preprocessing, joblib artifacts |
| Storage | SQLite locally; Neon PostgreSQL with psycopg for deployment |
| Hosting | Render Docker service; `render.yaml` Blueprint |

The Docker build serves the dashboard and API together. For your own deployment, create a separate Render service and Neon project, then set `LEDGERLENS_DATABASE_URL`. See the [Render + Neon setup guide](docs/deploy-render-neon.md) for the complete steps and public/protected access settings.

## Models and further reading

- [Transaction classification notebook](notebooks/01_transaction_classification.ipynb) — features, training, evaluation and saved outputs.
- [AML risk notebook](notebooks/02_aml_risk.ipynb) — preprocessing, model selection, threshold evaluation and saved outputs.
- [Training and data sources](docs/training-and-validation.md) — reproduction commands and licensing.
- [Customer and batch uploads](docs/customer-statements.md) · [Currencies, languages and OCR](docs/international-statements.md).

Model bundles are stored in `models/classifier.joblib` and `models/aml.joblib`. Financial calculations use integer minor units of the statement currency; currencies are not converted or combined. Alerts require analyst review and do not confirm fraud or money laundering. The models use synthetic training data and have not been independently validated for production use.

The upstream synthetic-data generator uses a **PolyForm Noncommercial** licence; this is an educational/noncommercial prototype. See the [training guide](docs/training-and-validation.md) before reusing its data commercially.

## Development checks

After activating the virtual environment:

```sh
python -m pytest -q
npm run build --prefix web
```

For frontend development, `npm run dev --prefix web` starts Vite at port 5174 and proxies API requests to the backend at port 8765.

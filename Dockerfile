FROM node:22-bookworm-slim AS dashboard
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    LEDGERLENS_UPLOAD_DIR=/tmp/ledgerlens-uploads
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 tesseract-ocr ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt
COPY ledgerlens/ ./ledgerlens/
COPY models/aml.joblib models/classifier.joblib ./models/
COPY models/ocr/ ./models/ocr/
COPY data/samples/ ./data/samples/
COPY reports/aml-metrics.json reports/classification-metrics.json reports/extraction-metrics.json ./reports/
COPY --from=dashboard /build/web/dist/ ./web/dist/
RUN useradd --create-home --uid 10001 ledgerlens && \
    mkdir -p data /tmp/ledgerlens-uploads && chown -R ledgerlens:ledgerlens /app /tmp/ledgerlens-uploads
USER ledgerlens
EXPOSE 10000
CMD ["sh","-c","exec uvicorn ledgerlens.api:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --no-access-log"]

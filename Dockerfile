# TokenLens API image (Phase 1: scaffold; the API serves /health now,
# full routes land in Phase 5).
FROM python:3.11-slim AS builder
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

FROM python:3.11-slim AS runtime
RUN useradd -m -u 10001 tokenlens
WORKDIR /app
COPY --from=builder /usr/local /usr/local
COPY prices.json data/sample_log.jsonl ./
USER tokenlens
EXPOSE 8000
CMD ["uvicorn", "tokenlens.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

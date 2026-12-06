# syntax=docker/dockerfile:1

FROM python:3.15-slim AS builder
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --upgrade pip setuptools wheel \
    && python -m pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.15-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MEDSLM_ENVIRONMENT=production \
    MEDSLM_MODEL_PROVIDER=vllm
WORKDIR /app

RUN groupadd --system --gid 999 medslm && useradd --system --uid 999 --gid medslm --home /app medslm
COPY --from=builder /wheels /wheels
COPY pyproject.toml README.md requirements-lock.txt ./
RUN WHEEL="$(ls /wheels/*.whl)" \
    && python -m pip install --no-cache-dir -r requirements-lock.txt \
    && python -m pip install --no-cache-dir --no-deps "${WHEEL}" \
    && rm -rf /wheels \
    && mkdir -p /app/logs /app/artifacts/models \
    && chown -R medslm:medslm /app

USER medslm
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3).read()" || exit 1
CMD ["python", "-m", "uvicorn", "medslm_foundry.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--access-log"]

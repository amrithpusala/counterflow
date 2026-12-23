# Counterflow simulation API (CPU). The checkpoint is not in the image: mount a run directory
# (tokenizer.json + model.pt, as scripts/train.py writes it) at /models/run.
#
#   docker build -t counterflow-api .
#   docker run --rm -p 8000:8000 -v $PWD/runs/phase2:/models/run:ro counterflow-api
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# dependencies first (cached unless the lock changes); torch comes from the CPU wheel index
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable

FROM python:3.12-slim
RUN useradd --uid 10001 --create-home cf
COPY --from=build /app/.venv /app/.venv
ENV PATH=/app/.venv/bin:$PATH \
    CF_RUN_DIR=/models/run \
    CF_DEVICE=cpu \
    PYTHONUNBUFFERED=1
USER cf
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["uvicorn", "counterflow.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]

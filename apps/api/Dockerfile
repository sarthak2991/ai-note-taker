FROM python:3.12-slim AS model-init

ENV PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir "huggingface_hub>=0.20,<1"


FROM python:3.12-slim AS source

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY packages/ai_kit /build/ai_kit
COPY apps/api /build/api

FROM source AS api

RUN pip install --no-cache-dir \
    "/build/ai_kit" \
    "/build/api"

COPY apps/api/alembic /app/alembic
COPY apps/api/alembic.ini /app/alembic.ini

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "ai_notes.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]


FROM source AS worker

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "/build/ai_kit[ml,document]" \
    "/build/api"

RUN useradd --create-home --uid 10001 appuser
USER appuser

CMD ["python", "-m", "ai_notes.worker"]

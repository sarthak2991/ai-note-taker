FROM python:3.12-slim AS model-init

ENV PIP_NO_CACHE_DIR=1

RUN pip install --no-cache-dir "huggingface_hub>=0.20,<1"


FROM python:3.12-slim AS dependency-manifests

WORKDIR /build

COPY packages/ai_kit/pyproject.toml /build/ai_kit/pyproject.toml
COPY apps/api/pyproject.toml /build/api/pyproject.toml


FROM dependency-manifests AS api-dependencies

ARG INSTALL_ML_DEPS=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN INSTALL_ML_DEPS="${INSTALL_ML_DEPS}" python -c "import os, tomllib; from pathlib import Path; projects = [tomllib.loads(path.read_text()) for path in (Path('/build/ai_kit/pyproject.toml'), Path('/build/api/pyproject.toml'))]; requirements = [requirement for project in projects for requirement in project['build-system']['requires'] + project['project']['dependencies'] if not requirement.startswith('ai-kit')]; include_ml = os.environ['INSTALL_ML_DEPS'].lower() in {'1', 'true', 'yes'}; requirements += [requirement for project in projects for requirement in project['project'].get('optional-dependencies', {}).get('ml', [])] if include_ml else []; print('\\n'.join(dict.fromkeys(requirements)))" > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt


FROM api-dependencies AS api

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY packages/ai_kit /build/ai_kit
COPY apps/api /build/api

RUN pip install --no-cache-dir --no-build-isolation --no-deps \
    "/build/ai_kit" \
    "/build/api"

COPY apps/api/alembic /app/alembic
COPY apps/api/alembic.ini /app/alembic.ini

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "ai_notes.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]


FROM dependency-manifests AS worker-dependencies

ARG INSTALL_ML_DEPS=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN INSTALL_ML_DEPS="${INSTALL_ML_DEPS}" python -c "import os, tomllib; from pathlib import Path; projects = [tomllib.loads(path.read_text()) for path in (Path('/build/ai_kit/pyproject.toml'), Path('/build/api/pyproject.toml'))]; base = [requirement for project in projects for requirement in project['build-system']['requires'] + project['project']['dependencies'] if not requirement.startswith('ai-kit')]; optional = [requirement for project in projects for requirement in project['project']['optional-dependencies']['document']]; include_ml = os.environ['INSTALL_ML_DEPS'].lower() in {'1', 'true', 'yes'}; optional += [requirement for project in projects for requirement in project['project']['optional-dependencies']['ml']] if include_ml else []; print('\\n'.join(dict.fromkeys(base + optional)))" > /tmp/requirements.txt \
    && pip install --no-cache-dir -r /tmp/requirements.txt


FROM worker-dependencies AS worker

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY packages/ai_kit /build/ai_kit
COPY apps/api /build/api

RUN pip install --no-cache-dir --no-build-isolation --no-deps \
    "/build/ai_kit" \
    "/build/api"

RUN useradd --create-home --uid 10001 appuser
USER appuser

CMD ["python", "-m", "ai_notes.worker"]

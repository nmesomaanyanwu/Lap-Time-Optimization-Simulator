FROM python:3.11-slim AS base

WORKDIR /app

COPY pyproject.toml .
RUN pip install --no-cache-dir .

FROM base AS runtime
COPY . .
RUN pip install --no-cache-dir -e .

ENTRYPOINT ["python", "-m", "scripts.train"]

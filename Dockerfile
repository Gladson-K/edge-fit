# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EDGEFIT_WEB_HOST=0.0.0.0 \
    EDGEFIT_WEB_PORT=8000 \
    EDGEFIT_WEB_JOB_DIR=/tmp/edgefit-jobs \
    EDGEFIT_WEB_MAX_UPLOAD_MB=512

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[web,quant]" \
    && groupadd --system edgefit \
    && useradd --system --gid edgefit --home-dir /app --shell /usr/sbin/nologin edgefit

USER edgefit

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3).read()"

CMD ["edgefit", "serve", "--host", "0.0.0.0", "--port", "8000", "--allow-public"]

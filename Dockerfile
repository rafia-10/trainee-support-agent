FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/opt/fastembed
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Download the embedding model at build time so the service needs no internet for it.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
COPY . .
RUN useradd -m app && chown -R app /srv /opt/fastembed
USER app
EXPOSE 3000
# Prod: Events API over HTTPS. One process, several threads; the job queue lives in Postgres.
CMD ["gunicorn", "-w", "1", "--threads", "8", "-b", "0.0.0.0:3000", "app.main:create_flask_app()"]

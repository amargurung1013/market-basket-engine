FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY etl ./etl
COPY mining ./mining
COPY app ./app
COPY static ./static
COPY AGENTS.md ./AGENTS.md

RUN mkdir -p /app/data \
    && python -m etl.pipeline \
    && python -m mining.engine

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

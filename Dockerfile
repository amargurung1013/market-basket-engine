FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

COPY config.py ./config.py
COPY etl ./etl
COPY mining ./mining
COPY ml ./ml
COPY plots ./plots
COPY app ./app
COPY static ./static
COPY AGENTS.md ./AGENTS.md

RUN mkdir -p /app/data /app/outputs \
    && python -m etl.pipeline \
    && python -m mining.engine \
    && python -m mining.analytics \
    && python -m ml.segmentation \
    && python -m plots.charts

EXPOSE 8000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

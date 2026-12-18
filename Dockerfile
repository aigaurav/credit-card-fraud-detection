# Serves the trained model. Train first (python main.py train) so models/ and reports/ exist.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libgomp: OpenMP runtime used by scikit-learn's gradient boosting
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY fraud_detection/ fraud_detection/
COPY dashboard/ dashboard/
COPY configs/ configs/
COPY main.py .
COPY models/ models/
COPY reports/ reports/
COPY data/sample/ data/sample/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/health || exit 1

CMD ["uvicorn", "fraud_detection.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PORT=7860 \
    AIRCRAFT_MODEL_DIR=/app/five-v17-models \
    TF_CPP_MIN_LOG_LEVEL=3

WORKDIR /app

COPY requirements.txt .
# kagglehub in requirements.txt is only for fetching the dataset, not needed here
RUN pip install --no-cache-dir flask gunicorn pillow numpy "tensorflow>=2.16"

COPY . .

EXPOSE 7860
# 1 worker on purpose: the model is loaded once per worker and TF is fat.
# long timeout because first request loads TF + both models (~30-60s cold).
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "--workers", "1", "--timeout", "300", "app:app"]

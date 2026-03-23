FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy both the service code AND the saved model
COPY app.py .
COPY model.pkl .

EXPOSE 5000

# 1 worker so lru_cache is shared across all requests
CMD ["gunicorn", "--workers=1", "--threads=4", "--bind=0.0.0.0:5000", "--timeout=120", "app:app"]

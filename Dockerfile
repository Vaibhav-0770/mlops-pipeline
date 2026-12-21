FROM python:3.14.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLOPS_RUNS_DIR=/model-store/runs

WORKDIR /app
COPY requirements-service.txt ./
RUN python -m pip install --no-cache-dir -r requirements-service.txt \
    && install -d -o 10001 -g 10001 /model-store/runs
COPY api.py registry.py train.py reviewed-feedback.json ./

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

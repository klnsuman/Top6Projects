FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY data ./data
ENV PYTHONPATH=/app/src
EXPOSE 8000
# 2 workers: each holds its own in-memory index. Scale horizontally behind a load balancer.
CMD ["uvicorn", "esearch.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

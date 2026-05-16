# CWE Vulnerability Detection — Two-Stage Inference Pipeline

FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY kb/ /app/kb/
COPY models/ /app/models/
COPY inference.py .

ENV MODELS_DIR=/app/models
ENV KB_DIR=/app/kb

# --stdin is part of ENTRYPOINT so it always applies.
# CMD provides the default format, which can be overridden.
ENTRYPOINT ["python", "inference.py", "--models-dir", "/app/models", "--kb-dir", "/app/kb", "--stdin"]
CMD ["--format", "human"]
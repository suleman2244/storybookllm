FROM python:3.12-slim

WORKDIR /app

# Install lightweight CPU-only dependencies (PyTorch CPU + FastAPI + tokenizers)
COPY requirements-space.txt .
RUN pip install --no-cache-dir -r requirements-space.txt

# Copy project source, web app, saved comparisons, and slim weights-only checkpoint
COPY src/ ./src/
COPY web/ ./web/
COPY artifacts/ ./artifacts/
COPY deploy/ ./deploy/
COPY phase2_mlx_lora/lora_config.yaml ./phase2_mlx_lora/lora_config.yaml

ENV PYTHONPATH=/app/src
ENV PORT=7860

EXPOSE 7860

CMD ["sh", "-c", "uvicorn web.server:app --host 0.0.0.0 --port ${PORT:-7860}"]

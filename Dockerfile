# Backend container for remote supervisor demos (Hugging Face Spaces / Render / Railway).
# Does NOT bundle raw WLASL100 dataset images (respects C-UDA non-redistribution terms).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PUBLIC_DEMO_MODE=1 \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-web.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt -r requirements-web.txt

COPY configs/ ./configs/
COPY src/ ./src/
COPY webapp/__init__.py webapp/app.py webapp/registry.py webapp/schemas.py ./webapp/
COPY webapp/routers/ ./webapp/routers/
COPY webapp/static/ ./webapp/static/
COPY results/ ./results/
COPY data/vocab.json data/manifest.csv ./data/
COPY data/mediapipe_models/ ./data/mediapipe_models/
COPY checkpoints/full/spoter_seed42/ ./checkpoints/full/spoter_seed42/

EXPOSE 7860
CMD ["sh", "-c", "uvicorn webapp.app:app --host 0.0.0.0 --port ${PORT:-7860}"]

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    KAVACH_MODEL_DIR=/app/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libjpeg62-turbo \
    zlib1g \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Pre-download official OpenCV Zoo YuNet (233 KB) + SFace Neural Face Recognition (38.7 MB) ONNX models
RUN mkdir -p /app/models && \
    curl -fsSL -o /app/models/face_detection_yunet_2023mar.onnx \
      https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx && \
    curl -fsSL -o /app/models/face_recognition_sface_2021dec.onnx \
      https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY crypto_core.py pipeline.py main.py ./

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"]

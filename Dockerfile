FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OCR_USE_GPU=false \
    PORT=8000 \
    UVICORN_WORKERS=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

ARG PADDLE_DEVICE=cpu
ARG PADDLE_VERSION=3.3.0
ARG PADDLE_CPU_INDEX=https://www.paddlepaddle.org.cn/packages/stable/cpu/
ARG PADDLE_GPU_INDEX=https://www.paddlepaddle.org.cn/packages/stable/cu118/

RUN python -m pip install --upgrade pip setuptools wheel \
    && sed '/^paddlepaddle[<>=]/d;/^paddlepaddle-gpu[<>=]/d' requirements.txt > /tmp/requirements-no-paddle.txt \
    && if [ "$PADDLE_DEVICE" = "gpu" ]; then \
        python -m pip install "paddlepaddle-gpu==${PADDLE_VERSION}" -i "${PADDLE_GPU_INDEX}"; \
    else \
        python -m pip install "paddlepaddle==${PADDLE_VERSION}" -i "${PADDLE_CPU_INDEX}"; \
    fi \
    && python -m pip install -r /tmp/requirements-no-paddle.txt \
    && rm -f /tmp/requirements-no-paddle.txt

COPY . .

EXPOSE 8000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT} --workers ${UVICORN_WORKERS}"]

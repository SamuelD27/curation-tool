# syntax=docker/dockerfile:1
# NeMo LoRA Image Curation Pipeline
# ==================================
# Multi-stage build for testing on Docker Hub
#
# Build: docker build -t nemo-pipeline .
# Run:   docker run --gpus all -v $(pwd)/input:/app/input -v $(pwd)/output:/app/output nemo-pipeline

FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    python3.10-dev \
    build-essential \
    g++ \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

WORKDIR /app

# Install PyTorch with CUDA and all dependencies in one layer to save space
COPY requirements_runpod.txt .
RUN pip install --upgrade pip wheel setuptools && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 && \
    pip install -r requirements_runpod.txt && \
    pip install git+https://github.com/TencentARC/GFPGAN.git || true && \
    rm -rf /root/.cache/pip/*

# Copy pipeline code
COPY pipeline_config.py .
COPY stage1_dedup.py .
COPY stage2_scoring.py .
COPY stage3_enhance.py .
COPY stage5_caption.py .
COPY run_pipeline.py .

# Create directories
RUN mkdir -p input output models

# Default command
CMD ["python", "run_pipeline.py"]

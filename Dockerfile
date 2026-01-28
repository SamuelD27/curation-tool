# syntax=docker/dockerfile:1
# NeMo LoRA Image Curation Pipeline
# ==================================
# RunPod-compatible image with SSH access
#
# Build: docker build -t nemo-pipeline .
# Run:   docker run --gpus all -p 22:22 -e PUBLIC_KEY="ssh-rsa ..." nemo-pipeline

FROM nvidia/cuda:12.4.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies including SSH server
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    python3.10-dev \
    build-essential \
    g++ \
    git \
    curl \
    wget \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    openssh-server \
    rsync \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# Configure SSH
RUN mkdir -p /var/run/sshd /root/.ssh && \
    chmod 700 /root/.ssh && \
    sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config && \
    sed -i 's/#PasswordAuthentication yes/PasswordAuthentication no/' /etc/ssh/sshd_config && \
    sed -i 's/#PubkeyAuthentication yes/PubkeyAuthentication yes/' /etc/ssh/sshd_config && \
    echo "AuthorizedKeysFile .ssh/authorized_keys" >> /etc/ssh/sshd_config

WORKDIR /app

# Install uv for faster pip installs
RUN pip install --no-cache-dir uv

# Copy requirements first for layer caching
COPY requirements_runpod.txt .

# Install PyTorch with CUDA and all dependencies
RUN uv pip install --system torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    uv pip install --system -r requirements_runpod.txt && \
    pip install git+https://github.com/TencentARC/GFPGAN.git || true

# Fix torchvision compatibility for basicsr/gfpgan/realesrgan
# These packages import from torchvision.transforms.functional_tensor which was removed in torchvision 0.21+
RUN TORCHVISION_PATH=$(python -c 'import torchvision; print(torchvision.__path__[0])') && \
    echo '# Compatibility shim for older packages\nfrom torchvision.transforms.functional import *\nfrom torchvision.transforms._functional_tensor import *' > $TORCHVISION_PATH/transforms/functional_tensor.py

# Copy ALL pipeline code
COPY pipeline_config.py .
COPY pipeline_utils.py .
COPY stage1_dedup.py .
COPY stage2_scoring.py .
COPY stage3_enhance.py .
COPY stage_vlm_judge.py .
COPY stage5_caption.py .
COPY run_pipeline.py .

# Copy scripts directory
COPY scripts/ ./scripts/

# Create directories
RUN mkdir -p input output models /workspace

# Copy startup script
COPY startup.sh /startup.sh
RUN chmod +x /startup.sh

# Expose SSH port
EXPOSE 22

# Use startup script as entrypoint
CMD ["/startup.sh"]

#!/bin/bash
# =============================================================================
# NeMo Pipeline - RunPod Startup Script
# =============================================================================
# This script runs when the pod starts. It:
# 1. Configures SSH access
# 2. Validates GPU availability
# 3. Checks network connectivity
# 4. Downloads models (with graceful fallback if network issues)
# 5. Keeps container running for SSH access
#
# Models are cached in /workspace/models so they persist across pod restarts
# =============================================================================

# Don't exit on error - we want graceful handling
set +e

echo "=============================================="
echo "NeMo Pipeline - Startup Script"
echo "=============================================="
echo "Started at: $(date)"
echo "=============================================="

# =============================================================================
# SSH SETUP (CRITICAL FOR RUNPOD)
# =============================================================================
echo ""
echo "[0/7] Setting up SSH access..."

# Create SSH directory
mkdir -p /root/.ssh /var/run/sshd
chmod 700 /root/.ssh

# Add public key from environment variable
if [ -n "$PUBLIC_KEY" ]; then
    echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    echo "  ✓ SSH key configured from PUBLIC_KEY env var"
elif [ -n "$SSH_PUBLIC_KEY" ]; then
    echo "$SSH_PUBLIC_KEY" > /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    echo "  ✓ SSH key configured from SSH_PUBLIC_KEY env var"
else
    echo "  ⚠ WARNING: No PUBLIC_KEY or SSH_PUBLIC_KEY provided!"
    echo "  SSH access will not work without a public key."
fi

# Generate host keys if they don't exist
if [ ! -f /etc/ssh/ssh_host_rsa_key ]; then
    ssh-keygen -A
    echo "  ✓ SSH host keys generated"
fi

# Start SSH daemon
/usr/sbin/sshd
if [ $? -eq 0 ]; then
    echo "  ✓ SSH daemon started on port 22"
else
    echo "  ✗ Failed to start SSH daemon"
fi

# Create directories
mkdir -p /workspace/models/huggingface
mkdir -p /workspace/models/torch
mkdir -p /workspace/models/cache
mkdir -p /workspace/models/insightface
mkdir -p /workspace/models/realesrgan
mkdir -p /workspace/models/gfpgan
mkdir -p /workspace/input
mkdir -p /workspace/output

# Set environment variables
export HF_HOME=/workspace/models/huggingface
export TORCH_HOME=/workspace/models/torch
export XDG_CACHE_HOME=/workspace/models/cache
export INSIGHTFACE_HOME=/workspace/models/insightface

# Reduce HuggingFace retry attempts to fail faster
export HF_HUB_DOWNLOAD_TIMEOUT=30
export HF_HUB_ENABLE_HF_TRANSFER=0

# GPU Validation
echo ""
echo "[1/7] Validating GPU..."
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version: {torch.version.cuda}')
    print(f'GPU count: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        mem = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f'    Memory: {mem:.1f} GB')
else:
    print('WARNING: No GPU detected!')
"

# Check network connectivity
echo ""
echo "[2/7] Checking network connectivity..."
NETWORK_OK=false
for host in huggingface.co github.com google.com; do
    if curl -s --head --connect-timeout 5 --max-time 10 https://$host >/dev/null; then
        echo "  ✓ Network OK (HTTPS to $host)"
        NETWORK_OK=true
        break
    fi
done

if [ "$NETWORK_OK" = false ]; then
    echo "  ⚠ Network connectivity issues detected"
    echo "  Models will be downloaded on first use when network is available"
    echo ""
    echo "  Trying to fix DNS..."
    # Try adding Google DNS
    printf "nameserver 8.8.8.8\nnameserver 8.8.4.4\n" > /etc/resolv.conf 2>/dev/null || true

    # Retry
    sleep 2
    if curl -s --head --connect-timeout 5 --max-time 10 https://huggingface.co >/dev/null; then
        echo "  ✓ DNS fixed, network now available"
        NETWORK_OK=true
    else
        echo "  ⚠ Still having network issues, skipping model downloads"
    fi
fi

# Install missing dependencies if needed
echo ""
echo "[3/7] Checking dependencies..."
pip install -q --no-cache-dir \
    qwen-vl-utils>=0.0.8 \
    sentencepiece \
    protobuf 2>/dev/null || echo "  Some dependencies skipped"

# Check and install GFPGAN if missing (with timeout)
python3 -c "import gfpgan" 2>/dev/null || {
    echo "  Installing GFPGAN (timeout 120s)..."
    timeout 120 pip install -q git+https://github.com/TencentARC/GFPGAN.git 2>/dev/null || echo "  GFPGAN install skipped"
}

# Skip Flash Attention installation at startup - it takes too long to compile
# If needed, it will use eager attention fallback or can be installed manually
python3 -c "import flash_attn; print('  ✓ Flash Attention available')" 2>/dev/null || {
    echo "  ⚠ Flash Attention not available (will use eager attention fallback)"
}

# Only download models if network is available
if [ "$NETWORK_OK" = true ]; then
    # Download CLIP model (for dedup and scoring)
    echo ""
    echo "[4/7] Downloading CLIP model (ViT-L/14)..."
    timeout 120 python3 -c "
import open_clip
print('Loading CLIP ViT-L/14...')
model, _, preprocess = open_clip.create_model_and_transforms('ViT-L/14', pretrained='openai')
print('CLIP model ready')
" 2>/dev/null || echo "  CLIP download skipped (will happen on first use)"

    # Download InsightFace models (face detection)
    echo ""
    echo "[5/7] Downloading InsightFace models (buffalo_l)..."
    timeout 120 python3 -c "
from insightface.app import FaceAnalysis
import os

os.makedirs('/workspace/models/insightface/models', exist_ok=True)
os.environ['INSIGHTFACE_HOME'] = '/workspace/models/insightface'

print('Loading InsightFace buffalo_l...')
app = FaceAnalysis(name='buffalo_l', root='/workspace/models/insightface')
app.prepare(ctx_id=0)
print('InsightFace models ready')
" 2>/dev/null || echo "  InsightFace download skipped (will happen on first use)"

    # Download YOLOv8 model (body detection)
    echo ""
    echo "[6/7] Downloading YOLOv8x model..."
    timeout 120 python3 -c "
from ultralytics import YOLO
print('Loading YOLOv8x...')
model = YOLO('yolov8x.pt')
print('YOLOv8x ready')
" 2>/dev/null || echo "  YOLOv8 download skipped (will happen on first use)"

    # Download Real-ESRGAN and GFPGAN models
    echo ""
    echo "[7/7] Downloading enhancement models..."
    timeout 60 python3 -c "
import os
import urllib.request

# Real-ESRGAN
model_dir = '/workspace/models/realesrgan'
model_path = os.path.join(model_dir, 'RealESRGAN_x4plus.pth')
if not os.path.exists(model_path):
    print('Downloading RealESRGAN_x4plus.pth...')
    url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
    os.makedirs(model_dir, exist_ok=True)
    urllib.request.urlretrieve(url, model_path)
    print('Real-ESRGAN model downloaded')
else:
    print('Real-ESRGAN model already exists')

# GFPGAN
model_dir = '/workspace/models/gfpgan'
model_path = os.path.join(model_dir, 'GFPGANv1.4.pth')
if not os.path.exists(model_path):
    print('Downloading GFPGANv1.4.pth...')
    url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth'
    os.makedirs(model_dir, exist_ok=True)
    urllib.request.urlretrieve(url, model_path)
    print('GFPGAN model downloaded')
else:
    print('GFPGAN model already exists')
" 2>/dev/null || echo "  Enhancement models download skipped (will happen on first use)"

else
    echo ""
    echo "[4-7/7] Skipping model downloads (network unavailable)"
    echo "  Models will be downloaded on first pipeline run"
fi

# Note about VLM models
echo ""
echo "=============================================="
echo "Note: Large VLM models (Qwen2.5-VL) will be"
echo "downloaded on first use during captioning."
echo "This can take 30-60 minutes for 72B model."
echo "=============================================="

# Pre-download Qwen2.5-VL if user wants (optional, takes a while)
if [ "${PRELOAD_VLM:-false}" = "true" ] && [ "$NETWORK_OK" = true ]; then
    echo ""
    echo "Pre-downloading Qwen2.5-VL-72B-Instruct..."
    python3 -c "
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
import torch

print('This may take 30-60 minutes...')
model_name = 'Qwen/Qwen2.5-VL-72B-Instruct'
print(f'Downloading {model_name}...')
processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map='auto',
    trust_remote_code=True,
)
print('VLM model ready')
del model
del processor
torch.cuda.empty_cache()
" || echo "VLM preload skipped (will download during captioning)"
fi

echo ""
echo "=============================================="
echo "Startup complete!"
echo "=============================================="
echo ""
echo "Workspace contents:"
ls -la /workspace/
echo ""
echo "Models cached:"
du -sh /workspace/models/* 2>/dev/null || echo "  (no models yet)"
echo ""
echo "GPU Memory:"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | \
    awk '{printf "  Used: %.1f GB / Total: %.1f GB\n", $1/1024, $2/1024}' || echo "  (nvidia-smi not available)"
echo ""

# =============================================================================
# READY FOR ACCESS
# =============================================================================
echo ""
echo "=============================================="
echo "Container Ready!"
echo "=============================================="
echo ""
echo "SSH Access:"
echo "  ssh root@<pod_ip> -p <port>"
echo ""
echo "Pipeline Usage:"
echo "  cd /app"
echo "  python run_pipeline.py --input /workspace/input --output /workspace/output"
echo ""
echo "VLM Judge (optional):"
echo "  python run_pipeline.py --enable-vlm-judge --input /workspace/input --output /workspace/output"
echo ""
echo "=============================================="

# Keep container running for SSH access
# This is required for RunPod - container must not exit
tail -f /dev/null

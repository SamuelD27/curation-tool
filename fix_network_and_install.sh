#!/bin/bash
# =============================================================================
# Quick fix script for RunPod network issues and GFPGAN installation
# Run this directly on your RunPod pod if startup had network problems
# =============================================================================

set -e

echo "=============================================="
echo "RunPod Network Fix & Dependency Installer"
echo "=============================================="

# Fix DNS - RunPod sometimes has DNS issues
echo "[1/5] Fixing DNS configuration..."
cat > /etc/resolv.conf << 'EOF'
nameserver 8.8.8.8
nameserver 8.8.4.4
nameserver 1.1.1.1
EOF
echo "  ✓ DNS configured"

# Wait a moment for DNS to propagate
sleep 2

# Test connectivity
echo ""
echo "[2/5] Testing network connectivity..."
if curl -s --connect-timeout 10 https://huggingface.co > /dev/null; then
    echo "  ✓ Network OK (reached huggingface.co)"
else
    echo "  ✗ Still having issues. Trying with proxy settings..."
    # Some RunPod instances need explicit proxy
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    if curl -s --connect-timeout 10 https://huggingface.co > /dev/null; then
        echo "  ✓ Network OK after clearing proxy"
    else
        echo "  ⚠ Network still problematic, but continuing anyway..."
    fi
fi

# Install GFPGAN
echo ""
echo "[3/5] Installing GFPGAN..."
pip install --no-cache-dir basicsr facexlib || true
pip install --no-cache-dir git+https://github.com/TencentARC/GFPGAN.git
echo "  ✓ GFPGAN installed"

# Verify GFPGAN
python3 -c "import gfpgan; print('  ✓ GFPGAN import OK')"

# Install any other missing deps
echo ""
echo "[4/5] Installing additional dependencies..."
pip install --no-cache-dir \
    qwen-vl-utils>=0.0.8 \
    sentencepiece \
    protobuf \
    bitsandbytes>=0.42.0 2>/dev/null || echo "  Some optional deps skipped"

# Download enhancement models
echo ""
echo "[5/5] Downloading enhancement models..."
python3 << 'PYEOF'
import os
import urllib.request

# Real-ESRGAN
model_dir = '/workspace/models/realesrgan'
model_path = os.path.join(model_dir, 'RealESRGAN_x4plus.pth')
if not os.path.exists(model_path):
    print('  Downloading RealESRGAN_x4plus.pth...')
    url = 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth'
    os.makedirs(model_dir, exist_ok=True)
    urllib.request.urlretrieve(url, model_path)
    print('  ✓ Real-ESRGAN model downloaded')
else:
    print('  ✓ Real-ESRGAN model exists')

# GFPGAN
model_dir = '/workspace/models/gfpgan'
model_path = os.path.join(model_dir, 'GFPGANv1.4.pth')
if not os.path.exists(model_path):
    print('  Downloading GFPGANv1.4.pth...')
    url = 'https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth'
    os.makedirs(model_dir, exist_ok=True)
    urllib.request.urlretrieve(url, model_path)
    print('  ✓ GFPGAN model downloaded')
else:
    print('  ✓ GFPGAN model exists')
PYEOF

echo ""
echo "=============================================="
echo "Setup complete!"
echo "=============================================="
echo ""
echo "You can now run the pipeline:"
echo "  python /app/run_pipeline.py --input /workspace/input --output /workspace/output"
echo ""

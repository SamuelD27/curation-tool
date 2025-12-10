#!/bin/bash
# =============================================================================
# Sync Local Repository to RunPod
# =============================================================================
# Usage: ./sync_to_runpod.sh <runpod_ssh_address>
# Example: ./sync_to_runpod.sh root@123.456.789.10
#
# This script:
# 1. Syncs pipeline code to RunPod
# 2. Syncs input images to RunPod
# 3. Does NOT sync: .venv, __pycache__, output/, models/
# =============================================================================

set -e

# Check arguments
if [ -z "$1" ]; then
    echo "Usage: $0 <runpod_ssh_address>"
    echo "Example: $0 root@123.456.789.10"
    echo ""
    echo "Get your RunPod SSH address from the pod's 'Connect' menu"
    exit 1
fi

RUNPOD_HOST="$1"
RUNPOD_DIR="/workspace/nemo"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=============================================="
echo "Syncing to RunPod"
echo "=============================================="
echo "Local:  $LOCAL_DIR"
echo "Remote: $RUNPOD_HOST:$RUNPOD_DIR"
echo ""

# Create remote directory
echo "[1/3] Creating remote directory..."
ssh "$RUNPOD_HOST" "mkdir -p $RUNPOD_DIR"

# Sync code (excluding large/generated files)
echo "[2/3] Syncing pipeline code..."
rsync -avz --progress \
    --exclude '.venv/' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.git/' \
    --exclude 'output/' \
    --exclude 'models/' \
    --exclude '.DS_Store' \
    --exclude '*.egg-info/' \
    --exclude 'curator/' \
    --exclude 'upscale_pipeline/' \
    "$LOCAL_DIR/" "$RUNPOD_HOST:$RUNPOD_DIR/"

# Sync input images
echo "[3/3] Syncing input images..."
rsync -avz --progress \
    "$LOCAL_DIR/input/" "$RUNPOD_HOST:$RUNPOD_DIR/input/"

echo ""
echo "=============================================="
echo "Sync complete!"
echo "=============================================="
echo ""
echo "Next steps on RunPod:"
echo "  ssh $RUNPOD_HOST"
echo "  cd $RUNPOD_DIR"
echo "  pip install -r requirements_runpod.txt"
echo "  python run_pipeline.py"

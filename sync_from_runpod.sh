#!/bin/bash
# =============================================================================
# Sync Output from RunPod to Local
# =============================================================================
# Usage: ./sync_from_runpod.sh <runpod_ssh_address>
# Example: ./sync_from_runpod.sh root@123.456.789.10
#
# This script:
# 1. Syncs the final output (images + captions) from RunPod
# 2. Optionally syncs intermediate stages for debugging
# =============================================================================

set -e

# Check arguments
if [ -z "$1" ]; then
    echo "Usage: $0 <runpod_ssh_address> [--all]"
    echo "Example: $0 root@123.456.789.10"
    echo ""
    echo "Options:"
    echo "  --all    Sync all intermediate stages, not just final output"
    exit 1
fi

RUNPOD_HOST="$1"
SYNC_ALL="${2:-}"
RUNPOD_DIR="/workspace/nemo"
LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=============================================="
echo "Syncing from RunPod"
echo "=============================================="
echo "Remote: $RUNPOD_HOST:$RUNPOD_DIR"
echo "Local:  $LOCAL_DIR"
echo ""

# Create local output directory
mkdir -p "$LOCAL_DIR/output"

if [ "$SYNC_ALL" = "--all" ]; then
    echo "Syncing ALL output stages..."
    rsync -avz --progress \
        "$RUNPOD_HOST:$RUNPOD_DIR/output/" "$LOCAL_DIR/output/"
else
    echo "Syncing final output only..."
    mkdir -p "$LOCAL_DIR/output/final"
    rsync -avz --progress \
        "$RUNPOD_HOST:$RUNPOD_DIR/output/final/" "$LOCAL_DIR/output/final/"

    # Also get metadata CSV
    rsync -avz --progress \
        "$RUNPOD_HOST:$RUNPOD_DIR/output/pipeline_metadata.csv" "$LOCAL_DIR/output/" 2>/dev/null || true
fi

echo ""
echo "=============================================="
echo "Sync complete!"
echo "=============================================="
echo ""
echo "Output location: $LOCAL_DIR/output/final/"

# Count results
if [ -d "$LOCAL_DIR/output/final" ]; then
    IMG_COUNT=$(find "$LOCAL_DIR/output/final" -type f \( -name "*.png" -o -name "*.jpg" \) | wc -l | tr -d ' ')
    TXT_COUNT=$(find "$LOCAL_DIR/output/final" -type f -name "*.txt" | wc -l | tr -d ' ')
    echo "  Images:   $IMG_COUNT"
    echo "  Captions: $TXT_COUNT"
fi

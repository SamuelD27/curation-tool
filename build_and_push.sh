#!/bin/bash
# =============================================================================
# NeMo Pipeline - Build and Push to Docker Hub
# =============================================================================
# Builds an amd64 image optimized for RunPod A100 GPUs and pushes to Docker Hub
#
# Usage:
#   ./build_and_push.sh [dockerhub-username] [image-name] [tag]
#
# Examples:
#   ./build_and_push.sh                           # Uses defaults
#   ./build_and_push.sh myuser                    # Custom username
#   ./build_and_push.sh myuser nemo-pipeline v1   # Full customization
# =============================================================================

set -e  # Exit on error

# Configuration
DOCKERHUB_USER="${1:-samsam27}"
IMAGE_NAME="${2:-nemo-pipeline}"
TAG="${3:-latest}"
FULL_IMAGE="${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"

echo "=============================================="
echo "NeMo Pipeline - Docker Build & Push"
echo "=============================================="
echo "Target image: ${FULL_IMAGE}"
echo "Platform: linux/amd64 (RunPod compatible)"
echo "=============================================="

# Check if logged into Docker Hub
if ! docker info 2>/dev/null | grep -q "Username"; then
    echo ""
    echo "Not logged into Docker Hub. Please login:"
    docker login
fi

# Check if buildx is available
if ! docker buildx version &>/dev/null; then
    echo "Docker buildx not found. Please install Docker Desktop or enable buildx."
    exit 1
fi

# Create/use buildx builder for cross-platform builds
BUILDER_NAME="nemo-builder"
if ! docker buildx inspect ${BUILDER_NAME} &>/dev/null; then
    echo "Creating buildx builder: ${BUILDER_NAME}"
    docker buildx create --name ${BUILDER_NAME} --driver docker-container --use
    docker buildx inspect --bootstrap
else
    docker buildx use ${BUILDER_NAME}
fi

echo ""
echo "Starting build (this may take 10-20 minutes)..."
echo ""

# Build and push for amd64 architecture
docker buildx build \
    --platform linux/amd64 \
    --file Dockerfile.runpod \
    --tag ${FULL_IMAGE} \
    --push \
    --progress=plain \
    .

echo ""
echo "=============================================="
echo "Build complete!"
echo "=============================================="
echo ""
echo "Image pushed to: ${FULL_IMAGE}"
echo ""
echo "To use on RunPod:"
echo "  1. Go to RunPod Templates"
echo "  2. Create new template"
echo "  3. Set Docker Image: ${FULL_IMAGE}"
echo "  4. Set Container Disk: 50GB (for models)"
echo "  5. Set Volume Disk: 100GB (for data)"
echo "  6. Mount volume at: /workspace"
echo ""
echo "Or run locally for testing:"
echo "  docker pull ${FULL_IMAGE}"
echo "  docker run --gpus all -v \$(pwd)/input:/workspace/input -v \$(pwd)/output:/workspace/output ${FULL_IMAGE}"
echo ""

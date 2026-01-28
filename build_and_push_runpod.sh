#!/bin/bash
# =============================================================================
# NeMo Pipeline - Build and Push to Docker Hub
# =============================================================================
# Builds Docker image using local buildx with multi-platform support
# Optimized for RunPod deployment (linux/amd64)
#
# Usage:
#   ./build_and_push_runpod.sh [dockerhub-username] [image-name] [tag]
#
# Examples:
#   ./build_and_push_runpod.sh                           # Uses defaults
#   ./build_and_push_runpod.sh myuser                    # Custom username
#   ./build_and_push_runpod.sh myuser nemo-pipeline v1   # Full customization
# =============================================================================

set -euo pipefail

# =============================================================================
# Logging utilities (defined first for use in validation)
# =============================================================================
log_info() { echo -e "\n\033[1;34m[INFO]\033[0m $1"; }
log_success() { echo -e "\n\033[1;32m[SUCCESS]\033[0m $1"; }
log_error() { echo -e "\n\033[1;31m[ERROR]\033[0m $1" >&2; }
log_step() { echo -e "\n\033[1;36m=== $1 ===\033[0m"; }

# =============================================================================
# Configuration
# =============================================================================
DOCKERHUB_USER="${1:-samsam27}"
IMAGE_NAME="${2:-nemo-pipeline}"
TAG="${3:-latest}"
FULL_IMAGE="${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"

# Docker Hub credentials - MUST be set via environment variable
# Do NOT hardcode tokens here
if [[ -z "${DOCKERHUB_TOKEN:-}" ]]; then
    log_error "DOCKERHUB_TOKEN environment variable is required"
    log_error "Set it with: export DOCKERHUB_TOKEN=your_token"
    exit 1
fi

# =============================================================================
# Main
# =============================================================================

echo ""
echo "=============================================="
echo "NeMo Pipeline - Docker Build & Push"
echo "=============================================="
echo "Target image: ${FULL_IMAGE}"
echo "Platform: linux/amd64 (RunPod compatible)"
echo "=============================================="

# Step 1: Local cleanup
log_step "Local Cleanup"
log_info "Pruning Docker system..."
docker system prune -af 2>/dev/null || true
docker builder prune -af 2>/dev/null || true
log_success "Cleanup complete"

# Step 2: Docker login
log_step "Docker Hub Login"
if [[ -n "${DOCKERHUB_TOKEN}" ]]; then
    echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER}" --password-stdin
    log_success "Logged in as ${DOCKERHUB_USER}"
else
    log_info "No token provided, checking existing login..."
    if ! docker info 2>/dev/null | grep -q "Username"; then
        log_error "Not logged into Docker Hub. Please set DOCKERHUB_TOKEN or run: docker login"
        exit 1
    fi
fi

# Step 3: Setup buildx
log_step "Setting up BuildKit"
BUILDER_NAME="nemo-builder"

# Remove old builder if exists and create fresh one
docker buildx rm ${BUILDER_NAME} 2>/dev/null || true
docker buildx create --name ${BUILDER_NAME} --driver docker-container --use
docker buildx inspect --bootstrap

log_success "BuildKit ready"

# Step 4: Build and push
log_step "Building Image"
log_info "This may take 10-20 minutes..."

docker buildx build \
    --platform linux/amd64 \
    --file Dockerfile \
    --tag "${FULL_IMAGE}" \
    --push \
    --progress=plain \
    --no-cache \
    .

# Step 5: Post-build cleanup
log_step "Post-Build Cleanup"
docker system prune -af 2>/dev/null || true
docker builder prune -af 2>/dev/null || true

log_success "Build and push complete!"

echo ""
echo "=============================================="
echo "Build Complete!"
echo "=============================================="
echo ""
echo "Image pushed to: ${FULL_IMAGE}"
echo ""
echo "To use on RunPod:"
echo "  1. Go to RunPod Templates"
echo "  2. Create new template"
echo "  3. Set Docker Image: ${FULL_IMAGE}"
echo "  4. Set Container Disk: 50GB"
echo "  5. Set Volume Disk: 100GB"
echo "  6. Mount volume at: /workspace"
echo "  7. Set env var: PUBLIC_KEY=<your ssh public key>"
echo "  8. Expose TCP port: 22"
echo ""
echo "SSH Access:"
echo "  ssh root@<pod_ip> -p <port>"
echo ""
echo "Or pull locally:"
echo "  docker pull ${FULL_IMAGE}"
echo ""

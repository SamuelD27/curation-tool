#!/bin/bash
#
# Build NeMo Pipeline Docker Image on RunPod using Bazel
# This is the official RunPod-recommended approach for building Docker images
# inside a Pod without Docker-in-Docker privileges.
#
# Usage:
#   1. Launch any RunPod pod (GPU or CPU, doesn't matter for building)
#   2. rsync this repo to the pod: rsync -avz --exclude='.git' ./ root@<pod-ip>:/workspace/nemo/
#   3. SSH into the pod: ssh root@<pod-ip>
#   4. Run: cd /workspace/nemo && bash build_on_runpod_bazel.sh
#
set -euo pipefail

# Configuration
DOCKERHUB_USER="${DOCKERHUB_USER:-samsam27}"
IMAGE_NAME="${IMAGE_NAME:-nemo-pipeline}"
TAG="${TAG:-latest}"

# Docker Hub credentials - MUST be set via environment variable
if [[ -z "${DOCKERHUB_TOKEN:-}" ]]; then
    echo -e "\033[0;31m[ERROR]\033[0m DOCKERHUB_TOKEN environment variable is required"
    echo -e "\033[0;31m[ERROR]\033[0m Set it with: export DOCKERHUB_TOKEN=your_token"
    exit 1
fi

echo "=============================================="
echo "NeMo Pipeline - Bazel Build on RunPod"
echo "=============================================="
echo "Target: docker.io/${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
echo "=============================================="

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

info() { echo -e "${BLUE}[INFO]${NC} $1"; }
success() { echo -e "${GREEN}[SUCCESS]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
section() { echo -e "\n${CYAN}=== $1 ===${NC}"; }

# Step 1: Install dependencies
section "Installing Dependencies"

info "Updating package lists..."
apt-get update -qq

info "Installing sudo and curl..."
apt-get install -y -qq sudo curl wget git > /dev/null

# Step 2: Install Docker CLI (for authentication only)
section "Installing Docker CLI"

if ! command -v docker &> /dev/null; then
    info "Installing Docker CLI..."
    curl -fsSL https://get.docker.com -o get-docker.sh
    sudo sh get-docker.sh > /dev/null 2>&1 || true
    rm -f get-docker.sh
fi

# Step 3: Docker Hub authentication
section "Docker Hub Authentication"

info "Logging into Docker Hub..."
echo "${DOCKERHUB_TOKEN}" | docker login -u "${DOCKERHUB_USER}" --password-stdin 2>/dev/null || {
    # Fallback: create auth config manually for crane
    mkdir -p ~/.docker
    AUTH_BASE64=$(echo -n "${DOCKERHUB_USER}:${DOCKERHUB_TOKEN}" | base64)
    cat > ~/.docker/config.json <<EOF
{
    "auths": {
        "https://index.docker.io/v1/": {
            "auth": "${AUTH_BASE64}"
        },
        "docker.io": {
            "auth": "${AUTH_BASE64}"
        }
    }
}
EOF
    info "Created Docker auth config manually"
}
success "Docker Hub authentication configured"

# Step 4: Install Bazel
section "Installing Bazel"

if ! command -v bazel &> /dev/null; then
    info "Downloading Bazelisk..."
    wget -q https://github.com/bazelbuild/bazelisk/releases/download/v1.20.0/bazelisk-linux-amd64
    chmod +x bazelisk-linux-amd64
    sudo mv bazelisk-linux-amd64 /usr/local/bin/bazel
fi

bazel --version
success "Bazel installed"

# Step 5: Update BUILD.bazel with correct username
section "Configuring Build"

if [ -f BUILD.bazel ]; then
    # Update the repository in BUILD.bazel
    sed -i "s|repository = \"docker.io/[^\"]*\"|repository = \"docker.io/${DOCKERHUB_USER}/${IMAGE_NAME}\"|g" BUILD.bazel
    sed -i "s|repo_tags = \\[\"[^\"]*\"\\]|repo_tags = [\"${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}\"]|g" BUILD.bazel
    success "BUILD.bazel configured for ${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
else
    error "BUILD.bazel not found. Make sure you're in the nemo directory."
fi

# Step 6: Build and push
section "Building and Pushing Image"

info "This may take several minutes on first run..."
info "Bazel will fetch dependencies, build the image layers, and push to Docker Hub"

# Clean any previous build artifacts
bazel clean 2>/dev/null || true

# Build and push
bazel run //:push_nemo_pipeline

success "Image pushed successfully!"
echo ""
echo "=============================================="
echo "Image available at:"
echo "  docker.io/${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
echo ""
echo "Deploy on RunPod with this image URL:"
echo "  ${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
echo "=============================================="

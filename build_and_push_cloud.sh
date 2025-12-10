#!/usr/bin/env bash
set -euo pipefail

IMAGE="${DOCKER_IMAGE:-}"
if [ -z "$IMAGE" ]; then
  echo "ERROR: Set DOCKER_IMAGE='username/repo' before running."; exit 1;
fi

TAG="${1:-latest}"
FULL_TAG="${IMAGE}:${TAG}"

export DOCKER_BUILDKIT=1

docker buildx build \
  --builder cloud-samsam27-claude \
  --platform linux/amd64 \
  --no-cache \
  --tag "$FULL_TAG" \
  --push \
  .

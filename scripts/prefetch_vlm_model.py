#!/usr/bin/env python3
"""
VLM Model Prefetch Script
=========================

Downloads VLM model weights before pipeline execution for faster startup.
Uses huggingface_hub.snapshot_download with optional hf_transfer acceleration.

Usage:
    python scripts/prefetch_vlm_model.py
    python scripts/prefetch_vlm_model.py --model Qwen/Qwen2.5-VL-32B-Instruct
    python scripts/prefetch_vlm_model.py --fast  # Enable hf_transfer (~5x faster)

Requirements:
    pip install huggingface_hub
    pip install hf_transfer  # Optional, for --fast mode
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Default model IDs (exact HuggingFace identifiers)
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
ALTERNATIVE_MODEL_ID = "Qwen/Qwen2.5-VL-32B-Instruct"


def setup_hf_transfer():
    """
    Enable hf_transfer for faster downloads.

    hf_transfer is a Rust-based library that provides ~5x faster downloads
    by using multiple connections. It must be enabled via environment variable
    BEFORE importing huggingface_hub.
    """
    try:
        import hf_transfer  # noqa: F401
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        print("hf_transfer enabled for faster downloads")
        return True
    except ImportError:
        print("hf_transfer not installed. Install with: pip install hf_transfer")
        print("Falling back to standard download (slower)")
        return False


def prefetch_model(
    model_id: str,
    cache_dir: str = None,
    token: str = None,
    use_hf_transfer: bool = False,
    resume_download: bool = True,
) -> str:
    """
    Download model weights using huggingface_hub.snapshot_download.

    Args:
        model_id: HuggingFace model identifier (e.g., "Qwen/Qwen2.5-VL-7B-Instruct")
        cache_dir: Optional custom cache directory
        token: HuggingFace token (or uses HF_TOKEN env var)
        use_hf_transfer: Enable hf_transfer for faster downloads
        resume_download: Resume partial downloads

    Returns:
        Path to downloaded model directory
    """
    # Enable hf_transfer if requested (must be before import)
    if use_hf_transfer:
        setup_hf_transfer()

    from huggingface_hub import snapshot_download, HfFolder

    # Get token from environment if not provided
    if token is None:
        token = os.environ.get("HF_TOKEN") or HfFolder.get_token()

    print(f"\nPrefetching model: {model_id}")
    print("=" * 60)

    start_time = time.time()

    try:
        # Download model snapshot
        model_path = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            token=token,
            resume_download=resume_download,
            # Ignore large unnecessary files for inference
            ignore_patterns=[
                "*.md",
                "*.txt",
                ".gitattributes",
                "training_args.bin",
                "optimizer.pt",
                "scheduler.pt",
                "trainer_state.json",
            ],
        )

        elapsed = time.time() - start_time

        print(f"\nDownload complete!")
        print(f"  Model path: {model_path}")
        print(f"  Time: {elapsed:.1f}s")

        # Calculate size
        total_size = 0
        for root, dirs, files in os.walk(model_path):
            for f in files:
                total_size += os.path.getsize(os.path.join(root, f))

        size_gb = total_size / (1024 ** 3)
        print(f"  Size: {size_gb:.2f} GB")

        if elapsed > 0:
            speed_mb_s = (total_size / (1024 ** 2)) / elapsed
            print(f"  Speed: {speed_mb_s:.1f} MB/s")

        return model_path

    except Exception as e:
        print(f"\nError downloading model: {e}")
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Ensure HF_TOKEN is set if model requires authentication")
        print("  3. Check available disk space")
        raise


def verify_model(model_path: str) -> bool:
    """
    Verify downloaded model can be loaded.

    Args:
        model_path: Path to model directory

    Returns:
        True if model loads successfully
    """
    print(f"\nVerifying model...")

    try:
        from transformers import AutoProcessor

        # Just load processor (fast, doesn't need GPU)
        processor = AutoProcessor.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        print(f"  Processor loaded successfully")
        print(f"  Model is ready for use")
        return True

    except Exception as e:
        print(f"  Warning: Could not verify model: {e}")
        print(f"  Model may still work - full verification requires GPU")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Prefetch VLM model weights for faster pipeline startup",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Download default 7B model
    python scripts/prefetch_vlm_model.py

    # Download 32B model
    python scripts/prefetch_vlm_model.py --model Qwen/Qwen2.5-VL-32B-Instruct

    # Fast download with hf_transfer (~5x faster)
    python scripts/prefetch_vlm_model.py --fast

    # Custom cache directory
    python scripts/prefetch_vlm_model.py --cache-dir /workspace/models

Environment Variables:
    HF_TOKEN         - HuggingFace authentication token
    HF_HOME          - HuggingFace cache directory
    HF_HUB_CACHE     - Model cache directory
        """
    )

    parser.add_argument(
        "--model", "-m",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Model ID to download (default: {DEFAULT_MODEL_ID})"
    )
    parser.add_argument(
        "--cache-dir", "-c",
        type=str,
        default=None,
        help="Custom cache directory for model weights"
    )
    parser.add_argument(
        "--fast", "-f",
        action="store_true",
        help="Use hf_transfer for faster downloads (requires: pip install hf_transfer)"
    )
    parser.add_argument(
        "--token", "-t",
        type=str,
        default=None,
        help="HuggingFace token (or set HF_TOKEN env var)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify model after download (loads processor)"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download both 7B and 32B models"
    )

    args = parser.parse_args()

    # Determine models to download
    models = [args.model]
    if args.all:
        models = [DEFAULT_MODEL_ID, ALTERNATIVE_MODEL_ID]

    # Download each model
    for model_id in models:
        try:
            model_path = prefetch_model(
                model_id=model_id,
                cache_dir=args.cache_dir,
                token=args.token,
                use_hf_transfer=args.fast,
            )

            if args.verify:
                verify_model(model_path)

        except Exception as e:
            print(f"\nFailed to prefetch {model_id}: {e}")
            sys.exit(1)

    print("\n" + "=" * 60)
    print("All models prefetched successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()

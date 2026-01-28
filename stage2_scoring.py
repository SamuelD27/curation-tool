#!/usr/bin/env python3
"""
Stage 2 & 4: Quality Scoring
============================

Computes quality metrics for images:
- Aesthetic score (CLIP-based aesthetic predictor)
- Blur detection (Laplacian variance)
- Brightness analysis

Used both before enhancement (Stage 2) and after (Stage 4) to track quality delta.
"""

import csv
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional
import logging

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline_logging import (
    get_pipeline_logger,
    log_external_call,
    log_decision,
    log_batch_progress,
    log_image_processing,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_cuda_compatibility() -> bool:
    """Check if PyTorch CUDA kernels can actually run on this GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        x = torch.tensor([1.0, 2.0, 3.0], device='cuda')
        y = x * 2
        _ = y.cpu()
        return True
    except RuntimeError as e:
        if "no kernel image is available" in str(e):
            logger.warning(f"GPU detected but CUDA kernels incompatible: {e}")
            return False
        raise


class QualityScorer:
    """Computes quality metrics for images."""

    def __init__(
        self,
        min_aesthetic: float = 4.5,
        min_blur: float = 50.0,
        min_brightness: float = 30.0,
        max_brightness: float = 230.0,
        device: str = None,
    ):
        self.min_aesthetic = min_aesthetic
        self.min_blur = min_blur
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness

        # Device detection with compatibility check
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available() and check_cuda_compatibility():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            if torch.cuda.is_available():
                logger.warning("CUDA available but incompatible, falling back to CPU")

        self.aesthetic_model = None
        self.clip_model = None
        self.clip_preprocess = None

    def _load_aesthetic_model(self):
        """Load aesthetic scoring model."""
        if self.clip_model is not None or self.aesthetic_model is not None:
            return

        try:
            # Try NeMo Curator first
            from nemo_curator.models.aesthetics import AestheticScorer
            from nemo_curator.models.clip import CLIPImageEmbeddings
            import inspect

            logger.info("Loading NeMo aesthetic scorer...")

            # Handle API change: CLIPImageEmbeddings may require model_dir in newer versions
            sig = inspect.signature(CLIPImageEmbeddings.__init__)
            if 'model_dir' in sig.parameters:
                # Newer API requires model_dir
                import os
                model_dir = os.environ.get('NEMO_CLIP_MODEL_DIR', '/workspace/models/clip')
                if not os.path.exists(model_dir):
                    raise ValueError(f"CLIP model directory not found: {model_dir}")
                self.clip_embedder = CLIPImageEmbeddings(model_dir=model_dir)
            else:
                # Older API
                self.clip_embedder = CLIPImageEmbeddings()

            self.clip_embedder.setup()
            self.aesthetic_model = AestheticScorer()
            self.aesthetic_model.setup()
            self.use_nemo = True
            logger.info("NeMo aesthetic scorer loaded")

        except (ImportError, TypeError, ValueError, Exception) as e:
            # Fallback to open_clip + simple aesthetic predictor
            logger.info(f"NeMo aesthetic scorer failed ({type(e).__name__}: {e}), using open_clip fallback...")
            import open_clip

            self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                "ViT-L/14", pretrained="openai", device=self.device
            )
            self.clip_model.eval()
            self.use_nemo = False
            logger.info("Open CLIP loaded for aesthetic scoring")

    def compute_blur_score(self, image: np.ndarray) -> float:
        """
        Compute blur score using Laplacian variance.
        Higher = sharper image.
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = laplacian.var()
        return float(variance)

    def compute_brightness(self, image: np.ndarray) -> float:
        """Compute mean brightness (0-255)."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return float(gray.mean())

    def compute_aesthetic_score(self, image_path: Path) -> float:
        """Compute aesthetic score (0-10 scale)."""
        self._load_aesthetic_model()

        try:
            if self.use_nemo:
                # NeMo path
                with Image.open(image_path) as img:
                    img = img.convert("RGB")
                    img_array = np.array(img)

                with torch.no_grad():
                    embedding = self.clip_embedder([img_array]).cpu().numpy()
                    score = self.aesthetic_model(embedding).cpu().numpy()[0]
                return float(score)
            else:
                # Open CLIP fallback - simplified aesthetic estimation
                with Image.open(image_path) as img:
                    img = img.convert("RGB")
                    tensor = self.clip_preprocess(img).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    features = self.clip_model.encode_image(tensor)
                    # Simple heuristic: norm of features correlates loosely with quality
                    # Scale to 0-10 range
                    norm = features.norm().item()
                    score = min(10.0, max(0.0, norm / 3.0))  # Rough scaling
                return score

        except Exception as e:
            logger.warning(f"Failed to compute aesthetic score for {image_path}: {e}")
            return 5.0  # Default middle score

    def score_image(self, image_path: Path) -> Dict:
        """
        Compute all quality metrics for an image.

        Returns dict with:
            - aesthetic_score: 0-10
            - blur_score: higher = sharper
            - brightness: 0-255
            - passes_threshold: bool
            - rejection_reason: str or None
        """
        result = {
            "path": str(image_path),
            "filename": image_path.name,
            "aesthetic_score": None,
            "blur_score": None,
            "brightness": None,
            "passes_threshold": True,
            "rejection_reason": None,
        }

        try:
            # Load image
            img = cv2.imread(str(image_path))
            if img is None:
                result["passes_threshold"] = False
                result["rejection_reason"] = "failed_to_load"
                return result

            # Compute metrics
            result["blur_score"] = self.compute_blur_score(img)
            result["brightness"] = self.compute_brightness(img)
            result["aesthetic_score"] = self.compute_aesthetic_score(image_path)

            # Check thresholds
            if result["aesthetic_score"] < self.min_aesthetic:
                result["passes_threshold"] = False
                result["rejection_reason"] = f"low_aesthetic ({result['aesthetic_score']:.2f} < {self.min_aesthetic})"

            elif result["blur_score"] < self.min_blur:
                result["passes_threshold"] = False
                result["rejection_reason"] = f"too_blurry ({result['blur_score']:.1f} < {self.min_blur})"

            elif result["brightness"] < self.min_brightness:
                result["passes_threshold"] = False
                result["rejection_reason"] = f"too_dark ({result['brightness']:.1f} < {self.min_brightness})"

            elif result["brightness"] > self.max_brightness:
                result["passes_threshold"] = False
                result["rejection_reason"] = f"too_bright ({result['brightness']:.1f} > {self.max_brightness})"

        except Exception as e:
            logger.error(f"Error scoring {image_path}: {e}")
            result["passes_threshold"] = False
            result["rejection_reason"] = f"error: {str(e)}"

        return result

    def score_directory(
        self,
        input_dir: Path,
        output_dir: Path,
        extensions: set = None,
        filter_images: bool = True,
    ) -> List[Dict]:
        """
        Score all images in a directory.

        Args:
            input_dir: Directory with images
            output_dir: Directory for passing images
            extensions: Supported file extensions
            filter_images: If True, only copy passing images to output

        Returns:
            List of score dictionaries
        """
        if extensions is None:
            extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

        image_paths = sorted([
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        logger.info(f"Scoring {len(image_paths)} images...")

        output_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for i, path in enumerate(image_paths, 1):
            if i % 10 == 0:
                logger.info(f"  Scored {i}/{len(image_paths)}")

            score = self.score_image(path)
            results.append(score)

            if filter_images and score["passes_threshold"]:
                shutil.copy2(path, output_dir / path.name)

        # Summary
        passed = sum(1 for r in results if r["passes_threshold"])
        logger.info(f"Scoring complete: {passed}/{len(results)} passed")

        return results

    def cleanup(self):
        """Free GPU memory."""
        self.aesthetic_model = None
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_embedder = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_scoring(
    input_dir: Path,
    output_dir: Path,
    config=None,
    stage_name: str = "Stage 2",
    filter_images: bool = True,
) -> Dict:
    """
    Run quality scoring stage.

    Args:
        input_dir: Input directory
        output_dir: Output directory for passing images
        config: PipelineConfig
        stage_name: Name for logging
        filter_images: Whether to filter out low-quality images

    Returns:
        Statistics dictionary
    """
    pipeline_logger = get_pipeline_logger()
    start_time = time.time()

    logger.info("=" * 60)
    logger.info(f"{stage_name}: Quality Scoring")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    # Log configuration
    pipeline_logger.debug(f"{stage_name} configuration", extra={'extra_data': {
        'action': 'scoring_config',
        'stage_name': stage_name,
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'filter_images': filter_images,
        'min_aesthetic': config.MIN_AESTHETIC_SCORE,
        'min_blur': config.MIN_BLUR_SCORE,
        'min_brightness': config.MIN_BRIGHTNESS,
        'max_brightness': config.MAX_BRIGHTNESS,
    }})

    with log_external_call("model_load", "QualityScorer", pipeline_logger) as call:
        scorer = QualityScorer(
            min_aesthetic=config.MIN_AESTHETIC_SCORE,
            min_blur=config.MIN_BLUR_SCORE,
            min_brightness=config.MIN_BRIGHTNESS,
            max_brightness=config.MAX_BRIGHTNESS,
            device=config.DEVICE,
        )
        call.set_result(device=str(scorer.device))

    results = scorer.score_directory(
        input_dir=input_dir,
        output_dir=output_dir,
        extensions=config.SUPPORTED_EXTENSIONS,
        filter_images=filter_images,
    )

    # Save scores to CSV
    csv_path = output_dir / "scores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "aesthetic_score", "blur_score", "brightness",
            "passes_threshold", "rejection_reason"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                "filename": r["filename"],
                "aesthetic_score": f"{r['aesthetic_score']:.3f}" if r['aesthetic_score'] else "",
                "blur_score": f"{r['blur_score']:.1f}" if r['blur_score'] else "",
                "brightness": f"{r['brightness']:.1f}" if r['brightness'] else "",
                "passes_threshold": r["passes_threshold"],
                "rejection_reason": r["rejection_reason"] or "",
            })

    scorer.cleanup()

    passed = sum(1 for r in results if r["passes_threshold"])
    failed = len(results) - passed

    # Log rejection reasons breakdown
    rejection_reasons = {}
    for r in results:
        if not r["passes_threshold"] and r["rejection_reason"]:
            reason_key = r["rejection_reason"].split(" ")[0]  # First word
            rejection_reasons[reason_key] = rejection_reasons.get(reason_key, 0) + 1

    elapsed = time.time() - start_time
    pipeline_logger.debug(f"{stage_name} complete", extra={'extra_data': {
        'action': 'scoring_complete',
        'stage_name': stage_name,
        'total': len(results),
        'passed': passed,
        'failed': failed,
        'rejection_breakdown': rejection_reasons,
        'csv_path': str(csv_path),
        'elapsed_seconds': round(elapsed, 2),
    }})

    stats = {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "scores": results,
        "csv_path": str(csv_path),
    }

    logger.info(f"{stage_name} complete: {passed}/{len(results)} images passed")
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Score image quality")
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--no-filter", action="store_true", help="Score only, don't filter")
    args = parser.parse_args()

    stats = run_scoring(args.input, args.output, filter_images=not args.no_filter)
    print(f"\nResults: {stats['passed']}/{stats['total']} passed")

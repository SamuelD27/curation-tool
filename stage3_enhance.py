#!/usr/bin/env python3
"""
Stage 3: Cropping & Enhancement
===============================

Processes images through:
1. Face detection and cropping (RetinaFace)
2. Body detection and cropping (YOLOv8)
3. Upper body cropping
4. Real-ESRGAN upscaling
5. GFPGAN face restoration (for face crops)

All variants are saved to output directory.
"""

import gc
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline_utils import atomic_cv2_imwrite
from pipeline_logging import (
    get_pipeline_logger,
    log_external_call,
    log_decision,
    log_batch_progress,
    log_image_processing,
    log_gpu_status,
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


def get_pytorch_device() -> str:
    """Get the appropriate device for PyTorch operations."""
    if torch.cuda.is_available() and check_cuda_compatibility():
        return "cuda"
    if torch.cuda.is_available():
        logger.warning("CUDA available but incompatible, falling back to CPU")
    return "cpu"


def clear_gpu():
    """Clear GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class FaceDetector:
    """RetinaFace face detection via InsightFace."""

    def __init__(self, confidence: float = 0.5, device: str = "cuda"):
        self.confidence = confidence
        self.device = device
        self.detector = None

    def load(self):
        if self.detector is not None:
            return

        from insightface.app import FaceAnalysis

        providers = ['CUDAExecutionProvider'] if 'cuda' in self.device else ['CPUExecutionProvider']
        self.detector = FaceAnalysis(name='buffalo_l', providers=providers)
        self.detector.prepare(ctx_id=0 if 'cuda' in self.device else -1)
        logger.info("RetinaFace detector loaded")

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect faces, returns list of {bbox, confidence, landmarks}."""
        self.load()

        faces = self.detector.get(image)
        results = []

        for face in faces:
            if face.det_score >= self.confidence:
                bbox = face.bbox.astype(int).tolist()
                results.append({
                    'bbox': tuple(bbox),  # (x1, y1, x2, y2)
                    'confidence': float(face.det_score),
                    'landmarks': face.kps.tolist() if face.kps is not None else None,
                })

        return results

    def unload(self):
        self.detector = None
        clear_gpu()


class BodyDetector:
    """YOLOv8 person detection."""

    def __init__(self, confidence: float = 0.5, model_name: str = "yolov8x.pt", device: str = None):
        self.confidence = confidence
        self.model_name = model_name
        self.device = device if device else get_pytorch_device()
        self.model = None

    def load(self):
        if self.model is not None:
            return

        from ultralytics import YOLO

        self.model = YOLO(self.model_name)
        self.model.to(self.device)
        logger.info("YOLOv8 detector loaded")

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect persons, returns list of {bbox, confidence}."""
        self.load()

        results = self.model(image, verbose=False)[0]
        persons = []

        for box in results.boxes:
            # Class 0 = person in COCO
            if int(box.cls) == 0 and float(box.conf) >= self.confidence:
                bbox = box.xyxy[0].cpu().numpy().astype(int).tolist()
                persons.append({
                    'bbox': tuple(bbox),
                    'confidence': float(box.conf),
                })

        return persons

    def unload(self):
        self.model = None
        clear_gpu()


class Upscaler:
    """Real-ESRGAN upscaler."""

    def __init__(self, scale: int = 2, tile_size: int = 0, device: str = None):
        self.scale = scale
        self.tile_size = tile_size
        self.device = device if device else get_pytorch_device()
        self.model = None

    def load(self):
        if self.model is not None:
            return

        try:
            # Patch for torchvision compatibility
            try:
                import torchvision.transforms.functional_tensor
            except ModuleNotFoundError:
                import torchvision.transforms.functional as F
                import types
                import sys
                functional_tensor = types.ModuleType('torchvision.transforms.functional_tensor')
                functional_tensor.rgb_to_grayscale = F.rgb_to_grayscale
                sys.modules['torchvision.transforms.functional_tensor'] = functional_tensor

            from realesrgan import RealESRGANer
            from basicsr.archs.rrdbnet_arch import RRDBNet
            import os

            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

            # Search for RealESRGAN model in multiple locations
            model_paths = [
                'RealESRGAN_x4plus.pth',
                '/workspace/models/realesrgan/RealESRGAN_x4plus.pth',
                '/app/models/realesrgan/RealESRGAN_x4plus.pth',
                os.path.expanduser('~/.cache/realesrgan/RealESRGAN_x4plus.pth'),
            ]

            model_path = None
            for p in model_paths:
                if os.path.exists(p):
                    model_path = p
                    break

            if model_path is None:
                logger.warning("RealESRGAN model not found, upscaling will be disabled")
                self.model = None
                return

            self.model = RealESRGANer(
                scale=4,
                model_path=model_path,
                model=model,
                tile=self.tile_size,
                tile_pad=10,
                pre_pad=0,
                half=True if 'cuda' in self.device else False,
                device=self.device,
            )
            logger.info(f"Real-ESRGAN loaded from {model_path}")
        except Exception as e:
            logger.warning(f"Real-ESRGAN loading failed: {e}, upscaling disabled")
            self.model = None

    def upscale(self, image: np.ndarray) -> np.ndarray:
        """Upscale image (BGR format)."""
        self.load()

        if self.model is None:
            return image

        try:
            output, _ = self.model.enhance(image, outscale=self.scale)
            return output
        except Exception as e:
            logger.warning(f"Upscaling failed: {e}, returning original")
            return image

    def unload(self):
        self.model = None
        clear_gpu()


class FaceRestorer:
    """GFPGAN face restoration."""

    def __init__(self, strength: float = 0.5, device: str = None):
        self.strength = strength
        self.device = device if device else get_pytorch_device()
        self.model = None

    def load(self):
        if self.model is not None:
            return

        try:
            from gfpgan import GFPGANer
            import os

            # Search for GFPGAN model in multiple locations
            model_paths = [
                'GFPGANv1.4.pth',
                '/workspace/models/gfpgan/GFPGANv1.4.pth',
                '/app/models/gfpgan/GFPGANv1.4.pth',
                os.path.expanduser('~/.cache/gfpgan/GFPGANv1.4.pth'),
            ]

            model_path = None
            for p in model_paths:
                if os.path.exists(p):
                    model_path = p
                    break

            if model_path is None:
                logger.warning(f"GFPGAN model not found in: {model_paths}")
                logger.warning("Face restoration will be disabled")
                self.model = None
                return

            self.model = GFPGANer(
                model_path=model_path,
                upscale=1,
                arch='clean',
                channel_multiplier=2,
                device=self.device,
            )
            logger.info(f"GFPGAN loaded from {model_path}")
        except ImportError:
            logger.warning("GFPGAN not installed, face restoration disabled")
            self.model = None
        except Exception as e:
            logger.warning(f"GFPGAN loading failed: {e}, face restoration disabled")
            self.model = None

    def restore(self, image: np.ndarray) -> np.ndarray:
        """Restore face in image."""
        self.load()

        if self.model is None:
            return image

        try:
            _, _, output = self.model.enhance(
                image,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
                weight=self.strength,
            )
            return output
        except Exception as e:
            logger.warning(f"Face restoration failed: {e}")
            return image

    def unload(self):
        self.model = None
        clear_gpu()


def crop_with_padding(image: np.ndarray, bbox: Tuple, padding: float) -> np.ndarray:
    """Crop image with padding around bounding box."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox

    box_w, box_h = x2 - x1, y2 - y1
    pad_x = int(box_w * padding)
    pad_y = int(box_h * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)

    return image[y1:y2, x1:x2]


def get_bbox_area(bbox: Tuple) -> int:
    """Calculate area of a bounding box."""
    x1, y1, x2, y2 = bbox
    return (x2 - x1) * (y2 - y1)


def filter_detections_by_policy(
    detections: List[Dict],
    policy: str,
) -> List[Dict]:
    """
    Filter detections based on multi-person policy.

    Args:
        detections: List of detection dicts with 'bbox' key
        policy: "biggest", "skip_image", or "all"

    Returns:
        Filtered list of detections
    """
    if not detections:
        return []

    if policy == "skip_image" and len(detections) > 1:
        logger.info(f"Multi-person detected ({len(detections)}), skipping image per policy")
        return []

    if policy == "biggest" and len(detections) > 1:
        # Sort by area descending, keep only largest
        sorted_dets = sorted(detections, key=lambda d: get_bbox_area(d['bbox']), reverse=True)
        logger.info(f"Multi-person detected ({len(detections)}), keeping largest per policy")
        return [sorted_dets[0]]

    # policy == "all" or single detection
    return detections


def adjust_crop_to_aspect_ratio(
    image: np.ndarray,
    bbox: Tuple,
    allowed_ratios: Optional[List[float]],
) -> Tuple[int, int, int, int]:
    """
    Adjust bounding box to match nearest allowed aspect ratio.

    Args:
        image: Source image
        bbox: Original bounding box (x1, y1, x2, y2)
        allowed_ratios: List of allowed width/height ratios, or None for any

    Returns:
        Adjusted bounding box (x1, y1, x2, y2)
    """
    if allowed_ratios is None:
        return bbox

    h, w = image.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w, box_h = x2 - x1, y2 - y1

    if box_h == 0:
        return bbox

    current_ratio = box_w / box_h

    # Find nearest allowed ratio
    nearest_ratio = min(allowed_ratios, key=lambda r: abs(r - current_ratio))

    # Adjust dimensions to match ratio
    if nearest_ratio > current_ratio:
        # Need wider box
        new_w = int(box_h * nearest_ratio)
        extra_w = new_w - box_w
        x1 = max(0, x1 - extra_w // 2)
        x2 = min(w, x1 + new_w)
    else:
        # Need taller box
        new_h = int(box_w / nearest_ratio)
        extra_h = new_h - box_h
        y1 = max(0, y1 - extra_h // 2)
        y2 = min(h, y1 + new_h)

    return (x1, y1, x2, y2)


def validate_min_size(
    image: np.ndarray,
    min_size: Tuple[int, int],
) -> bool:
    """Check if image meets minimum size requirements."""
    h, w = image.shape[:2]
    return w >= min_size[0] and h >= min_size[1]


def compute_upper_body_bbox(face_bbox: Tuple, image_shape: Tuple, ratio: float = 2.5) -> Tuple:
    """
    Compute upper body bounding box from face bbox.
    Includes head + shoulders + upper chest.
    """
    h, w = image_shape[:2]
    fx1, fy1, fx2, fy2 = face_bbox
    face_h = fy2 - fy1
    face_w = fx2 - fx1

    # Extend downward by ratio * face_height
    body_height = int(face_h * ratio)

    # Center horizontally, wider than face
    center_x = (fx1 + fx2) // 2
    body_width = int(face_w * 2.0)

    x1 = max(0, center_x - body_width // 2)
    x2 = min(w, center_x + body_width // 2)
    y1 = max(0, fy1 - int(face_h * 0.3))  # Include some space above head
    y2 = min(h, fy1 + body_height)

    return (x1, y1, x2, y2)


class EnhancementPipeline:
    """Full enhancement pipeline for a single image."""

    def __init__(self, config=None):
        if config is None:
            from pipeline_config import get_config
            config = get_config()

        self.config = config
        self.device = config.DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")

        # Lazy-loaded models
        self.face_detector = None
        self.body_detector = None
        self.upscaler = None
        self.face_restorer = None

    def _get_face_detector(self):
        if self.face_detector is None:
            self.face_detector = FaceDetector(
                confidence=self.config.FACE_CONFIDENCE,
                device=self.device,
            )
        return self.face_detector

    def _get_body_detector(self):
        if self.body_detector is None:
            self.body_detector = BodyDetector(
                confidence=self.config.BODY_CONFIDENCE,
                model_name=self.config.YOLO_MODEL,
                device=self.device,
            )
        return self.body_detector

    def _get_upscaler(self):
        if self.upscaler is None:
            self.upscaler = Upscaler(
                scale=self.config.UPSCALE_FACTOR,
                tile_size=self.config.UPSCALE_TILE_SIZE,
                device=self.device,
            )
        return self.upscaler

    def _get_face_restorer(self):
        if self.face_restorer is None:
            self.face_restorer = FaceRestorer(
                strength=self.config.FACE_RESTORATION_STRENGTH,
                device=self.device,
            )
        return self.face_restorer

    def process_image(self, image_path: Path, output_dir: Path) -> Dict:
        """
        Process a single image through the enhancement pipeline.

        Returns dict with generated file paths and metadata.
        """
        stem = image_path.stem
        result = {
            "source": str(image_path),
            "outputs": [],
            "faces_detected": 0,
            "bodies_detected": 0,
        }

        # Load image
        img = cv2.imread(str(image_path))
        if img is None:
            logger.warning(f"Failed to load {image_path}")
            return result

        h, w = img.shape[:2]

        # Check if upscaling needed
        needs_upscale = self.config.ENABLE_UPSCALE and min(h, w) < self.config.UPSCALE_MIN_DIM

        # === ORIGINAL IMAGE ===
        if self.config.KEEP_ORIGINAL:
            out_path = output_dir / f"{stem}_original.png"
            if needs_upscale:
                upscaled = self._get_upscaler().upscale(img)
                atomic_cv2_imwrite(upscaled, out_path)
            else:
                atomic_cv2_imwrite(img, out_path)
            result["outputs"].append(str(out_path))

        # === FACE DETECTION & CROPS ===
        if self.config.ENABLE_FACE_CROP:
            faces = self._get_face_detector().detect(img)
            result["faces_detected"] = len(faces)

            # Apply multi-person policy
            policy = getattr(self.config, 'MULTI_PERSON_POLICY', 'all')
            faces = filter_detections_by_policy(faces, policy)

            # Get cropping contract settings
            aspect_ratios = getattr(self.config, 'CROP_ASPECT_RATIOS', None)
            min_size = getattr(self.config, 'CROP_MIN_SIZE', (512, 512))

            for i, face in enumerate(faces):
                # Adjust bbox for aspect ratio if configured
                adjusted_bbox = adjust_crop_to_aspect_ratio(img, face['bbox'], aspect_ratios)
                face_crop = crop_with_padding(img, adjusted_bbox, self.config.FACE_PADDING)

                if min(face_crop.shape[:2]) < self.config.MIN_FACE_SIZE:
                    continue

                # Upscale face crop
                if self.config.ENABLE_UPSCALE:
                    face_crop = self._get_upscaler().upscale(face_crop)

                # Face restoration
                if self.config.ENABLE_FACE_RESTORATION:
                    face_crop = self._get_face_restorer().restore(face_crop)

                # Validate minimum size after processing
                if not validate_min_size(face_crop, min_size):
                    logger.warning(f"Face crop {stem}_face_{i} below min size {min_size}, skipping")
                    continue

                out_path = output_dir / f"{stem}_face_{i}.png"
                atomic_cv2_imwrite(face_crop, out_path)
                result["outputs"].append(str(out_path))

                # === UPPER BODY CROP ===
                if self.config.ENABLE_UPPER_BODY_CROP:
                    upper_bbox = compute_upper_body_bbox(
                        face['bbox'], img.shape, self.config.UPPER_BODY_RATIO
                    )
                    # Adjust for aspect ratio
                    upper_bbox = adjust_crop_to_aspect_ratio(img, upper_bbox, aspect_ratios)
                    upper_crop = img[upper_bbox[1]:upper_bbox[3], upper_bbox[0]:upper_bbox[2]]

                    if min(upper_crop.shape[:2]) >= self.config.MIN_BODY_SIZE:
                        if self.config.ENABLE_UPSCALE:
                            upper_crop = self._get_upscaler().upscale(upper_crop)

                        # Validate minimum size
                        if validate_min_size(upper_crop, min_size):
                            out_path = output_dir / f"{stem}_upper_{i}.png"
                            atomic_cv2_imwrite(upper_crop, out_path)
                            result["outputs"].append(str(out_path))

        # === BODY DETECTION & CROPS ===
        if self.config.ENABLE_BODY_CROP:
            bodies = self._get_body_detector().detect(img)
            result["bodies_detected"] = len(bodies)

            # Apply multi-person policy
            policy = getattr(self.config, 'MULTI_PERSON_POLICY', 'all')
            bodies = filter_detections_by_policy(bodies, policy)

            # Get cropping contract settings
            aspect_ratios = getattr(self.config, 'CROP_ASPECT_RATIOS', None)
            min_size = getattr(self.config, 'CROP_MIN_SIZE', (512, 512))

            for i, body in enumerate(bodies):
                # Adjust bbox for aspect ratio if configured
                adjusted_bbox = adjust_crop_to_aspect_ratio(img, body['bbox'], aspect_ratios)
                body_crop = crop_with_padding(img, adjusted_bbox, self.config.BODY_PADDING)

                if min(body_crop.shape[:2]) < self.config.MIN_BODY_SIZE:
                    continue

                if self.config.ENABLE_UPSCALE:
                    body_crop = self._get_upscaler().upscale(body_crop)

                # Validate minimum size after processing
                if not validate_min_size(body_crop, min_size):
                    logger.warning(f"Body crop {stem}_body_{i} below min size {min_size}, skipping")
                    continue

                out_path = output_dir / f"{stem}_body_{i}.png"
                atomic_cv2_imwrite(body_crop, out_path)
                result["outputs"].append(str(out_path))

        return result

    def process_directory(self, input_dir: Path, output_dir: Path) -> List[Dict]:
        """Process all images in a directory."""
        extensions = self.config.SUPPORTED_EXTENSIONS

        image_paths = sorted([
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        logger.info(f"Processing {len(image_paths)} images for enhancement...")

        output_dir.mkdir(parents=True, exist_ok=True)
        results = []

        for i, path in enumerate(image_paths, 1):
            logger.info(f"[{i}/{len(image_paths)}] {path.name}")

            result = self.process_image(path, output_dir)
            results.append(result)

            # Periodic GPU cleanup
            if i % self.config.CLEAR_CACHE_EVERY == 0:
                clear_gpu()

        return results

    def cleanup(self):
        """Unload all models."""
        if self.face_detector:
            self.face_detector.unload()
        if self.body_detector:
            self.body_detector.unload()
        if self.upscaler:
            self.upscaler.unload()
        if self.face_restorer:
            self.face_restorer.unload()
        clear_gpu()


def run_enhancement(
    input_dir: Path,
    output_dir: Path,
    config=None,
) -> Dict:
    """
    Run Stage 3: Cropping & Enhancement.

    Returns statistics dictionary.
    """
    pipeline_logger = get_pipeline_logger()
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("STAGE 3: Cropping & Enhancement")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    # Log configuration
    pipeline_logger.debug("Stage 3 configuration", extra={'extra_data': {
        'action': 'enhance_config',
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'enable_face_crop': config.ENABLE_FACE_CROP,
        'enable_body_crop': config.ENABLE_BODY_CROP,
        'enable_upper_body_crop': config.ENABLE_UPPER_BODY_CROP,
        'enable_upscale': config.ENABLE_UPSCALE,
        'enable_face_restoration': config.ENABLE_FACE_RESTORATION,
        'multi_person_policy': config.MULTI_PERSON_POLICY,
        'upscale_factor': config.UPSCALE_FACTOR,
    }})

    with log_external_call("model_load", "EnhancementPipeline", pipeline_logger) as call:
        pipeline = EnhancementPipeline(config)
        call.set_result(device=pipeline.device)

    log_gpu_status(pipeline_logger)

    results = pipeline.process_directory(input_dir, output_dir)
    pipeline.cleanup()

    # Stats
    total_outputs = sum(len(r["outputs"]) for r in results)
    total_faces = sum(r["faces_detected"] for r in results)
    total_bodies = sum(r["bodies_detected"] for r in results)

    # Count output types
    output_types = {"face": 0, "body": 0, "upper": 0, "original": 0}
    for r in results:
        for out_path in r["outputs"]:
            if "_face_" in out_path:
                output_types["face"] += 1
            elif "_body_" in out_path:
                output_types["body"] += 1
            elif "_upper_" in out_path:
                output_types["upper"] += 1
            elif "_original" in out_path:
                output_types["original"] += 1

    elapsed = time.time() - start_time
    pipeline_logger.debug("Stage 3 complete", extra={'extra_data': {
        'action': 'enhance_complete',
        'input_images': len(results),
        'output_images': total_outputs,
        'faces_detected': total_faces,
        'bodies_detected': total_bodies,
        'output_types': output_types,
        'elapsed_seconds': round(elapsed, 2),
    }})

    stats = {
        "input_images": len(results),
        "output_images": total_outputs,
        "faces_detected": total_faces,
        "bodies_detected": total_bodies,
        "results": results,
    }

    logger.info(f"Stage 3 complete: {len(results)} inputs -> {total_outputs} outputs")
    logger.info(f"  Faces detected: {total_faces}, Bodies detected: {total_bodies}")

    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Crop and enhance images")
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    args = parser.parse_args()

    stats = run_enhancement(args.input, args.output)
    print(f"\nResults: {stats['input_images']} inputs -> {stats['output_images']} outputs")

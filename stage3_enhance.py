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
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

import cv2
import numpy as np
import torch
from PIL import Image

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

        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

        self.model = RealESRGANer(
            scale=4,
            model_path=None,  # Auto-download
            model=model,
            tile=self.tile_size,
            tile_pad=10,
            pre_pad=0,
            half=True if 'cuda' in self.device else False,
            device=self.device,
        )
        logger.info("Real-ESRGAN loaded")

    def upscale(self, image: np.ndarray) -> np.ndarray:
        """Upscale image (BGR format)."""
        self.load()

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

            self.model = GFPGANer(
                model_path='GFPGANv1.4.pth',
                upscale=1,
                arch='clean',
                channel_multiplier=2,
                device=self.device,
            )
            logger.info("GFPGAN loaded")
        except ImportError:
            logger.warning("GFPGAN not installed, face restoration disabled")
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
            if needs_upscale:
                upscaled = self._get_upscaler().upscale(img)
                out_path = output_dir / f"{stem}_original.png"
                cv2.imwrite(str(out_path), upscaled)
            else:
                out_path = output_dir / f"{stem}_original.png"
                cv2.imwrite(str(out_path), img)
            result["outputs"].append(str(out_path))

        # === FACE DETECTION & CROPS ===
        if self.config.ENABLE_FACE_CROP:
            faces = self._get_face_detector().detect(img)
            result["faces_detected"] = len(faces)

            for i, face in enumerate(faces):
                face_crop = crop_with_padding(img, face['bbox'], self.config.FACE_PADDING)

                if min(face_crop.shape[:2]) < self.config.MIN_FACE_SIZE:
                    continue

                # Upscale face crop
                if self.config.ENABLE_UPSCALE:
                    face_crop = self._get_upscaler().upscale(face_crop)

                # Face restoration
                if self.config.ENABLE_FACE_RESTORATION:
                    face_crop = self._get_face_restorer().restore(face_crop)

                out_path = output_dir / f"{stem}_face_{i}.png"
                cv2.imwrite(str(out_path), face_crop)
                result["outputs"].append(str(out_path))

                # === UPPER BODY CROP ===
                if self.config.ENABLE_UPPER_BODY_CROP:
                    upper_bbox = compute_upper_body_bbox(
                        face['bbox'], img.shape, self.config.UPPER_BODY_RATIO
                    )
                    upper_crop = img[upper_bbox[1]:upper_bbox[3], upper_bbox[0]:upper_bbox[2]]

                    if min(upper_crop.shape[:2]) >= self.config.MIN_BODY_SIZE:
                        if self.config.ENABLE_UPSCALE:
                            upper_crop = self._get_upscaler().upscale(upper_crop)

                        out_path = output_dir / f"{stem}_upper_{i}.png"
                        cv2.imwrite(str(out_path), upper_crop)
                        result["outputs"].append(str(out_path))

        # === BODY DETECTION & CROPS ===
        if self.config.ENABLE_BODY_CROP:
            bodies = self._get_body_detector().detect(img)
            result["bodies_detected"] = len(bodies)

            for i, body in enumerate(bodies):
                body_crop = crop_with_padding(img, body['bbox'], self.config.BODY_PADDING)

                if min(body_crop.shape[:2]) < self.config.MIN_BODY_SIZE:
                    continue

                if self.config.ENABLE_UPSCALE:
                    body_crop = self._get_upscaler().upscale(body_crop)

                out_path = output_dir / f"{stem}_body_{i}.png"
                cv2.imwrite(str(out_path), body_crop)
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
    logger.info("=" * 60)
    logger.info("STAGE 3: Cropping & Enhancement")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    pipeline = EnhancementPipeline(config)
    results = pipeline.process_directory(input_dir, output_dir)
    pipeline.cleanup()

    # Stats
    total_outputs = sum(len(r["outputs"]) for r in results)
    total_faces = sum(r["faces_detected"] for r in results)
    total_bodies = sum(r["bodies_detected"] for r in results)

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

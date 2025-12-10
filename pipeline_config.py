#!/usr/bin/env python3
"""
Unified Pipeline Configuration for RunPod
==========================================

Streamlined configuration for the LoRA image curation pipeline.
Designed for RTX 6000 Pro on RunPod.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Set


@dataclass
class PipelineConfig:
    """
    Configuration for the streamlined image curation pipeline.

    Stages:
    1. Duplicate Removal (pHash + CLIP embeddings)
    2. Initial Quality Scoring (aesthetic, blur, brightness)
    3. Cropping & Enhancement (face/body crops, upscaling)
    4. Post-Enhancement Scoring (quality delta tracking)
    5. Detailed Captioning (uncensored, full-body descriptions)
    """

    # ==========================================================================
    # PATH CONFIGURATION
    # ==========================================================================

    INPUT_DIR: Path = field(default_factory=lambda: Path("input"))
    OUTPUT_DIR: Path = field(default_factory=lambda: Path("output"))
    MODEL_CACHE: Path = field(default_factory=lambda: Path("models"))

    @property
    def stage1_dedup_dir(self) -> Path:
        """After duplicate removal"""
        return self.OUTPUT_DIR / "1_deduplicated"

    @property
    def stage2_scored_dir(self) -> Path:
        """After initial scoring (metadata only, images stay in place)"""
        return self.OUTPUT_DIR / "2_initial_scored"

    @property
    def stage3_enhanced_dir(self) -> Path:
        """After cropping and enhancement"""
        return self.OUTPUT_DIR / "3_enhanced"

    @property
    def stage4_rescored_dir(self) -> Path:
        """After post-enhancement scoring"""
        return self.OUTPUT_DIR / "4_rescored"

    @property
    def final_dir(self) -> Path:
        """Final output with images + captions"""
        return self.OUTPUT_DIR / "final"

    @property
    def metadata_csv(self) -> Path:
        """Pipeline metadata and scoring CSV"""
        return self.OUTPUT_DIR / "pipeline_metadata.csv"

    # ==========================================================================
    # STAGE 1: DUPLICATE REMOVAL
    # ==========================================================================

    # Perceptual hash threshold (Hamming distance, lower = stricter)
    PHASH_THRESHOLD: int = 8

    # CLIP embedding similarity threshold for near-duplicates
    CLIP_SIMILARITY_THRESHOLD: float = 0.92

    # CLIP model for embeddings
    CLIP_MODEL: str = "ViT-L/14"

    # Batch size for CLIP inference
    CLIP_BATCH_SIZE: int = 32  # RTX 6000 Pro can handle large batches

    # ==========================================================================
    # STAGE 2 & 4: QUALITY SCORING
    # ==========================================================================

    # Aesthetic score threshold (0-10 scale)
    MIN_AESTHETIC_SCORE: float = 4.5

    # Blur detection (Laplacian variance, lower = blurrier)
    MIN_BLUR_SCORE: float = 50.0

    # Brightness range (0-255 mean)
    MIN_BRIGHTNESS: float = 30.0
    MAX_BRIGHTNESS: float = 230.0

    # ==========================================================================
    # STAGE 3: CROPPING & ENHANCEMENT
    # ==========================================================================

    # Face detection (RetinaFace via InsightFace)
    ENABLE_FACE_CROP: bool = True
    FACE_PADDING: float = 0.4  # 40% padding around face
    MIN_FACE_SIZE: int = 64
    FACE_CONFIDENCE: float = 0.5

    # Body detection (YOLOv8)
    ENABLE_BODY_CROP: bool = True
    BODY_PADDING: float = 0.1  # 10% padding around body
    MIN_BODY_SIZE: int = 128
    BODY_CONFIDENCE: float = 0.5
    YOLO_MODEL: str = "yolov8x.pt"

    # Upper body crop (head + shoulders + chest)
    ENABLE_UPPER_BODY_CROP: bool = True
    UPPER_BODY_RATIO: float = 2.5  # How much below face to include

    # Keep original image alongside crops
    KEEP_ORIGINAL: bool = True

    # Real-ESRGAN upscaling
    ENABLE_UPSCALE: bool = True
    UPSCALE_FACTOR: int = 2  # 2x or 4x
    UPSCALE_MIN_DIM: int = 768  # Skip if min dimension >= this
    UPSCALE_TILE_SIZE: int = 0  # 0 = no tiling (RTX 6000 has plenty VRAM)

    # Face restoration (GFPGAN for face crops)
    ENABLE_FACE_RESTORATION: bool = True
    FACE_RESTORATION_STRENGTH: float = 0.5

    # ==========================================================================
    # STAGE 5: CAPTIONING
    # ==========================================================================

    # Captioning model - using uncensored model for full body descriptions
    # Options: "qwen2.5-vl-72b", "cogvlm2", "llava-next", "internvl2"
    CAPTION_MODEL: str = "Qwen/Qwen2.5-VL-72B-Instruct"  # Best quality, fits on RTX 6000

    # Fallback if 72B doesn't fit
    CAPTION_MODEL_FALLBACK: str = "Qwen/Qwen2.5-VL-32B-Instruct"

    # Trigger word for LoRA training
    TRIGGER_WORD: str = "TOK woman"

    # Caption style
    CAPTION_MAX_LENGTH: int = 300  # Detailed descriptions
    CAPTION_TEMPERATURE: float = 0.7

    # Include full body description without censorship
    CAPTION_UNCENSORED: bool = True

    # ==========================================================================
    # GENERAL SETTINGS
    # ==========================================================================

    SUPPORTED_EXTENSIONS: Set[str] = field(
        default_factory=lambda: {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
    )

    OUTPUT_FORMAT: str = "png"  # "png" or "jpeg"
    JPEG_QUALITY: int = 95

    # Device (auto-detect)
    DEVICE: Optional[str] = None  # None = auto, or "cuda", "cpu"

    # Memory management
    CLEAR_CACHE_EVERY: int = 10  # Clear GPU cache every N images

    def __post_init__(self):
        """Convert string paths to Path objects."""
        if isinstance(self.INPUT_DIR, str):
            self.INPUT_DIR = Path(self.INPUT_DIR)
        if isinstance(self.OUTPUT_DIR, str):
            self.OUTPUT_DIR = Path(self.OUTPUT_DIR)
        if isinstance(self.MODEL_CACHE, str):
            self.MODEL_CACHE = Path(self.MODEL_CACHE)

    def create_directories(self):
        """Create all output directories."""
        for path in [
            self.OUTPUT_DIR,
            self.stage1_dedup_dir,
            self.stage2_scored_dir,
            self.stage3_enhanced_dir,
            self.stage4_rescored_dir,
            self.final_dir,
            self.MODEL_CACHE,
        ]:
            path.mkdir(parents=True, exist_ok=True)


def get_config() -> PipelineConfig:
    """Get default pipeline configuration."""
    return PipelineConfig()

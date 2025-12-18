#!/usr/bin/env python3
"""
Pipeline Utilities
==================

Shared utilities for atomic writes, manifest tracking, and run management.
Ensures the pipeline is resumable and idempotent.
"""

import hashlib
import json
import os
import random
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# ATOMIC FILE OPERATIONS
# =============================================================================

def atomic_write_image(src_path: Path, dst_path: Path) -> bool:
    """
    Atomically write an image file using temp file + rename.

    Args:
        src_path: Source file to copy from
        dst_path: Destination path

    Returns:
        True if successful, False otherwise
    """
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to temp file in same directory, then atomic rename
    fd, tmp_path = tempfile.mkstemp(
        suffix=dst_path.suffix,
        dir=dst_path.parent,
        prefix='.tmp_'
    )
    try:
        os.close(fd)
        shutil.copy2(src_path, tmp_path)
        os.rename(tmp_path, dst_path)
        return True
    except Exception as e:
        logger.error(f"Atomic write failed {src_path} -> {dst_path}: {e}")
        # Clean up temp file if it exists
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


def atomic_write_bytes(data: bytes, dst_path: Path) -> bool:
    """
    Atomically write bytes to a file.

    Args:
        data: Bytes to write
        dst_path: Destination path

    Returns:
        True if successful, False otherwise
    """
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        suffix=dst_path.suffix,
        dir=dst_path.parent,
        prefix='.tmp_'
    )
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.rename(tmp_path, dst_path)
        return True
    except Exception as e:
        logger.error(f"Atomic write bytes failed -> {dst_path}: {e}")
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


def atomic_write_json(data: Any, dst_path: Path, indent: int = 2) -> bool:
    """
    Atomically write JSON data to a file.

    Args:
        data: JSON-serializable data
        dst_path: Destination path
        indent: JSON indentation (default 2)

    Returns:
        True if successful, False otherwise
    """
    try:
        json_bytes = json.dumps(data, indent=indent, default=str).encode('utf-8')
        return atomic_write_bytes(json_bytes, dst_path)
    except Exception as e:
        logger.error(f"Atomic write JSON failed -> {dst_path}: {e}")
        return False


def atomic_write_text(text: str, dst_path: Path) -> bool:
    """
    Atomically write text to a file.

    Args:
        text: Text content
        dst_path: Destination path

    Returns:
        True if successful, False otherwise
    """
    return atomic_write_bytes(text.encode('utf-8'), dst_path)


def atomic_cv2_imwrite(image, dst_path: Path, params=None) -> bool:
    """
    Atomically write an image using cv2.imwrite.

    Args:
        image: OpenCV image (numpy array)
        dst_path: Destination path
        params: Optional cv2.imwrite params

    Returns:
        True if successful, False otherwise
    """
    import cv2

    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_path = tempfile.mkstemp(
        suffix=dst_path.suffix,
        dir=dst_path.parent,
        prefix='.tmp_'
    )
    try:
        os.close(fd)
        if params:
            success = cv2.imwrite(tmp_path, image, params)
        else:
            success = cv2.imwrite(tmp_path, image)

        if success:
            os.rename(tmp_path, dst_path)
            return True
        else:
            os.unlink(tmp_path)
            return False
    except Exception as e:
        logger.error(f"Atomic cv2 imwrite failed -> {dst_path}: {e}")
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        return False


# =============================================================================
# FILE HASHING
# =============================================================================

def compute_file_hash(path: Path, algorithm: str = 'sha256') -> str:
    """
    Compute hash of a file.

    Args:
        path: File path
        algorithm: Hash algorithm (default sha256)

    Returns:
        Hex digest of file hash
    """
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# RUN ID MANAGEMENT
# =============================================================================

def generate_run_id() -> str:
    """
    Generate a unique run ID.

    Format: YYYYMMDD_HHMMSS_XXXX (timestamp + 4 random hex chars)
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    random_suffix = ''.join(random.choices('0123456789abcdef', k=4))
    return f"{timestamp}_{random_suffix}"


def load_run_state(output_dir: Path) -> Optional[Dict]:
    """
    Load existing run state from output directory.

    Args:
        output_dir: Pipeline output directory

    Returns:
        Run state dict if exists, None otherwise
    """
    state_path = output_dir / 'run_state.json'
    if state_path.exists():
        try:
            with open(state_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load run state: {e}")
    return None


def save_run_state(output_dir: Path, state: Dict) -> bool:
    """
    Save run state to output directory.

    Args:
        output_dir: Pipeline output directory
        state: Run state dictionary

    Returns:
        True if successful
    """
    state_path = output_dir / 'run_state.json'
    state['updated_at'] = datetime.now().isoformat()
    return atomic_write_json(state, state_path)


# =============================================================================
# MANIFEST MANAGEMENT
# =============================================================================

class StageManifest:
    """
    Tracks processed files for a pipeline stage.

    Enables resumable processing by tracking:
    - Which input files have been processed
    - What outputs were generated
    - Processing metadata (timestamps, hashes)
    """

    def __init__(self, stage_dir: Path, stage_name: str):
        self.stage_dir = Path(stage_dir)
        self.stage_name = stage_name
        self.manifest_path = self.stage_dir / f'{stage_name}.manifest.json'
        self._data: Dict = self._load()

    def _load(self) -> Dict:
        """Load manifest from disk or create empty."""
        if self.manifest_path.exists():
            try:
                with open(self.manifest_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load manifest {self.manifest_path}: {e}")

        return {
            'stage': self.stage_name,
            'created_at': datetime.now().isoformat(),
            'processed': {},  # input_hash -> {outputs, metadata}
        }

    def save(self) -> bool:
        """Save manifest to disk atomically."""
        self._data['updated_at'] = datetime.now().isoformat()
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        return atomic_write_json(self._data, self.manifest_path)

    def is_processed(self, input_path: Path) -> bool:
        """Check if an input file has been processed."""
        key = self._get_key(input_path)
        return key in self._data['processed']

    def get_processed_keys(self) -> Set[str]:
        """Get set of all processed input keys."""
        return set(self._data['processed'].keys())

    def mark_processed(
        self,
        input_path: Path,
        outputs: List[Path],
        metadata: Optional[Dict] = None,
    ) -> None:
        """
        Mark an input file as processed.

        Args:
            input_path: The input file that was processed
            outputs: List of output files generated
            metadata: Optional additional metadata
        """
        key = self._get_key(input_path)
        self._data['processed'][key] = {
            'input_name': input_path.name,
            'input_hash': compute_file_hash(input_path) if input_path.exists() else None,
            'outputs': [str(p) for p in outputs],
            'processed_at': datetime.now().isoformat(),
            'metadata': metadata or {},
        }

    def get_entry(self, input_path: Path) -> Optional[Dict]:
        """Get the processing entry for an input file."""
        key = self._get_key(input_path)
        return self._data['processed'].get(key)

    def _get_key(self, input_path: Path) -> str:
        """
        Get stable key for an input file.
        Uses filename as key (assumes unique names within input dir).
        """
        return input_path.name

    @property
    def total_processed(self) -> int:
        """Number of files processed."""
        return len(self._data['processed'])

    def clear(self) -> None:
        """Clear all processed entries."""
        self._data['processed'] = {}


def get_unprocessed_files(
    input_paths: List[Path],
    manifest: StageManifest,
) -> List[Path]:
    """
    Filter input paths to only those not yet processed.

    Args:
        input_paths: All input file paths
        manifest: Stage manifest tracking processed files

    Returns:
        List of paths that need processing
    """
    processed_keys = manifest.get_processed_keys()
    return [p for p in input_paths if p.name not in processed_keys]


# =============================================================================
# RANDOM SEED MANAGEMENT
# =============================================================================

def set_random_seeds(seed: Optional[int]) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed (None for non-deterministic)
    """
    if seed is None:
        return

    import random
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    logger.info(f"Random seeds set to {seed}")


# =============================================================================
# TRAINING PACKAGING (FLUX/Kohya compatible)
# =============================================================================

def generate_dataset_toml(
    output_dir: Path,
    image_dir: Path,
    trigger_word: str,
    num_repeats: int = 10,
    resolution: int = 512,
    caption_extension: str = ".txt",
) -> Path:
    """
    Generate dataset.toml for FLUX/Kohya-style LoRA training.

    Args:
        output_dir: Directory to write dataset.toml
        image_dir: Directory containing images and captions
        trigger_word: Trigger word for the character
        num_repeats: Number of repeats per image
        resolution: Training resolution
        caption_extension: Extension for caption files

    Returns:
        Path to generated dataset.toml
    """
    toml_content = f'''# Dataset configuration for FLUX/Kohya LoRA training
# Generated by NeMo Pipeline

[general]
shuffle_caption = true
caption_extension = "{caption_extension}"
keep_tokens = 1

[[datasets]]
resolution = {resolution}
batch_size = 1

  [[datasets.subsets]]
  image_dir = "{image_dir.absolute()}"
  num_repeats = {num_repeats}
  caption_extension = "{caption_extension}"
'''

    toml_path = output_dir / "dataset.toml"
    if atomic_write_text(toml_content, toml_path):
        logger.info(f"Generated dataset.toml at {toml_path}")
        return toml_path
    return None


def split_train_val(
    source_dir: Path,
    train_dir: Path,
    val_dir: Path,
    val_ratio: float = 0.1,
    min_images_for_split: int = 20,
    extensions: Set[str] = None,
    seed: Optional[int] = None,
) -> Dict:
    """
    Split images into train/val directories.

    Only performs split if there are enough images.

    Args:
        source_dir: Directory containing source images
        train_dir: Output directory for training images
        val_dir: Output directory for validation images
        val_ratio: Fraction of images for validation
        min_images_for_split: Minimum images required to perform split
        extensions: Allowed image extensions
        seed: Random seed for reproducibility

    Returns:
        Dictionary with split statistics
    """
    import random
    import shutil

    if extensions is None:
        extensions = {".jpg", ".jpeg", ".png", ".webp"}

    # Get all images
    images = sorted([
        f for f in source_dir.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    ])

    stats = {
        "total_images": len(images),
        "split_performed": False,
        "train_count": 0,
        "val_count": 0,
    }

    if len(images) < min_images_for_split:
        logger.info(f"Only {len(images)} images, skipping train/val split (need {min_images_for_split}+)")
        return stats

    # Set seed for reproducible split
    if seed is not None:
        random.seed(seed)

    # Shuffle and split
    shuffled = list(images)
    random.shuffle(shuffled)

    val_count = max(1, int(len(shuffled) * val_ratio))
    val_images = shuffled[:val_count]
    train_images = shuffled[val_count:]

    # Create directories
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # Copy images and their captions
    for img in train_images:
        shutil.copy2(img, train_dir / img.name)
        # Copy caption if exists
        caption_path = img.with_suffix('.txt')
        if caption_path.exists():
            shutil.copy2(caption_path, train_dir / caption_path.name)

    for img in val_images:
        shutil.copy2(img, val_dir / img.name)
        caption_path = img.with_suffix('.txt')
        if caption_path.exists():
            shutil.copy2(caption_path, val_dir / caption_path.name)

    stats["split_performed"] = True
    stats["train_count"] = len(train_images)
    stats["val_count"] = len(val_images)

    logger.info(f"Split complete: {len(train_images)} train, {len(val_images)} val")

    return stats

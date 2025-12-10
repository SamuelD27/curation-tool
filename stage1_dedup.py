#!/usr/bin/env python3
"""
Stage 1: Duplicate Removal
==========================

Removes duplicate and near-duplicate images using:
1. Perceptual hashing (pHash) for exact/near-exact duplicates
2. CLIP embeddings for semantic duplicates

Keeps the highest quality image from each duplicate cluster.
"""

import shutil
from pathlib import Path
from typing import List, Dict, Tuple
import logging

import numpy as np
import torch
from PIL import Image
import imagehash

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def check_cuda_compatibility() -> bool:
    """Check if PyTorch CUDA kernels can actually run on this GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        # Try a simple CUDA operation to check kernel compatibility
        x = torch.tensor([1.0, 2.0, 3.0], device='cuda')
        y = x * 2
        _ = y.cpu()
        return True
    except RuntimeError as e:
        if "no kernel image is available" in str(e):
            logger.warning(f"GPU detected but CUDA kernels incompatible: {e}")
            return False
        raise


class DuplicateRemover:
    """Removes duplicate images using pHash and CLIP embeddings."""

    def __init__(
        self,
        phash_threshold: int = 8,
        clip_threshold: float = 0.92,
        clip_model: str = "ViT-L/14",
        batch_size: int = 32,
        device: str = None,
    ):
        self.phash_threshold = phash_threshold
        self.clip_threshold = clip_threshold
        self.clip_model_name = clip_model
        self.batch_size = batch_size

        # Device detection with compatibility check
        if device:
            self.device = torch.device(device)
        elif torch.cuda.is_available() and check_cuda_compatibility():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
            if torch.cuda.is_available():
                logger.warning("CUDA available but incompatible, falling back to CPU")

        logger.info(f"Using device: {self.device}")

        self.clip_model = None
        self.clip_preprocess = None

    def _load_clip(self):
        """Lazy load CLIP model."""
        if self.clip_model is not None:
            return

        import open_clip

        logger.info(f"Loading CLIP model: {self.clip_model_name}")
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            self.clip_model_name,
            pretrained="openai",
            device=self.device,
        )
        self.clip_model.eval()
        logger.info("CLIP model loaded")

    def compute_phash(self, image_path: Path) -> imagehash.ImageHash:
        """Compute perceptual hash for an image."""
        try:
            with Image.open(image_path) as img:
                return imagehash.phash(img)
        except Exception as e:
            logger.warning(f"Failed to compute pHash for {image_path}: {e}")
            return None

    def compute_clip_embedding(self, image_path: Path) -> np.ndarray:
        """Compute CLIP embedding for a single image."""
        self._load_clip()

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                image_tensor = self.clip_preprocess(img).unsqueeze(0).to(self.device)

            with torch.no_grad():
                embedding = self.clip_model.encode_image(image_tensor)
                embedding = embedding / embedding.norm(dim=-1, keepdim=True)
                return embedding.cpu().numpy().flatten()
        except Exception as e:
            logger.warning(f"Failed to compute CLIP embedding for {image_path}: {e}")
            return None

    def compute_clip_embeddings_batch(self, image_paths: List[Path]) -> Dict[Path, np.ndarray]:
        """Compute CLIP embeddings for a batch of images."""
        self._load_clip()

        embeddings = {}
        valid_paths = []
        valid_tensors = []

        for path in image_paths:
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    tensor = self.clip_preprocess(img)
                    valid_paths.append(path)
                    valid_tensors.append(tensor)
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")
                continue

        if not valid_tensors:
            return embeddings

        # Process in batches
        for i in range(0, len(valid_tensors), self.batch_size):
            batch_paths = valid_paths[i:i + self.batch_size]
            batch_tensors = torch.stack(valid_tensors[i:i + self.batch_size]).to(self.device)

            with torch.no_grad():
                batch_embeddings = self.clip_model.encode_image(batch_tensors)
                batch_embeddings = batch_embeddings / batch_embeddings.norm(dim=-1, keepdim=True)
                batch_embeddings = batch_embeddings.cpu().numpy()

            for path, emb in zip(batch_paths, batch_embeddings):
                embeddings[path] = emb

        return embeddings

    def find_phash_duplicates(
        self,
        image_paths: List[Path]
    ) -> Tuple[List[Path], List[Tuple[Path, Path, int]]]:
        """
        Find exact/near-exact duplicates using pHash.

        Returns:
            - List of paths to keep
            - List of duplicate pairs (kept, removed, hamming_distance)
        """
        logger.info(f"Computing pHash for {len(image_paths)} images...")

        hashes = {}
        for path in image_paths:
            h = self.compute_phash(path)
            if h is not None:
                hashes[path] = h

        # Find duplicates
        paths = list(hashes.keys())
        to_remove = set()
        duplicate_pairs = []

        for i in range(len(paths)):
            if paths[i] in to_remove:
                continue

            for j in range(i + 1, len(paths)):
                if paths[j] in to_remove:
                    continue

                distance = hashes[paths[i]] - hashes[paths[j]]
                if distance <= self.phash_threshold:
                    # Keep the one with larger file size (usually higher quality)
                    size_i = paths[i].stat().st_size
                    size_j = paths[j].stat().st_size

                    if size_i >= size_j:
                        to_remove.add(paths[j])
                        duplicate_pairs.append((paths[i], paths[j], distance))
                    else:
                        to_remove.add(paths[i])
                        duplicate_pairs.append((paths[j], paths[i], distance))
                        break  # paths[i] is removed, move to next

        kept = [p for p in paths if p not in to_remove]
        logger.info(f"pHash: Keeping {len(kept)}, removing {len(to_remove)} duplicates")

        return kept, duplicate_pairs

    def find_clip_duplicates(
        self,
        image_paths: List[Path]
    ) -> Tuple[List[Path], List[Tuple[Path, Path, float]]]:
        """
        Find semantic duplicates using CLIP embeddings.

        Returns:
            - List of paths to keep
            - List of duplicate pairs (kept, removed, similarity)
        """
        logger.info(f"Computing CLIP embeddings for {len(image_paths)} images...")

        embeddings = self.compute_clip_embeddings_batch(image_paths)

        paths = list(embeddings.keys())
        to_remove = set()
        duplicate_pairs = []

        logger.info("Finding semantic duplicates...")

        for i in range(len(paths)):
            if paths[i] in to_remove:
                continue

            for j in range(i + 1, len(paths)):
                if paths[j] in to_remove:
                    continue

                # Cosine similarity
                similarity = float(np.dot(embeddings[paths[i]], embeddings[paths[j]]))

                if similarity >= self.clip_threshold:
                    # Keep the one with larger file size
                    size_i = paths[i].stat().st_size
                    size_j = paths[j].stat().st_size

                    if size_i >= size_j:
                        to_remove.add(paths[j])
                        duplicate_pairs.append((paths[i], paths[j], similarity))
                    else:
                        to_remove.add(paths[i])
                        duplicate_pairs.append((paths[j], paths[i], similarity))
                        break

        kept = [p for p in paths if p not in to_remove]
        logger.info(f"CLIP: Keeping {len(kept)}, removing {len(to_remove)} duplicates")

        return kept, duplicate_pairs

    def remove_duplicates(
        self,
        input_dir: Path,
        output_dir: Path,
        extensions: set = None,
    ) -> Dict:
        """
        Run full duplicate removal pipeline.

        Returns:
            Statistics dict with counts and duplicate info
        """
        if extensions is None:
            extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

        # Get all images
        image_paths = sorted([
            f for f in input_dir.iterdir()
            if f.is_file() and f.suffix.lower() in extensions
        ])

        logger.info(f"Found {len(image_paths)} images in {input_dir}")

        if not image_paths:
            return {"total": 0, "kept": 0, "removed": 0}

        stats = {
            "total": len(image_paths),
            "phash_duplicates": [],
            "clip_duplicates": [],
        }

        # Stage 1: pHash duplicates
        kept_after_phash, phash_dupes = self.find_phash_duplicates(image_paths)
        stats["phash_duplicates"] = phash_dupes

        # Stage 2: CLIP duplicates (on remaining images)
        if len(kept_after_phash) > 1:
            kept_final, clip_dupes = self.find_clip_duplicates(kept_after_phash)
            stats["clip_duplicates"] = clip_dupes
        else:
            kept_final = kept_after_phash

        stats["kept"] = len(kept_final)
        stats["removed"] = stats["total"] - stats["kept"]

        # Copy kept images to output
        output_dir.mkdir(parents=True, exist_ok=True)

        for path in kept_final:
            dst = output_dir / path.name
            shutil.copy2(path, dst)

        logger.info(f"Copied {len(kept_final)} unique images to {output_dir}")

        # Cleanup CLIP model
        self.clip_model = None
        self.clip_preprocess = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return stats


def run_dedup(
    input_dir: Path,
    output_dir: Path,
    config=None,
) -> Dict:
    """
    Run Stage 1: Duplicate Removal.

    Args:
        input_dir: Directory containing input images
        output_dir: Directory for deduplicated output
        config: PipelineConfig object (optional)

    Returns:
        Statistics dictionary
    """
    logger.info("=" * 60)
    logger.info("STAGE 1: Duplicate Removal")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    remover = DuplicateRemover(
        phash_threshold=config.PHASH_THRESHOLD,
        clip_threshold=config.CLIP_SIMILARITY_THRESHOLD,
        clip_model=config.CLIP_MODEL,
        batch_size=config.CLIP_BATCH_SIZE,
        device=config.DEVICE,
    )

    stats = remover.remove_duplicates(
        input_dir=input_dir,
        output_dir=output_dir,
        extensions=config.SUPPORTED_EXTENSIONS,
    )

    logger.info(f"Stage 1 complete: {stats['kept']}/{stats['total']} images kept")
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Remove duplicate images")
    parser.add_argument("--input", "-i", type=Path, default=Path("input"))
    parser.add_argument("--output", "-o", type=Path, default=Path("output/1_deduplicated"))
    args = parser.parse_args()

    stats = run_dedup(args.input, args.output)
    print(f"\nResults: {stats['kept']}/{stats['total']} images kept")

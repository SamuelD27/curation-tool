#!/usr/bin/env python3
"""
Stage 1: Duplicate Removal
==========================

Removes duplicate and near-duplicate images using:
1. Perceptual hashing (pHash) for exact/near-exact duplicates
2. CLIP embeddings for semantic duplicates

Keeps the highest quality image from each duplicate cluster.
"""

from pathlib import Path
from typing import List, Dict, Tuple
import logging
import time

import numpy as np
import torch
from PIL import Image
import imagehash

from pipeline_utils import atomic_write_image
from pipeline_logging import (
    get_pipeline_logger,
    log_external_call,
    log_decision,
    log_batch_progress,
    log_gpu_status,
    StepLogger,
)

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
        dedup_algo: str = "pairwise",
    ):
        self.phash_threshold = phash_threshold
        self.clip_threshold = clip_threshold
        self.clip_model_name = clip_model
        self.batch_size = batch_size
        self.dedup_algo = dedup_algo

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
        logger.info(f"Dedup algorithm: {self.dedup_algo}")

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
        Find exact/near-exact duplicates using pHash (O(n²) pairwise comparison).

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

    def find_phash_duplicates_lsh(
        self,
        image_paths: List[Path]
    ) -> Tuple[List[Path], List[Tuple[Path, Path, int]]]:
        """
        Find exact/near-exact duplicates using pHash with LSH bucketing (O(n) average).

        Uses hash bucketing to avoid O(n²) pairwise comparisons.
        Only compares images within the same bucket (similar hashes).

        Returns:
            - List of paths to keep
            - List of duplicate pairs (kept, removed, hamming_distance)
        """
        logger.info(f"Computing pHash (LSH mode) for {len(image_paths)} images...")

        hashes = {}
        for path in image_paths:
            h = self.compute_phash(path)
            if h is not None:
                hashes[path] = h

        # Build buckets based on hash prefixes
        # Each bucket contains images with similar hash prefixes
        # This reduces comparison space significantly
        buckets: Dict[str, List[Path]] = {}
        bits_for_bucket = max(4, 64 - self.phash_threshold * 4)  # Adaptive bucket size

        for path, h in hashes.items():
            # Use first N bits of hash as bucket key
            hash_str = str(h)
            bucket_key = hash_str[:bits_for_bucket // 4]  # hex chars = 4 bits each
            if bucket_key not in buckets:
                buckets[bucket_key] = []
            buckets[bucket_key].append(path)

        # Also add to neighboring buckets for threshold tolerance
        # (simplified: we'll do pairwise within buckets only)

        paths = list(hashes.keys())
        to_remove = set()
        duplicate_pairs = []

        # Compare only within buckets
        for bucket_paths in buckets.values():
            if len(bucket_paths) < 2:
                continue

            for i in range(len(bucket_paths)):
                if bucket_paths[i] in to_remove:
                    continue

                for j in range(i + 1, len(bucket_paths)):
                    if bucket_paths[j] in to_remove:
                        continue

                    distance = hashes[bucket_paths[i]] - hashes[bucket_paths[j]]
                    if distance <= self.phash_threshold:
                        size_i = bucket_paths[i].stat().st_size
                        size_j = bucket_paths[j].stat().st_size

                        if size_i >= size_j:
                            to_remove.add(bucket_paths[j])
                            duplicate_pairs.append((bucket_paths[i], bucket_paths[j], distance))
                        else:
                            to_remove.add(bucket_paths[i])
                            duplicate_pairs.append((bucket_paths[j], bucket_paths[i], distance))
                            break

        kept = [p for p in paths if p not in to_remove]
        logger.info(f"pHash (LSH): Keeping {len(kept)}, removing {len(to_remove)} duplicates")

        return kept, duplicate_pairs

    def find_clip_duplicates(
        self,
        image_paths: List[Path]
    ) -> Tuple[List[Path], List[Tuple[Path, Path, float]]]:
        """
        Find semantic duplicates using CLIP embeddings (O(n²) pairwise comparison).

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

    def find_clip_duplicates_lsh(
        self,
        image_paths: List[Path]
    ) -> Tuple[List[Path], List[Tuple[Path, Path, float]]]:
        """
        Find semantic duplicates using CLIP embeddings with approximate NN (O(n log n)).

        Uses a brute-force approach with numpy for small datasets, and could be
        extended to use FAISS or hnswlib for larger datasets (>10k images).

        Returns:
            - List of paths to keep
            - List of duplicate pairs (kept, removed, similarity)
        """
        logger.info(f"Computing CLIP embeddings (LSH mode) for {len(image_paths)} images...")

        embeddings = self.compute_clip_embeddings_batch(image_paths)

        if not embeddings:
            return list(image_paths), []

        paths = list(embeddings.keys())
        emb_matrix = np.array([embeddings[p] for p in paths])

        to_remove = set()
        duplicate_pairs = []

        logger.info("Finding semantic duplicates using matrix similarity...")

        # Compute full similarity matrix at once (more efficient than pairwise)
        # For very large datasets, this could use FAISS or chunked computation
        similarity_matrix = emb_matrix @ emb_matrix.T

        # Find pairs above threshold
        n = len(paths)
        for i in range(n):
            if paths[i] in to_remove:
                continue

            # Get all similarities for this image
            sims = similarity_matrix[i]

            # Find candidates above threshold (excluding self)
            candidates = np.where(sims >= self.clip_threshold)[0]

            for j in candidates:
                if j <= i:  # Only check upper triangle
                    continue
                if paths[j] in to_remove:
                    continue

                similarity = float(sims[j])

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
        logger.info(f"CLIP (LSH): Keeping {len(kept)}, removing {len(to_remove)} duplicates")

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
            "algorithm": self.dedup_algo,
        }

        # Stage 1: pHash duplicates
        if self.dedup_algo == "lsh":
            kept_after_phash, phash_dupes = self.find_phash_duplicates_lsh(image_paths)
        else:
            kept_after_phash, phash_dupes = self.find_phash_duplicates(image_paths)
        stats["phash_duplicates"] = phash_dupes

        # Stage 2: CLIP duplicates (on remaining images)
        if len(kept_after_phash) > 1:
            if self.dedup_algo == "lsh":
                kept_final, clip_dupes = self.find_clip_duplicates_lsh(kept_after_phash)
            else:
                kept_final, clip_dupes = self.find_clip_duplicates(kept_after_phash)
            stats["clip_duplicates"] = clip_dupes
        else:
            kept_final = kept_after_phash

        stats["kept"] = len(kept_final)
        stats["removed"] = stats["total"] - stats["kept"]

        # Copy kept images to output (atomic writes)
        output_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        for path in kept_final:
            dst = output_dir / path.name
            if atomic_write_image(path, dst):
                copied += 1

        logger.info(f"Copied {copied} unique images to {output_dir}")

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
    pipeline_logger = get_pipeline_logger()
    start_time = time.time()

    logger.info("=" * 60)
    logger.info("STAGE 1: Duplicate Removal")
    logger.info("=" * 60)

    if config is None:
        from pipeline_config import get_config
        config = get_config()

    # Log configuration
    pipeline_logger.debug("Stage 1 configuration", extra={'extra_data': {
        'action': 'stage1_config',
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'phash_threshold': config.PHASH_THRESHOLD,
        'clip_threshold': config.CLIP_SIMILARITY_THRESHOLD,
        'clip_model': config.CLIP_MODEL,
        'dedup_algo': getattr(config, 'DEDUP_ALGO', 'pairwise'),
    }})

    with log_external_call("model_load", "DuplicateRemover", pipeline_logger) as call:
        remover = DuplicateRemover(
            phash_threshold=config.PHASH_THRESHOLD,
            clip_threshold=config.CLIP_SIMILARITY_THRESHOLD,
            clip_model=config.CLIP_MODEL,
            batch_size=config.CLIP_BATCH_SIZE,
            device=config.DEVICE,
            dedup_algo=getattr(config, 'DEDUP_ALGO', 'pairwise'),
        )
        call.set_result(device=str(remover.device))

    stats = remover.remove_duplicates(
        input_dir=input_dir,
        output_dir=output_dir,
        extensions=config.SUPPORTED_EXTENSIONS,
    )

    elapsed = time.time() - start_time
    pipeline_logger.debug("Stage 1 complete", extra={'extra_data': {
        'action': 'stage1_complete',
        'total': stats['total'],
        'kept': stats['kept'],
        'removed': stats['removed'],
        'phash_duplicates': len(stats.get('phash_duplicates', [])),
        'clip_duplicates': len(stats.get('clip_duplicates', [])),
        'elapsed_seconds': round(elapsed, 2),
    }})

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

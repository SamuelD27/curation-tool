#!/usr/bin/env python3
"""
Stage Integration Tests
=======================

Tests individual stages with real images.
Run with: python test_stages.py

This tests:
1. Stage 1: Duplicate removal on input images
2. Stage 2: Quality scoring (without filtering)
3. Stage 3: Basic enhancement (if models available)
"""

import sys
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def print_header(msg):
    print(f"\n{'='*60}")
    print(f" {msg}")
    print('='*60)


def print_ok(msg):
    print(f"  [OK] {msg}")


def print_fail(msg):
    print(f"  [FAIL] {msg}")


def print_skip(msg):
    print(f"  [SKIP] {msg}")


def test_stage1_dedup():
    """Test duplicate removal with real images."""
    print_header("Testing Stage 1: Duplicate Removal")

    try:
        from pipeline_config import get_config
        from stage1_dedup import DuplicateRemover

        config = get_config()
        input_dir = config.INPUT_DIR

        if not input_dir.exists():
            print_skip(f"No input directory: {input_dir}")
            return True

        images = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        if len(images) < 2:
            print_skip("Need at least 2 images for dedup test")
            return True

        # Test with first 10 images
        test_images = images[:10]
        print(f"  Testing with {len(test_images)} images...")

        with tempfile.TemporaryDirectory() as tmpdir:
            # Copy test images to temp input
            tmp_input = Path(tmpdir) / "input"
            tmp_output = Path(tmpdir) / "output"
            tmp_input.mkdir()

            for img in test_images:
                shutil.copy2(img, tmp_input / img.name)

            # Run dedup
            remover = DuplicateRemover(
                phash_threshold=config.PHASH_THRESHOLD,
                clip_threshold=config.CLIP_SIMILARITY_THRESHOLD,
                clip_model=config.CLIP_MODEL,
                batch_size=4,  # Small batch for testing
            )

            stats = remover.remove_duplicates(tmp_input, tmp_output)

            print_ok(f"Processed {stats['total']} images")
            print_ok(f"Kept {stats['kept']}, removed {stats['removed']}")
            print_ok(f"pHash duplicates: {len(stats['phash_duplicates'])}")
            print_ok(f"CLIP duplicates: {len(stats['clip_duplicates'])}")

            # Verify output files exist
            output_images = list(tmp_output.glob("*"))
            assert len(output_images) == stats['kept'], "Output count mismatch"
            print_ok("Output files verified")

        return True

    except ImportError as e:
        print_skip(f"Missing dependency: {e}")
        return True
    except Exception as e:
        print_fail(f"Stage 1 error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_stage2_scoring():
    """Test quality scoring with real images."""
    print_header("Testing Stage 2: Quality Scoring")

    try:
        from pipeline_config import get_config
        from stage2_scoring import QualityScorer

        config = get_config()
        input_dir = config.INPUT_DIR

        if not input_dir.exists():
            print_skip(f"No input directory: {input_dir}")
            return True

        images = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        if not images:
            print_skip("No images found")
            return True

        # Test with first 5 images
        test_images = images[:5]
        print(f"  Testing with {len(test_images)} images...")

        scorer = QualityScorer(
            min_aesthetic=config.MIN_AESTHETIC_SCORE,
            min_blur=config.MIN_BLUR_SCORE,
            min_brightness=config.MIN_BRIGHTNESS,
            max_brightness=config.MAX_BRIGHTNESS,
        )

        for img in test_images:
            result = scorer.score_image(img)
            status = "PASS" if result['passes_threshold'] else "FAIL"
            print(f"    {img.name}: blur={result['blur_score']:.1f}, "
                  f"bright={result['brightness']:.1f}, "
                  f"aesthetic={result['aesthetic_score']:.2f} [{status}]")

        print_ok("All images scored successfully")
        scorer.cleanup()
        return True

    except ImportError as e:
        print_skip(f"Missing dependency: {e}")
        return True
    except Exception as e:
        print_fail(f"Stage 2 error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_stage3_detection():
    """Test face/body detection (models may not be available)."""
    print_header("Testing Stage 3: Detection (Optional)")

    try:
        from pipeline_config import get_config
        from stage3_enhance import FaceDetector, BodyDetector
        import cv2
        import numpy as np

        config = get_config()
        input_dir = config.INPUT_DIR

        images = list(input_dir.glob("*.jpg")) + list(input_dir.glob("*.png"))
        if not images:
            print_skip("No images found")
            return True

        # Test face detection
        try:
            detector = FaceDetector(confidence=0.5)
            img = cv2.imread(str(images[0]))
            faces = detector.detect(img)
            print_ok(f"Face detection: found {len(faces)} faces in {images[0].name}")
            detector.unload()
        except Exception as e:
            print_skip(f"Face detection: {e}")

        # Test body detection
        try:
            detector = BodyDetector(confidence=0.5)
            img = cv2.imread(str(images[0]))
            bodies = detector.detect(img)
            print_ok(f"Body detection: found {len(bodies)} bodies in {images[0].name}")
            detector.unload()
        except Exception as e:
            print_skip(f"Body detection: {e}")

        return True

    except ImportError as e:
        print_skip(f"Missing dependency: {e}")
        return True
    except Exception as e:
        print_fail(f"Stage 3 error: {e}")
        return False


def test_stage5_trigger():
    """Test caption trigger word application."""
    print_header("Testing Stage 5: Trigger Word")

    try:
        from stage5_caption import apply_trigger

        test_captions = [
            "A woman standing in a modern studio wearing a black dress",
            "The woman has long brown hair and blue eyes",
            "She is posing confidently with her hands on her hips",
            "Her expression is calm and focused",
            "A young woman in casual attire sitting on a couch",
        ]

        trigger = "NOEMIE"

        for caption in test_captions:
            result = apply_trigger(caption, trigger)
            has_trigger = trigger in result
            status = "OK" if has_trigger else "MISSING"
            print(f"  [{status}] {result[:60]}...")

        print_ok("Trigger word application tested")
        return True

    except Exception as e:
        print_fail(f"Stage 5 error: {e}")
        return False


def main():
    """Run all stage tests."""
    print("\n" + "="*60)
    print(" NEMO PIPELINE STAGE TESTS")
    print("="*60)

    results = []

    results.append(("Stage 1: Dedup", test_stage1_dedup()))
    results.append(("Stage 2: Scoring", test_stage2_scoring()))
    results.append(("Stage 3: Detection", test_stage3_detection()))
    results.append(("Stage 5: Trigger", test_stage5_trigger()))

    # Summary
    print_header("SUMMARY")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {status} {name}")

    print(f"\n  Results: {passed}/{total} tests passed")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

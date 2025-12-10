#!/usr/bin/env python3
"""
Pipeline Test Suite
===================

Tests the pipeline components without requiring GPU or full model downloads.
Run with: python test_pipeline.py

Tests:
1. Configuration loading
2. Image file detection
3. pHash computation
4. Blur/brightness scoring
5. Trigger word replacement
6. Pipeline orchestration
"""

import sys
import tempfile
import shutil
from pathlib import Path

# Add current directory to path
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


def test_config():
    """Test configuration loading."""
    print_header("Testing Configuration")

    try:
        from pipeline_config import PipelineConfig, get_config

        config = get_config()
        assert config.INPUT_DIR is not None
        assert config.OUTPUT_DIR is not None
        assert config.TRIGGER_WORD == "NOEMIE"
        print_ok("PipelineConfig loads correctly")

        # Test directory creation
        with tempfile.TemporaryDirectory() as tmpdir:
            config.OUTPUT_DIR = Path(tmpdir) / "test_output"
            config.create_directories()
            assert config.final_dir.exists()
            print_ok("Directory creation works")

        return True
    except Exception as e:
        print_fail(f"Config error: {e}")
        return False


def test_image_detection():
    """Test image file detection."""
    print_header("Testing Image Detection")

    try:
        from pipeline_config import get_config

        config = get_config()
        input_dir = config.INPUT_DIR

        if not input_dir.exists():
            print_skip(f"Input directory not found: {input_dir}")
            return True

        extensions = config.SUPPORTED_EXTENSIONS
        images = [f for f in input_dir.iterdir()
                  if f.is_file() and f.suffix.lower() in extensions]

        print_ok(f"Found {len(images)} images in {input_dir}")

        if images:
            print(f"      First 5: {[f.name for f in images[:5]]}")

        return True
    except Exception as e:
        print_fail(f"Image detection error: {e}")
        return False


def test_phash():
    """Test perceptual hash computation."""
    print_header("Testing pHash Computation")

    try:
        import numpy as np
        from PIL import Image
        import imagehash

        # Create test image
        test_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        test_image = Image.fromarray(test_array)

        phash = imagehash.phash(test_image)
        print_ok(f"pHash computed: {phash}")

        # Test similarity
        similar_array = test_array.copy()
        similar_array[:10, :10] = 0  # Small modification
        similar_image = Image.fromarray(similar_array)
        similar_phash = imagehash.phash(similar_image)

        distance = phash - similar_phash
        print_ok(f"Hamming distance for similar image: {distance}")

        return True
    except ImportError as e:
        print_skip(f"imagehash not installed: {e}")
        return True
    except Exception as e:
        print_fail(f"pHash error: {e}")
        return False


def test_blur_brightness():
    """Test blur and brightness scoring."""
    print_header("Testing Blur/Brightness Scoring")

    try:
        import numpy as np
        import cv2

        # Create test images
        sharp_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        blurry_image = cv2.GaussianBlur(sharp_image, (15, 15), 0)

        # Blur score (Laplacian variance)
        def blur_score(img):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return cv2.Laplacian(gray, cv2.CV_64F).var()

        sharp_score = blur_score(sharp_image)
        blurry_score = blur_score(blurry_image)

        print_ok(f"Sharp image blur score: {sharp_score:.1f}")
        print_ok(f"Blurry image blur score: {blurry_score:.1f}")
        assert sharp_score > blurry_score, "Sharp should score higher"
        print_ok("Sharp > Blurry (correct)")

        # Brightness
        def brightness(img):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            return gray.mean()

        dark_image = np.zeros((100, 100, 3), dtype=np.uint8) + 30
        bright_image = np.zeros((100, 100, 3), dtype=np.uint8) + 200

        print_ok(f"Dark image brightness: {brightness(dark_image):.1f}")
        print_ok(f"Bright image brightness: {brightness(bright_image):.1f}")

        return True
    except Exception as e:
        print_fail(f"Blur/brightness error: {e}")
        return False


def test_trigger_word():
    """Test trigger word replacement."""
    print_header("Testing Trigger Word Replacement")

    try:
        from stage5_caption import apply_trigger, TRIGGER_PATTERNS

        test_cases = [
            ("A woman standing in a park", "NOEMIE standing in a park"),
            ("The woman is smiling", "NOEMIE is smiling"),
            ("a person walking down the street", "NOEMIE walking down the street"),
            ("She is wearing a dress", "NOEMIE is wearing a dress"),
            ("Her eyes are blue", "NOEMIE's eyes are blue"),
            ("A young woman with long hair", "NOEMIE with long hair"),
        ]

        all_passed = True
        for input_text, expected in test_cases:
            result = apply_trigger(input_text, "NOEMIE")
            if result == expected:
                print_ok(f'"{input_text[:30]}..." -> OK')
            else:
                print_fail(f'"{input_text}" -> "{result}" (expected: "{expected}")')
                all_passed = False

        return all_passed
    except Exception as e:
        print_fail(f"Trigger word error: {e}")
        return False


def test_imports():
    """Test all pipeline imports."""
    print_header("Testing Pipeline Imports")

    modules = [
        ("pipeline_config", "PipelineConfig, get_config"),
        ("stage1_dedup", "DuplicateRemover, run_dedup"),
        ("stage2_scoring", "QualityScorer, run_scoring"),
        ("stage3_enhance", "EnhancementPipeline, run_enhancement"),
        ("stage5_caption", "CaptioningPipeline, run_captioning"),
        ("run_pipeline", "run_pipeline"),
    ]

    all_ok = True
    for module, components in modules:
        try:
            exec(f"from {module} import {components}")
            print_ok(f"{module}")
        except Exception as e:
            print_fail(f"{module}: {e}")
            all_ok = False

    return all_ok


def test_optional_deps():
    """Test optional heavy dependencies."""
    print_header("Testing Optional Dependencies")

    deps = [
        ("torch", "PyTorch"),
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("imagehash", "ImageHash"),
    ]

    for module, name in deps:
        try:
            __import__(module)
            print_ok(f"{name}")
        except ImportError:
            print_skip(f"{name} not installed")

    # GPU detection
    try:
        import torch
        if torch.cuda.is_available():
            print_ok(f"CUDA available: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            print_ok("MPS (Apple Silicon) available")
        else:
            print_skip("No GPU detected (CPU mode)")
    except:
        pass

    return True


def test_heavy_deps():
    """Test heavy ML dependencies (optional)."""
    print_header("Testing ML Dependencies (Optional)")

    deps = [
        ("open_clip", "OpenCLIP"),
        ("ultralytics", "YOLOv8"),
        ("insightface", "InsightFace"),
        ("realesrgan", "Real-ESRGAN"),
        ("transformers", "Transformers"),
    ]

    for module, name in deps:
        try:
            __import__(module)
            print_ok(f"{name}")
        except ImportError:
            print_skip(f"{name} not installed")

    return True


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print(" NEMO PIPELINE TEST SUITE")
    print("="*60)

    results = []

    # Core tests
    results.append(("Configuration", test_config()))
    results.append(("Image Detection", test_image_detection()))
    results.append(("pHash", test_phash()))
    results.append(("Blur/Brightness", test_blur_brightness()))
    results.append(("Trigger Word", test_trigger_word()))
    results.append(("Pipeline Imports", test_imports()))

    # Optional tests
    results.append(("Basic Dependencies", test_optional_deps()))
    results.append(("ML Dependencies", test_heavy_deps()))

    # Summary
    print_header("SUMMARY")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    for name, result in results:
        status = "[PASS]" if result else "[FAIL]"
        print(f"  {status} {name}")

    print(f"\n  Results: {passed}/{total} tests passed")

    if passed == total:
        print("\n  ALL TESTS PASSED!")
        return 0
    else:
        print("\n  Some tests failed. Check output above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())

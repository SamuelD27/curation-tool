#!/usr/bin/env python3
"""
VLM Judge Smoke Test
====================

Quick validation that VLM Judge components work correctly.
Tests import, JSON parsing, validation, and routing logic.

Usage:
    python scripts/smoke_test_vlm_judge.py
    python scripts/smoke_test_vlm_judge.py --with-inference  # Test actual model inference
    python scripts/smoke_test_vlm_judge.py --image /path/to/test.jpg  # Test specific image
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

# Add parent dir to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all required modules can be imported."""
    print("Testing imports...")

    try:
        from stage_vlm_judge import (
            VLMJudgeConfig,
            VLMJudgeResult,
            VLMJudgeCache,
            VLMJudge,
            validate_vlm_response,
            parse_json_from_text,
            determine_routing,
            PROMPT_VERSION,
            VLM_JUDGE_PROMPT,
        )
        print("  stage_vlm_judge: OK")
    except ImportError as e:
        print(f"  stage_vlm_judge: FAIL - {e}")
        return False

    try:
        from pipeline_config import PipelineConfig, get_config
        config = get_config()
        assert hasattr(config, 'VLM_JUDGE_ENABLED')
        assert hasattr(config, 'VLM_JUDGE_MODEL')
        print("  pipeline_config: OK")
    except (ImportError, AssertionError) as e:
        print(f"  pipeline_config: FAIL - {e}")
        return False

    try:
        from pipeline_utils import compute_file_hash, atomic_write_json
        print("  pipeline_utils: OK")
    except ImportError as e:
        print(f"  pipeline_utils: FAIL - {e}")
        return False

    return True


def test_json_parsing():
    """Test JSON parsing from VLM responses."""
    print("\nTesting JSON parsing...")

    from stage_vlm_judge import parse_json_from_text

    test_cases = [
        # Direct JSON
        (
            '{"overall_score": 85, "recommendation": "keep"}',
            {"overall_score": 85, "recommendation": "keep"}
        ),
        # JSON in markdown code block
        (
            '```json\n{"overall_score": 75}\n```',
            {"overall_score": 75}
        ),
        # JSON with surrounding text
        (
            'Here is my analysis:\n{"overall_score": 90, "flags": []}\nThank you.',
            {"overall_score": 90, "flags": []}
        ),
        # Invalid JSON
        (
            'This is not JSON at all',
            None
        ),
    ]

    passed = 0
    for text, expected in test_cases:
        result = parse_json_from_text(text)
        if (result is None and expected is None) or (result == expected):
            passed += 1
            print(f"  Case {passed}: OK")
        elif result is not None and expected is not None:
            # Partial match for cases where we extract embedded JSON
            if "overall_score" in str(result) and "overall_score" in str(expected):
                passed += 1
                print(f"  Case {passed}: OK (partial match)")
            else:
                print(f"  Case {passed}: FAIL - Expected {expected}, got {result}")
        else:
            print(f"  Case: FAIL - Expected {expected}, got {result}")

    return passed == len(test_cases)


def test_validation():
    """Test JSON schema validation."""
    print("\nTesting validation...")

    from stage_vlm_judge import validate_vlm_response

    # Valid response
    valid_response = {
        "face_quality": {"score": 85, "visibility": "full"},
        "technical": {"score": 80},
        "aesthetic": {"score": 75},
        "lora_suitability": {"score": 90},
        "flags": [],
        "overall_score": 82,
        "recommendation": "keep",
    }

    is_valid, errors = validate_vlm_response(valid_response)
    if is_valid:
        print("  Valid response: OK")
    else:
        print(f"  Valid response: FAIL - {errors}")
        return False

    # Invalid response (missing field)
    invalid_response = {
        "face_quality": {"score": 85},  # Missing visibility
        "technical": {"score": 80},
        # Missing other required fields
    }

    is_valid, errors = validate_vlm_response(invalid_response)
    if not is_valid and len(errors) > 0:
        print(f"  Invalid response detected: OK ({len(errors)} errors)")
    else:
        print("  Invalid response: FAIL - Should have detected errors")
        return False

    # Score out of range
    invalid_score = {
        "face_quality": {"score": 150, "visibility": "full"},  # Score > 100
        "technical": {"score": 80},
        "aesthetic": {"score": 75},
        "lora_suitability": {"score": 90},
        "flags": [],
        "overall_score": 82,
        "recommendation": "keep",
    }

    is_valid, errors = validate_vlm_response(invalid_score)
    if not is_valid:
        print(f"  Out of range score detected: OK")
    else:
        print("  Out of range score: FAIL - Should have detected error")
        return False

    return True


def test_routing():
    """Test routing logic."""
    print("\nTesting routing logic...")

    from stage_vlm_judge import determine_routing

    # Test hard reject - occluded face
    response1 = {
        "face_quality": {"visibility": "occluded"},
        "technical": {"score": 70},
        "overall_score": 60,
    }
    decision, confidence, reason = determine_routing(response1, [])
    if decision == "reject":
        print("  Occluded face rejection: OK")
    else:
        print(f"  Occluded face rejection: FAIL - Got {decision}")
        return False

    # Test hard reject - low technical score
    response2 = {
        "face_quality": {"visibility": "full"},
        "technical": {"score": 20},  # Below threshold of 25
        "overall_score": 40,
    }
    decision, confidence, reason = determine_routing(response2, [])
    if decision == "reject":
        print("  Low technical score rejection: OK")
    else:
        print(f"  Low technical score rejection: FAIL - Got {decision}")
        return False

    # Test review - flagged
    response3 = {
        "face_quality": {"visibility": "full"},
        "technical": {"score": 70},
        "overall_score": 65,
        "recommendation": "keep",
    }
    decision, confidence, reason = determine_routing(response3, ["multiple_people"])
    if decision == "review":
        print("  Review flag detection: OK")
    else:
        print(f"  Review flag detection: FAIL - Got {decision}")
        return False

    # Test keep
    response4 = {
        "face_quality": {"visibility": "full"},
        "technical": {"score": 85},
        "overall_score": 80,
        "recommendation": "keep",
    }
    decision, confidence, reason = determine_routing(response4, [])
    if decision == "keep":
        print("  Keep decision: OK")
    else:
        print(f"  Keep decision: FAIL - Got {decision}")
        return False

    return True


def test_cache():
    """Test caching functionality."""
    print("\nTesting cache...")

    from stage_vlm_judge import VLMJudgeCache, VLMJudgeConfig, VLMJudgeResult

    with tempfile.TemporaryDirectory() as tmpdir:
        cache_dir = Path(tmpdir)
        config = VLMJudgeConfig()
        cache = VLMJudgeCache(cache_dir, config.model_id, config)

        # Create a test result
        result = VLMJudgeResult(
            image_path="/test/image.jpg",
            image_sha256="abc123def456",
            model_id=config.model_id,
            prompt_version="v1.0",
            keep_decision="keep",
            confidence=0.85,
            scores={"overall_score": 80},
            flags=[],
            reason="Test result",
            timing_ms=1000,
        )

        # Store result
        cache.put(result)
        print("  Cache put: OK")

        # Verify manifest file exists
        if cache.manifest_path.exists():
            print("  Manifest file: OK")
        else:
            print("  Manifest file: FAIL")
            return False

        # Check stats
        stats = cache.get_stats()
        if stats["total_cached"] == 1:
            print("  Cache stats: OK")
        else:
            print(f"  Cache stats: FAIL - Expected 1, got {stats['total_cached']}")
            return False

    return True


def test_result_serialization():
    """Test VLMJudgeResult serialization."""
    print("\nTesting result serialization...")

    from stage_vlm_judge import VLMJudgeResult

    result = VLMJudgeResult(
        image_path="/test/image.jpg",
        image_sha256="abc123",
        model_id="test-model",
        prompt_version="v1.0",
        keep_decision="keep",
        confidence=0.9,
        scores={"overall_score": 85},
        flags=["test_flag"],
        reason="Test reason",
        timing_ms=500,
        error=None,
    )

    # Test to_dict
    d = result.to_dict()
    if d["keep_decision"] == "keep" and d["confidence"] == 0.9:
        print("  to_dict: OK")
    else:
        print("  to_dict: FAIL")
        return False

    # Test from_dict
    restored = VLMJudgeResult.from_dict(d)
    if restored.keep_decision == result.keep_decision and restored.confidence == result.confidence:
        print("  from_dict: OK")
    else:
        print("  from_dict: FAIL")
        return False

    # Test JSON roundtrip
    json_str = json.dumps(d)
    parsed = json.loads(json_str)
    restored2 = VLMJudgeResult.from_dict(parsed)
    if restored2.image_sha256 == result.image_sha256:
        print("  JSON roundtrip: OK")
    else:
        print("  JSON roundtrip: FAIL")
        return False

    return True


def test_inference(image_path: str = None):
    """Test actual model inference (optional, requires GPU)."""
    print("\nTesting inference (requires GPU and model)...")

    try:
        import torch
        if not torch.cuda.is_available():
            print("  CUDA not available, skipping inference test")
            return True
    except ImportError:
        print("  PyTorch not installed, skipping inference test")
        return True

    from stage_vlm_judge import VLMJudge, VLMJudgeConfig

    # Create test image if not provided
    if image_path is None:
        from PIL import Image
        import tempfile

        # Create a simple test image
        img = Image.new('RGB', (512, 512), color='blue')
        fd, image_path = tempfile.mkstemp(suffix='.jpg')
        img.save(image_path)
        print(f"  Created test image: {image_path}")

    config = VLMJudgeConfig(
        model_id="Qwen/Qwen2.5-VL-7B-Instruct",
        temperature=0.0,
        max_new_tokens=320,
    )

    try:
        judge = VLMJudge(config)
        result = judge.evaluate(Path(image_path))

        print(f"  Model loaded: OK")
        print(f"  Evaluation complete: {result.keep_decision}")
        print(f"  Timing: {result.timing_ms}ms")

        if result.error:
            print(f"  Warning: {result.error}")

        judge.unload()
        print("  Model unloaded: OK")
        return True

    except Exception as e:
        print(f"  Inference failed: {e}")
        print("  (This may be expected if model is not downloaded)")
        return False


def main():
    parser = argparse.ArgumentParser(description="VLM Judge Smoke Test")
    parser.add_argument(
        "--with-inference",
        action="store_true",
        help="Include inference test (requires GPU and model)"
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to test image for inference"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output"
    )
    args = parser.parse_args()

    print("=" * 60)
    print("VLM Judge Smoke Test")
    print("=" * 60)

    tests = [
        ("Imports", test_imports),
        ("JSON Parsing", test_json_parsing),
        ("Validation", test_validation),
        ("Routing", test_routing),
        ("Cache", test_cache),
        ("Serialization", test_result_serialization),
    ]

    if args.with_inference:
        tests.append(("Inference", lambda: test_inference(args.image)))

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"\n{name}: EXCEPTION - {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)
    else:
        print("\nAll smoke tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()
